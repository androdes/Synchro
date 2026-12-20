"""Options du pré-entraînement texte. Aucune connexion par défaut."""
import hashlib
import ipaddress
import json
import time
from datetime import timedelta
from pathlib import Path
from typing import Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F
from pydantic import BaseModel, Field

from config import PAD


class Options(BaseModel):
    professeur: str = ""
    influence: float = Field(.2, gt=0, le=.8)
    positions: int = Field(64, ge=1, le=512)
    temperature: float = Field(2., ge=1., le=5.)
    frequence: int = Field(1, ge=1, le=1000)
    ciblage: Literal["non","manuel","auto"] = "non"
    gel: int = Field(0, ge=0, le=31)
    patience: int = Field(3, ge=1, le=30)
    gain: float = Field(.005, ge=0, le=.2)
    machines: int = Field(1, ge=1, le=32)
    rang: int = Field(0, ge=0, le=31)
    adresse: str = "127.0.0.1"
    port: int = Field(29500, ge=1024, le=65535)


def verifier(o, *, batch, etages, global_actif, atelier, incompatible):
    if not global_actif or incompatible:
        raise ValueError("Distillation, ciblage et répliques demandent le pré-entraînement texte global, sans cycle, ajout, offload, workers d’étages ni parcours segmenté.")
    if o.ciblage != "non" and (etages < 2 or o.ciblage == "manuel" and not 0 < o.gel < etages):
        raise ValueError("Garde au moins un étage entraînable après le préfixe gelé.")
    if o.machines > 1:
        if not atelier or not atelier.get("packing") or batch % o.machines or o.rang >= o.machines:
            raise ValueError("Répliques · active l’atelier avec remplissage, choisis un batch divisible par le nombre de machines et un rang de 0 à N−1.")
        ip = ipaddress.IPv4Address(o.adresse)
        if not (ip.is_loopback or any(ip in ipaddress.ip_network(r) for r in ("10.0.0.0/8","172.16.0.0/12","192.168.0.0/16","100.64.0.0/10"))):
            raise ValueError("Utilise l’adresse IPv4 privée du rang 0 sur un réseau de confiance isolé.")


def preparer(args):
    if not getattr(args,"efficacite",None):
        return
    o = Options.model_validate(args.efficacite)
    verifier(o, batch=args.batch_size, etages=args.etages, global_actif=args.profondeur==0,
             atelier=args.atelier_corpus, incompatible=(
                 args.worker or args.vision or args.etage_actif!=-1 or args.finetune or args.sft or
                 args.experience or args.recits is not None or len(args.modes)!=1 or
                 args.cycle_etages or args.construction_int4 or args.base_longue or args.offload or
                 args.ajouter_etage or args.greffer_etage0 or args.cycle_sft is not None or
                 o.machines>1 and (args.collectif or args.liberer or args.adam8bit or args.moteur!="adamw")))
    args.efficacite=o.model_dump()
    if o.professeur:
        from evaluation import charger_inference, mode_modele
        chemin=Path(o.professeur)
        if (chemin/"hierarchie.json").is_file():
            from inference_pages import charger_pages
            (m,tok,_),_,_=charger_pages(chemin,"cpu",0,2,False)
        else:
            mode=mode_modele(chemin)
            if not mode:
                raise ValueError("Checkpoint professeur introuvable.")
            m,tok,_=charger_inference(chemin,mode,"cpu")
        if m.vision:
            raise ValueError("Choisis un professeur texte.")
        args.enseignant=(m.eval().requires_grad_(False),tok)


def empreinte(obj):
    h=hashlib.sha256()
    def ajouter(v):
        if torch.is_tensor(v):
            h.update(str((v.dtype,tuple(v.shape))).encode())
            h.update(memoryview(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()))
        elif isinstance(v,dict):
            for cle in sorted(v,key=str):
                ajouter(cle)
                ajouter(v[cle])
        elif isinstance(v,(list,tuple)):
            for e in v:
                ajouter(e)
        else:
            h.update(repr(v).encode()+b"\0")
    ajouter(obj)
    return h.digest()


class Strategie:
    def __init__(self,args,tokenizer,step=0,ancien=None):
        self.o=o=Options.model_validate(args.efficacite)
        self.n=args.etages
        self.prof=getattr(args,"enseignant",None)
        if self.prof:
            m,tok=self.prof
            if json.loads(tok.to_str())!=json.loads(tokenizer["json"]) or m.token.num_embeddings!=tok.get_vocab_size():
                raise ValueError("Distillation · le professeur et la base doivent avoir exactement le même tokenizer.")
            if args.context>m.contexte:
                raise ValueError(f"Le professeur accepte {m.contexte} tokens maximum.")
        self.gel=o.gel if o.ciblage=="manuel" else 0
        self.ref=None
        self.stable=0
        self.dernier=-1
        if o.ciblage=="auto" and ancien and ancien.get("ciblage")=="auto" and ancien.get("etages")==self.n:
            self.gel=ancien["gel"]
            self.ref=ancien["reference"]
            self.stable=ancien["stable"]
            self.dernier=ancien["validation"]
        self.diffusion=self.positions=self.distillations=self.octets=self.lots=0
        self.temps=self.communication=self.somme=0.
        self.step=step
        if o.machines>1:
            dist.init_process_group("gloo",init_method=f"tcp://{o.adresse}:{o.port}",rank=o.rang,
                                    world_size=o.machines,timeout=timedelta(minutes=5))
            self.identique((o.model_dump(exclude={"rang","professeur"}),bool(o.professeur),self.gel,step,
                            tokenizer["json"],args.seed,args.steps,args.batch_size,args.context,args.report,
                            args.refresh,args.width,args.layers,args.etages,args.experts,args.top_k,args.partage,
                            args.lr,args.auxiliaire,args.gradient_checkpointing,args.kernels,args.device.split(":")[0],
                            args.stockage,args.tranche,args.attention_config),"configuration ou tokenizer")

    @property
    def distribue(self):
        return self.o.machines>1

    def identique(self,obj,nom):
        if not self.distribue:
            return
        t=torch.tensor(list(empreinte(obj)),dtype=torch.uint8)
        autres=[torch.empty_like(t) for _ in range(self.o.machines)]
        dist.all_gather(autres,t)
        if not all(torch.equal(t,x) for x in autres):
            raise ValueError(f"Répliques désynchronisées · {nom} différent. Vérifie les checkpoints, la graine et les données.")

    def partager(self,lots):
        if not self.distribue:
            return lots
        self.identique([(l[0],l[1]) for l in lots],"lot global")
        resultat=[]
        for x,y,*suite in lots:
            if len(x)%self.o.machines or (y==PAD).any():
                raise ValueError("Chaque lot distribué doit être plein et divisible par le nombre de machines.")
            rang=self.o.rang
            resultat.append((x.chunk(self.o.machines)[rang],y.chunk(self.o.machines)[rang],*suite))
        return resultat

    def moyenner(self,t,division=True):
        if not self.distribue:
            return
        debut=time.monotonic()
        tampon=t.detach().contiguous().cpu()
        dist.all_reduce(tampon)
        if division:
            tampon.div_(self.o.machines)
        t.copy_(tampon)
        self.octets+=tampon.nbytes
        self.communication+=time.monotonic()-debut

    @torch.no_grad()
    def diffuser(self,tranche):
        # L’arrondi aléatoire CUDA peut varier entre architectures de GPU.
        debut=time.monotonic()
        for v in tranche:
            tampon=v.detach().contiguous().cpu()
            dist.broadcast(tampon.view(torch.uint8),0)
            v.copy_(tampon)
            self.diffusion+=tampon.nbytes
        self.communication+=time.monotonic()-debut

    @torch.no_grad()
    def synchroniser(self,module):
        if not self.distribue:
            return
        params=list(module.parameters())
        presents=torch.tensor([p.grad is not None for p in params],dtype=torch.int32)
        self.moyenner(presents,False)
        for p,present in zip(params,presents.tolist()):
            if present:
                if p.grad is None:
                    p.grad=torch.zeros_like(p)
                self.moyenner(p.grad)

    def mesure(self,pertes,step):
        # Une validation stable gèle un étage supplémentaire. Une détérioration
        # de la sortie finale réouvre le préfixe entier.
        if self.o.ciblage!="auto" or not pertes or step<=self.dernier:
            return
        valeurs=torch.tensor(pertes,dtype=torch.float64)
        if self.distribue:
            dist.broadcast(valeurs,0)
        v=valeurs.tolist()
        if not torch.isfinite(valeurs).all():
            raise ValueError("Validation non finie, ciblage interrompu.")
        self.dernier=step
        if self.ref is not None:
            marge=self.o.gain
            if v[-1]>self.ref[-1]*(1+marge):
                self.gel=self.stable=0
            elif self.gel<self.n-1:
                i=self.gel
                if abs(v[i]-self.ref[i])<=max(1e-12,self.ref[i]*marge):
                    self.stable+=1
                else:
                    self.stable=0
                if self.stable>=self.o.patience:
                    self.gel+=1
                    self.stable=0
        self.ref=v

    @torch.no_grad()
    def cibles(self,x,indices):
        m,_=self.prof
        # La projection du vocabulaire est limitée aux positions retenues.
        ctx=h=m.entree(x.cpu())
        for i in range(m.nb_etages):
            h=m.executer_etage(i,h,ctx)
        return m.projeter_vocab(m.nb_etages-1,h.flatten(0,1)[indices.cpu()]).float()

    def corriger(self,perte,m,h,x,y,step):
        self.lots+=1
        if not self.prof or (step-1)%self.o.frequence:
            return perte
        debut=time.monotonic()
        indices=(y.flatten()!=PAD).nonzero().flatten()
        if not len(indices):
            return perte
        n=min(self.o.positions,len(indices))
        indices=indices[(torch.arange(n,device=indices.device)*len(indices)//n+step)%len(indices)]
        t=self.o.temperature
        with torch.autocast(h.device.type,enabled=False):
            cible=(self.cibles(x,indices)/t).softmax(-1).to(h.device)
            eleve=m.projeter_vocab(m.nb_etages-1,h.flatten(0,1)[indices.to(h.device)].float()).float()
            kl=F.kl_div((eleve/t).log_softmax(-1),cible,reduction="batchmean")*t*t
        self.positions+=n
        self.somme+=float(kl.detach())
        self.temps+=time.monotonic()-debut
        self.distillations+=1
        return perte*(1-self.o.influence)+kl*self.o.influence

    def bilan(self):
        return dict(etages=self.n,gel=self.gel,ciblage=self.o.ciblage,reference=self.ref,
                    stable=self.stable,validation=self.dernier,positions=self.positions,lots=self.lots,
                    professeur=bool(self.prof),distillations=self.distillations,secondes_prof=self.temps,
                    kl=self.somme/self.distillations if self.distillations else None,
                    machines=self.o.machines,rang=self.o.rang,octets_reduits=self.octets,
                    octets_diffuses=self.diffusion,secondes_reseau=self.communication)

    def stop(self,demande):
        if not self.distribue:
            return demande
        signal=torch.tensor([int(demande)])
        dist.all_reduce(signal)
        return bool(signal.item())


def creer(args,tokenizer,step,ancien=None):
    if not getattr(args,"efficacite",None):
        return None
    return Strategie(args,tokenizer,step,ancien)
