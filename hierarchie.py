"""Apprentissage texte Syncro par étages. Une génération validée par paquet."""

import json
import math
from copy import deepcopy
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import os
import torch
import taux_pages
from torch import nn

from config import champs_largeurs, champs_repartition
from config import PAD, memoire_disponible
from controleur_run import SuiviDirect
from experts_pages import Banque, Cache
from modele import Modele, entrainer_etage
from pilotage import installer
from sauvegarde import Sauvegardes, ecrire_atomique
from validation import entropie_supervisee, supervision, pourcentages_charges


def cpu(x):
    if isinstance(x, dict):
        return {k: cpu(v) for k, v in x.items()}
    if isinstance(x, list):
        return [cpu(v) for v in x]
    return x.detach().cpu() if torch.is_tensor(x) else x


def lire(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def estimer_etages(c,profils,precision,tokens):
    """Pics par étage avant cache GPU, options supplémentaires et relais global."""
    d = c["width"]
    table = c["vocab"] * d
    blocs, pics, economies = [], [], []
    projection = 16 * min(tokens, 1024) * c["vocab"]
    for l,n,h,q,k in profils:
        lignes = ((2*d+1)*h+d+127)//128
        un = lignes*(512 if precision=="bf16" else 136)
        stable = 4*d*d+20*d+n*(d+1)+((2*d+1)*q+d if c["partage"] else 0)
        blocs.append(l*(n*un+12*stable))
        economies.append(8*l*stable)
        # Même estimation par étage que memoirePages dans Studio.
        activations = tokens * (72*d + 8*h) * (1 if c["checkpointing"] else l)
        # Routes, probabilités, entrées de blocs conservées et temporaires BF16.
        activations += tokens * ((24*k + 16*n) * (1 if c["checkpointing"] else l)
                                 + (4*d*(l-1) if c["checkpointing"] else 0))
        activations += 32 * min(2**22, tokens * min(n,c["tranche"]) * max(d,h))
        if c.get("mode_experts") in ("auto","groupe"):
            activations += 24 * min(2**24,tokens*min(n,c["tranche"])*max(d,h))
        pics.append(18*(table+stable*l) + lignes*min(c["tranche"],n)*(6144 if precision=="bf16" else 4896) + activations + projection)
    return blocs,pics,economies


class Atelier:
    def __init__(self, c, dossier, depart=None):
        self.c = c
        self.dossier = Path(dossier)
        self.dossier.mkdir(exist_ok=True, parents=True)
        self.index = self.dossier / "hierarchie.json"
        self.device = torch.device(c["device"])
        self.ram = {}
        self.gpu = self.device.type == "cuda"
        if self.gpu:
            torch.cuda.set_device(self.device)
        self.croissance = None
        self.pas = 0
        self.nouveau = None
        self.generation = 0
        self.stats = {}
        self.arch = {
            k: c[k]
            for k in (
                "vocab",
                "contexte",
                "width",
                "layers",
                "etages",
                "experts",
                "top_k",
                "partage",
                "porte_contexte",
                "attention_config",
                "contexte_direct",
            )
        }
        self.arch.update(champs_largeurs(c) | champs_repartition(c))
        if not 0 <= c["cache_mio"] <= 8192 or c["stockage"] not in ("disque", "ram"):
            raise ValueError("Cache ou stockage paginé invalide.")
        if not c["experts"] or not min(c.get("experts_etages") or [c["experts"]]) or not 1 <= c["tranche"] <= 32:
            raise ValueError("Vérifie le nombre d’experts, le Top-K et la taille de tranche.")
        with torch.device("meta"):
            m = Modele(**self.arch)
        self.params = sum(p.numel() for p in m.parameters())
        self.model = m
        for r in m.routeurs():
            r.experts = nn.ModuleList(nn.Identity() for _ in range(len(r.experts)))
        self.pilote = installer(m, c["kernels"], self.device)
        self.arch.update({k: c[k] for k in ("tranche", "seed", "batch", "source")})
        self.arch = json.loads(json.dumps(self.arch))
        precision = c.get("precision_experts") or "int4"
        if precision not in ("bf16","int4"):
            raise ValueError("Précision des experts inconnue.")
        # Les anciens manifestes sans ce champ restent strictement identiques.
        if precision=="bf16":
            self.arch["precision_experts"] = precision
        self.empreinte = c.get("tokenizer")
        self.curseur = None
        self.depart = Path(depart) if depart else self.dossier
        index = self.depart / "hierarchie.json"
        if index.exists() or depart:
            meta = json.loads(index.read_text())
            precedent = meta["architecture"].copy()
            if depart:
                from construction_int4 import profils
                if self.arch["etages"] == precedent["etages"] + 1:
                    if any(a != b[:-1] for a,b in zip(profils(precedent),profils(self.arch),strict=True)):
                        raise ValueError("Le profil des étages existants doit être conservé.")
                    self.nouveau = precedent["etages"]
                    for cle in ("etages","layers","experts","couches_etages","experts_etages","top_k_etages","largeurs_experts","largeurs_partages"):
                        precedent[cle] = self.arch[cle]
                if (not c.get("sft") and not c.get("couture") and not c.get("segment") and c.get("actif",-1)<0 and not (isinstance(c["source"],dict) and c["source"].get("atelier_corpus"))) or self.arch["contexte"] < precedent["contexte"]:
                    raise ValueError("Palier INT4 invalide.")
                for cle in (("contexte","batch","source","attention_config") if c.get("segment") else ("batch","source")):
                    precedent[cle] = self.arch[cle]
            if precedent != self.arch or meta["tokenizer"] != self.empreinte:
                raise ValueError(
                    "Architecture, source, graine, lot ou tokenizer différent du checkpoint paginé."
                )
            self.pas, self.generation = meta["step"], meta["generation"]
            self.curseur = meta.get("curseur") if meta["architecture"]["source"]==self.arch["source"] else None
            self.lus = meta.get("tokens", 0)
            if meta["architecture"] == self.arch:
                self.croissance = meta.get("croissance")
            m.token.to_empty(device=self.device)
            m.token.load_state_dict(lire(self.chemin("token"))["poids"])
        else:
            torch.manual_seed(c["seed"])
            m.token.to_empty(device=self.device)
            m.initialiser(m.token)
        # Garder le même flux pour réutiliser les blocs CUDA entre étages.
        self.cache = Cache(self.device, c["cache_mio"], c["anticiper"])
        self.cache.precision = precision
        self.cache.mode_experts = c.get("mode_experts","standard")
        self.cache.retour_direct = c.get("retour_direct",False)
        self.cache.predictif = c.get("cache_predictif",False)
        self.cache.calibrer = self.cache.fusion = c.get("ouverture_fusionnee",False)
        self.origine_croissance = getattr(self, "lus", 0)
        self.suivi = None
        from arbitre_continu import actif, Continu
        self.jury = None
        if actif(c.get("collectif")):
            ancien=torch.load(self.chemin("token"),map_location="cpu",weights_only=True,mmap=os.name != "nt").get("jury_continu") if self.pas else None
            self.jury=Continu(c["collectif"],c["width"],self.device,ancien)
        self.opt_token = None
        self.dernier_pas_sauve = self.pas
        self.derniere_copie = time.monotonic()
        self.intervalle = 60 * c.get("sauvegarde_minutes", 5)
        self.mode = "avec"
        self.taille_image = 0
        self.reserve_ram = 0
        self.placement = None
        self.strategie = None
        ancien = meta.get("calendrier_pages") if index.exists() and not depart else None
        self.calendrier = taux_pages.Calendrier(dict(c,nouvelle_phase=bool(depart)),self.pas,ancien)
        self.debut_joint = self.pas + c.get("budget_phase",0)-c.get("joint",0)

    def chemin(self, nom, prochaine=False):
        return (self.dossier if prochaine else self.depart) / f"page-{self.generation ^ int(prochaine)}-{nom}.pt"

    def etage_temoin(self, i, h, ctx, y):
        # Observer uniquement le dernier routeur, hors padding et hors entraînement.
        routes = self.model.routeurs(i)
        if not routes:
            return self.model.executer_etage(i,h,ctx)
        r = routes[-1]
        avant = r.observe, getattr(r,"routes",None)
        r.observe = True
        try:
            sortie = self.model.executer_etage(i,h,ctx)
            selection = r.routes[y.to(r.routes.device) != PAD].flatten()
            comptes = torch.bincount(selection, minlength=len(r.experts)).tolist()
            self.routes_temoin[i] = comptes
            if i == self.c["etages"]-1:
                self.charges_temoin = comptes
            return sortie
        finally:
            r.observe, r.routes = avant

    def relever_croissance(self):
        import hashlib
        import math
        pertes = self.stats.get("perte_temoin")
        charges = getattr(self, "charges_temoin", None)
        if pertes and charges and sum(charges) and math.isfinite(pertes[-1]):
            if not hasattr(self, "id_temoin"):
                self.id_temoin = hashlib.sha256(b"".join(
                    v.detach().cpu().contiguous().numpy().tobytes() for v in self.temoin
                )).hexdigest()
            ancien = self.croissance or {}
            if ancien.get("temoin") != self.id_temoin:
                ancien = {}
            moyenne = sum(charges)/len(charges)
            point = dict(tokens=self.lus, pas=self.pas, perte=pertes[-1],
                         faibles=sum(x < moyenne/2 for x in charges))
            series = {}
            for millions in (1, 10, 250):
                cle = str(millions)
                points = ancien.get("series", {}).get(cle, [])
                origine = ancien.get("origine", self.origine_croissance)
                intervalle = millions*1_000_000
                if not points or (self.lus-origine)//intervalle > (points[-1]["tokens"]-origine)//intervalle:
                    points = (points+[point])[-7:]
                series[cle] = points
            self.croissance = dict(temoin=self.id_temoin, origine=origine, series=series,
                                   dernier=point, experts=len(charges), routes=sum(charges),
                                   etages=self.c["etages"])
        if self.croissance:
            if pertes:
                self.stats["croissance"] = self.croissance
            if self.suivi:
                self.suivi.etat["croissance"] = self.croissance

    def verifier(self):
        c = self.c
        d = c["width"]
        table = c["vocab"] * d
        m = self.model
        tokens = c["batch"] * min(c.get("segment",c["contexte"]),c["contexte"])
        profils = zip(m.couches_etages,m.experts_etages,m.largeurs_experts,m.largeurs_partages,m.top_k_etages,strict=True)
        blocs,pics,economies = estimer_etages(c,profils,self.cache.precision,tokens)
        from arbitre_continu import reserve
        marge_jury = reserve(c.get("collectif"),d,c["vocab"],c["etages"],c["refresh"])
        options=c.get("efficacite") or {}
        if options.get("professeur"):
            marge_jury+=16*c["vocab"]*min(options["positions"],tokens//options["machines"])
        pics = [pic+marge_jury for pic in pics]
        profondeur=min(c["etages"],c.get("profondeur",1) or c["etages"])
        simples = pics[:]
        if profondeur>1:
            from gradients import groupes
            plans=[groupes(c["etages"],profondeur,c.get("rotation"),r) for r in range(profondeur)]
            pics=[max(sum(pics[j] for j in g)-(len(g)-1)*(18*table+marge_jury)
                      for plan in plans for g in plan if i in g) for i in range(c["etages"])]
        ram = memoire_disponible()["libre"]
        global_possible = profondeur == c["etages"] and profondeur > 1 and c.get("actif",-1)<0
        demande = c.get("placement_global", "auto")
        if global_possible and c.get("segment") and demande=="auto":
            demande = "pagine"
        if demande == "pagine" and not global_possible:
            raise ValueError("Le global paginé exige plusieurs étages MoE entraînés ensemble, sans ajout.")
        self.placement = "local" if profondeur == 1 else "hybride"
        kv = historique = 0
        if c.get("segment"):
            from progression_int4 import memoire
            kv, historique = memoire(c,m.couches_etages)
        self.plan_gradient = {}
        if global_possible:
            from gradient_pagine import choisir
            budget = (torch.cuda.mem_get_info(self.device)[0]+m.token.weight.nbytes)*.90 if self.gpu else None
            travail = historique + max(blocs)*((3 if c["anticiper"] else 2)+profondeur-1)+table*12+c["refresh"]*tokens*d*12
            resident = kv+max(pics)+c["cache_mio"]*2**20
            # Entrées, gradient de sortie, gradient direct et temporaires de transfert.
            pages = [v + 24*tokens*d for v in simples]
            self.placement, raison = choisir(demande, resident, budget, travail, ram*.82 if ram is not None else None)
            self.plan_gradient = dict(raison=raison, demande=demande, resident_octets=resident,
                                      pagine_octets=kv+max(pages)+c["cache_mio"]*2**20, budget_gpu=budget)
            if self.placement=="pagine":
                pics=pages
                profondeur=1
            print(f"Gradient global {self.cache.precision.upper()} · {self.placement} · {raison}", flush=True)
        if kv:
            pics = [pic+kv for pic in pics]
        if c.get("joint"):
            i = c["actif"]
            paire = pics[i-1]+pics[i]-18*table+c["cache_mio"]*2**20
            if self.gpu and paire > .85*(torch.cuda.mem_get_info(self.device)[0]+m.token.weight.nbytes):
                if not c["auto_joint"]:
                    raise ValueError(f"Consolidation · paire estimée à {paire/2**30:.2f} Gio. Réduis le batch ou choisis Automatique.")
                print("Consolidation ignorée · marge VRAM de 15 % insuffisante.",flush=True)
                c["joint"] = 0
        if c.get("actif",-1)>=0:
            pics=[v if i==c["actif"] else v-economies[i] for i,v in enumerate(pics)]
        disque = sum(blocs)+table*12+2**24
        libre = shutil.disk_usage(self.dossier).free
        temporaire = max(blocs) if self.placement=="pagine" else 0
        if disque * (1 if self.pas and self.depart==self.dossier else 2) + temporaire > libre * 0.90:
            raise ValueError(
                f"Stockage insuffisant pour les deux générations et la page temporaire ({(2 * disque + temporaire) / 2**30:.2f} Gio)."
            )
        fenetre = c["refresh"] * tokens * d * 12 + historique
        if self.placement=="pagine":
            fenetre = historique + 4*tokens*d*c["etages"]
        self.taille_image = disque
        self.reserve_ram = max(blocs) * ((3 if c["anticiper"] else 2)+bool(c.get("joint"))+profondeur-1) + fenetre + table * 12
        if ram is not None and self.reserve_ram > ram * .82:
            raise ValueError("RAM trop juste. Réduis le paquet, coupe l’anticipation ou augmente le nombre d’étages.")
        if c["stockage"] == "ram" and ram is not None and self.reserve_ram + disque > ram * .82:
            self.basculer_disque()
        if self.gpu:
            estime = max(pics) + c["cache_mio"]*2**20
            # La table est déjà allouée et figure dans le pic total estimé.
            libre_gpu = torch.cuda.mem_get_info(self.device)[0]
            table_gpu = m.token.weight.nbytes
            budget = (libre_gpu + table_gpu) * .90
            if c.get("cache_adaptatif") and estime>budget:
                limite = max(0,int((budget-max(pics))//2**20))
                self.cache.max = limite*2**20
                estime = max(pics)+self.cache.max
            if estime > budget:
                delta = (estime - budget) / 2**20
                if self.placement=="resident" and self.plan_gradient["pagine_octets"]<=budget:
                    conseil = "Budget · choisis Global paginé ou Automatique."
                elif delta <= c["cache_mio"]:
                    conseil = f"Architecture · réduis le cache GPU à {int(c['cache_mio'] - delta)} Mio maximum."
                elif c["batch"] > 1:
                    conseil = "Performance · réduis la taille du batch."
                elif not c["checkpointing"]:
                    conseil = "Performance · active Gradient checkpointing."
                elif c["tranche"] > 1:
                    conseil = "Architecture · réduis les experts par tranche."
                else:
                    conseil = "Libère de la VRAM ou réduis le contexte dans Architecture."
                raise ValueError(
                    f"VRAM insuffisante à E{pics.index(max(pics))} · pic estimé {estime/2**30:.2f} Gio, "
                    f"budget {budget/2**30:.2f} Gio après marge de 10 % "
                    f"({libre_gpu/2**30:.2f} Gio libres et {table_gpu/2**30:.2f} Gio déjà alloués au vocabulaire). "
                    f"Il manque {delta:.0f} Mio dans le budget. {conseil}"
                )
        return disque

    def charger(self, i):
        if i in self.ram:
            return self.ram.pop(i)
        if self.pas and i != self.nouveau:
            return lire(self.chemin(i))

    def installer_etage(self, i, etat, gele):
        c, m, dev = self.c, self.model, self.device
        torch.manual_seed((c["seed"] + i + 1 + self.pas * c["etages"]) % (2**63))
        etage, norme = m.etages[i], m.normes_sortie[i]
        modules = nn.ModuleList([etage, norme])
        modules.to_empty(device=dev)
        if etat:
            modules.load_state_dict(etat["commun"])
        else:
            modules.apply(m.initialiser)
            for mod in modules.modules():
                if isinstance(mod, nn.LayerNorm):
                    mod.reset_parameters()
            if hasattr(etage[0], "porte"):
                nn.init.zeros_(etage[0].porte)
        cache = self.cache
        modules.train(not gele)
        routeurs = m.routeurs(i)
        for j, r in enumerate(routeurs):
            r.banque = Banque(
                c["width"], len(r.experts), c["tranche"], cache, c["lr"], etat["banques"][j] if etat else None, r.largeur
            )
        if self.strategie:
            modules.requires_grad_(i>=self.strategie.gel)
            for r in routeurs:
                if self.strategie.distribue:
                    r.banque.reseau=self.strategie
        if gele and (etat or self.placement=="pagine"):
            return modules, routeurs, None
        opt = torch.optim.AdamW(modules.parameters(), lr=c["lr"], foreach=False)
        if etat:
            opt.load_state_dict(etat["opt"])
        for g in opt.param_groups:
            g["lr"] = c["lr"]
        taux_pages.separer(opt,routeurs)
        return modules, routeurs, opt

    def executer_groupe(self, indices, lots, entrees, etats):
        c, m, dev = self.c, self.model, self.device
        actif = c.get("actif",-1)
        gele = actif >= 0 and actif not in indices
        vocab = not c.get("branche") and actif in (-1,0) and not (self.strategie and self.strategie.gel)
        cache = self.cache
        cache.succes = cache.transferts = 0
        # Identité stable uniquement entre paquets du même Atelier. Le gel ne doit
        # pas évincer les tranches qui viennent d’être mises à jour par Lion.
        persiste = actif >= 0 and c.get("cache_persistant",True) and len(indices)==1
        if not persiste:
            cache.reserver(0)
            cache.valeurs.clear()
            cache.frequences.clear()
            cache.taille=0
        # Garder aussi les étages gelés si toutes les tranches (poids et
        # moments Lion) tiennent ensemble. Sinon réserver le cache à l’étage actif.
        complet = False
        if persiste and gele and cache.max and not self.stats.get("consolidation_int4"):
            d = c["width"]
            lignes = sum(l*n*(((2*d+1)*h+d+127)//128)
                         for l,n,h in zip(m.couches_etages,m.experts_etages,m.largeurs_experts,strict=True))
            complet = lignes*(512 if cache.precision=="bf16" else 136) <= cache.max
            cache.reserver(cache.max-lignes*136 if complet and cache.precision=="int4"
                           and cache.mode_experts!="standard" and self.device.type=="cuda" else 0)
        cache.suspendu=persiste and gele and not complet
        charges = {}
        for i in indices:
            modules, routeurs, opt = self.installer_etage(i,etats[i],gele)
            if persiste and not cache.suspendu:
                for j,r in enumerate(routeurs):
                    r.banque.identifiant=(i,j)
                    r.banque.gele=gele
            charges[i] = modules, routeurs, opt
        sorties, pertes = [], {i:[] for i in indices}
        m.token.requires_grad_(vocab)
        for k, (x,y,*_) in enumerate(lots):
            taux = self.calendrier.taux(self.pas+k+1)
            for _,routeurs,opt in charges.values():
                if opt is not None:
                    taux_pages.appliquer(opt,routeurs,taux,self.calendrier)
            if vocab:
                self.opt_token.param_groups[0]["lr"]=taux
            if self.suivi:
                action = ("Consolidation " if len(indices)>1 else "Lecture gelée " if gele else "Experts ")+cache.precision.upper()
                self.suivi.actualiser(action,etage=indices[-1],lot=k+1,taille_paquet=len(lots))
            self.opt_token.zero_grad(set_to_none=True)
            if self.pilote:
                self.pilote.nouveau_paquet()
            for _,routeurs,opt in charges.values():
                if opt:
                    opt.zero_grad(set_to_none=True)
                for r in routeurs:
                    r.actifs = y.to(dev)!=PAD
            sauvegarde = torch.autograd.graph.save_on_cpu() if c.get("deport") and self.gpu else nullcontext()
            with torch.set_grad_enabled(not gele), sauvegarde, torch.autocast(dev.type,dtype=torch.bfloat16,enabled=self.gpu):
                if indices[0]==0:
                    ctx = h = m.entree(x.to(dev))
                else:
                    ctx, h = (z.to(dev) for z in entrees[k])
                objectifs, routes = [], []
                for i in indices:
                    h = m.entree_etage(i,h,ctx,relier=i>indices[0])
                    etage = m.etages[i]
                    if c.get("segment"):
                        from progression_int4 import etage_segment
                        h,aux = etage_segment(etage,h,self.caches[i],c["checkpointing"] and not gele)
                    elif gele or (self.strategie and i<self.strategie.gel):
                        h,aux = etage(h),h.new_zeros(())
                    else:
                        h,aux = entrainer_etage(etage,h,c["checkpointing"])
                    # Les diagnostics par étage sont calculés séparément sur le témoin.
                    corriger = i == indices[-1] or actif >= 0 or c.get("auxiliaire",0.) > 0
                    perte = h.new_zeros(())
                    if corriger:
                        perte = entropie_supervisee(h,supervision(y,dev),m.normes_sortie[i],m.token.weight)
                    if self.jury:
                        self.jury.prendre(m,k,i,h,y)
                    if corriger:
                        pertes[i].append(float(perte.detach()))
                    if self.strategie and i==c["etages"]-1:
                        perte=self.strategie.corriger(perte,m,h,x,y,self.pas+k+1)
                    objectifs.append(perte)
                    routes.append(aux)
                from gradients import objectif as perte_groupe
                objectif = perte_groupe(objectifs,routes,1. if actif>=0 else c.get("auxiliaire",0.))
            if not torch.isfinite(objectif):
                raise ValueError("Perte non finie, paquet abandonné.")
            if not gele:
                objectif.backward()
                if self.strategie:
                    self.strategie.synchroniser(m)
                for j,(_,_,opt) in charges.items():
                    if not self.strategie or j>=self.strategie.gel:
                        opt.step()
                if vocab:
                    self.opt_token.step()
            if self.jury and indices[-1]+1==c["etages"]:
                self.jury.apprendre(m,k)
            if indices[-1]+1<c["etages"]:
                sorties.append((ctx.detach().cpu(),h.detach().cpu()))
        images = {}
        for i,(modules,routeurs,opt) in charges.items():
            if getattr(self,"temoin",None) is not None:
                x,y = self.temoin
                with torch.no_grad(),torch.autocast(dev.type,dtype=torch.bfloat16,enabled=self.gpu):
                    if not i:
                        self.contexte_val = self.relais_val = m.entree(x.to(dev))
                    self.relais_val = self.etage_temoin(i,self.relais_val,self.contexte_val,y)
                    pv = entropie_supervisee(self.relais_val,supervision(y,dev),m.normes_sortie[i],m.token.weight)
                    self.stats.setdefault("perte_temoin",[]).append(float(pv))
            images[i] = etats[i] if gele and etats[i] else dict(
                commun=cpu(modules.state_dict()),opt=cpu(taux_pages.etat(opt)),
                banques=[r.banque.etat for r in routeurs])
            for r in routeurs:
                del r.banque
                r.actifs = None
                r.aux = None
            modules.zero_grad(set_to_none=True)
            modules.to_empty(device="meta")
        self.stats["cache_hits"] += cache.succes
        self.stats["octets_transmis"] += cache.transferts
        cache.suspendu=False
        if not persiste:
            cache.reserver(0)
            cache.valeurs.clear()
            cache.frequences.clear()
            cache.taille=0
        self.stats["cache_conserve_octets"]=cache.taille
        return sorties, images, [sum(v)/len(v) if v else None for v in pertes.values()]

    def taille_paquet(self, demande):
        from suivi_collectif import limite
        demande = limite(self.pas, demande)
        reste = self.debut_joint-self.pas
        return min(demande,reste) if reste>0 else demande

    def basculer_disque(self):
        self.sauver_ram(final=True)
        self.ram.clear()
        self.c["stockage"] = "disque"
        print("Pression mémoire · passage sur disque pour le reste du run. Sauvegarde à chaque paquet.", flush=True)

    def ecrire_generation(self, images, token, meta):
        debut = time.monotonic()
        generation = meta["generation"]
        for i, image in images.items():
            ecrire_atomique(self.dossier / f"page-{generation}-{i}.pt", image)
        ecrire_atomique(self.dossier / f"page-{generation}-token.pt", token)
        # Le manifeste ne pointe vers la nouvelle génération qu’une fois tous les fichiers fermés.
        ecrire_atomique(self.index, meta, json_format=True)
        from suivi_collectif import publier_checkpoint
        publier_checkpoint(self.index, "int4", meta["step"],etat=token.get("jury_continu"))
        print(f"SAUVEGARDE {self.mode} {meta['step']}", flush=True)
        return time.monotonic() - debut

    def sauvegarder(self, asynchrone):
        gestion = self.suivi.sauvegardes if self.suivi else None
        if gestion:
            gestion.verifier(attendre=True)
        debut = time.monotonic()
        token = dict(poids=cpu(self.model.token.state_dict()), opt=cpu(self.opt_token.state_dict()))
        if self.jury:
            token["jury_continu"]=cpu(self.jury.etat())
        meta = dict(architecture=self.arch, generation=self.generation ^ 1, tokenizer=self.empreinte, collectif=self.c.get("collectif"),
                    curseur=self.curseur, tokens=getattr(self, "lus", 0), **self.stats)
        if self.c.get("recette_run"):
            meta["recette_run"]=self.c["recette_run"]
        meta["calendrier_pages"] = vars(self.calendrier).copy()
        meta["croissance"] = self.croissance
        if self.c.get("couture"):meta["couture_int4"]=True
        if self.c.get("branche"):
            meta["branche"]=self.c["branche"]
        if self.c.get("sft"):
            meta["sft_masque"]=True
            meta["fenetres_sft_vues"]=self.c["sft_depart"]+(self.pas-self.c["pas_initial"])*self.c["batch"]
        if asynchrone and gestion:
            # L’optimiseur et les listes de tranches sont modifiés au paquet suivant.
            images = deepcopy(self.ram)
            if not self.gpu:
                token = deepcopy(token)
            gestion.copie = time.monotonic() - debut
            gestion.future = gestion.pool.submit(self.ecrire_generation, images, token, meta)
        else:
            duree = self.ecrire_generation(self.ram, token, meta)
            if gestion:
                gestion.duree, gestion.copie = duree, None
        self.depart = self.dossier
        self.generation ^= 1
        self.dernier_pas_sauve = self.pas
        self.derniere_copie = debut

    def sauver_ram(self, final=False):
        if self.c["stockage"] != "ram":
            return
        gestion = self.suivi.sauvegardes if self.suivi else None
        if gestion:
            gestion.verifier(attendre=final)
        if self.pas == self.dernier_pas_sauve:
            return
        from suivi_collectif import echeance
        if not final and not echeance(self.pas) and (time.monotonic() - self.derniere_copie < self.intervalle
                          or (gestion and gestion.future is not None)):
            return
        libre = memoire_disponible()["libre"]
        asynchrone = not final and libre is not None and libre > self.taille_image + self.reserve_ram + 2**30
        if self.suivi:
            self.suivi.actualiser("Copie de sécurité" if asynchrone else "Sauvegarde sur disque")
        self.sauvegarder(asynchrone)

    def paquet(self, lots, curseur=None):
        c = self.c
        t = time.perf_counter()
        if self.placement is None:
            self.verifier()
        if self.suivi:
            self.suivi.sauvegardes.verifier()
        if c["stockage"] == "ram" and self.ram:
            libre = memoire_disponible()["libre"]
            if libre is not None and libre < self.reserve_ram + 2**30:
                if self.suivi:
                    self.suivi.sauvegardes.verifier(attendre=True)
                if (memoire_disponible()["libre"] or 0) < self.reserve_ram + 2**30:
                    self.basculer_disque()
        if self.opt_token is None:
            self.opt_token = torch.optim.AdamW(self.model.token.parameters(), lr=c["lr"], foreach=False)
            if self.pas:
                self.opt_token.load_state_dict(lire(self.chemin("token"))["opt"])
        if c.get("actif",-1) in (-1,0):
            for g in self.opt_token.param_groups:
                g["lr"] = c["lr"]
        self.cache.manques = self.cache.ouvertures = 0
        self.cache.groupes = self.cache.retours = self.cache.hits_chauds = 0
        self.stats = dict(precision_experts=self.cache.precision,cache_hits=0, octets_transmis=0, stockage=c["stockage"])
        self.routes_temoin = [None]*c["etages"]
        self.charges_temoin = None
        nb_tokens=sum(int((lot[1] != PAD).sum()) for lot in lots)
        if c.get("sft"):self.stats.update(sft_masque=True,tokens_supervises=nb_tokens)
        if self.strategie:
            lots=self.strategie.partager(lots)
            self.stats["gel_applique"]=self.strategie.gel
        entrees = None
        pertes = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            lecture = ecriture = None
            actif = c.get("actif",-1)
            joint = bool(c.get("joint") and self.pas>=self.debut_joint)
            self.stats.update(etage_actif=actif, consolidation_int4=joint)
            if actif>0 and (c.get("joint") or c.get("auto_joint")):
                self.stats["consolidation"]=dict(etage=actif,pas=c["joint"],debut=self.debut_joint,
                                                 automatique=c["auto_joint"])
            from gradients import groupes as decouper, bilan
            groupes = decouper(c["etages"],c.get("profondeur",1),c.get("rotation"),self.pas//c["refresh"])
            if joint:
                groupes[actif-1:actif+1] = [(actif-1,actif)]
            self.stats["gradient"]=bilan(groupes,1. if joint else c.get("auxiliaire",0.))
            self.stats["gradient"].update(placement=self.placement, **self.plan_gradient)
            if self.suivi:
                self.suivi.etat["gradient"]=self.stats["gradient"]
            if self.placement=="pagine":
                from gradient_pagine import executer
                pertes = executer(self, lots, pool)
                groupes = ()
            for indices in groupes:
                i = indices[0]
                if self.suivi:
                    self.suivi.actualiser("Chargement de l’étage", etage=i)
                etats = {i:lecture.result() if lecture else self.charger(i)}
                for j in indices[1:]:
                    etats[j] = self.charger(j)
                suivant = indices[-1]+1
                lecture = pool.submit(self.charger,suivant) if c["anticiper"] and suivant<c["etages"] else None
                entrees,images,locales = self.executer_groupe(indices,lots,entrees,etats)
                del etats
                pertes.extend(locales)
                for j,image in images.items():
                    if ecriture:
                        ecriture.result()
                    if c["stockage"]=="ram":
                        self.ram[j]=image
                    else:
                        ecriture=pool.submit(ecrire_atomique,self.chemin(j,True),image)
                        if not c["anticiper"]:
                            ecriture.result()
                del images,image
            if ecriture:
                ecriture.result()
        if self.gpu:
            self.stats["pic_gpu"] = torch.cuda.max_memory_allocated(self.device)
            self.stats["acceleration"] = self.cache.bilan()
            self.stats["reserve_gpu"] = torch.cuda.max_memory_reserved(self.device)
            self.stats["gradient"]["pic_gpu"] = self.stats["pic_gpu"]
        if c.get("segment"):
            self.stats["progression"] = self.progression
        if self.jury:
            self.stats["jury_continu"]=self.jury.bilan()
            if self.suivi:
                self.suivi.etat["jury_continu"]=self.stats["jury_continu"]
        self.nouveau = None
        self.pas += len(lots)
        self.lus = getattr(self, "lus", 0) + nb_tokens
        if self.stats.get("perte_temoin"):
            pourcentages_charges(self.stats,self.routes_temoin)
            octets = getattr(self,"octets_temoin",0)
            if octets:
                n = int((self.temoin[1]!=PAD).sum())
                bpb = [v*n/(octets*math.log(2)) for v in self.stats["perte_temoin"]]
                self.stats.update(validation_bpb_etages=bpb,validation_bpb=bpb[-1],
                                  validation_octets=octets,validation_tokens=n)
        self.relever_croissance()
        if self.stats.get("perte_temoin") and self.calendrier.plan=="plateau":
            import hashlib
            valeur=self.stats["perte_temoin"][actif]
            if self.strategie and self.strategie.distribue:
                moyenne=torch.tensor(valeur,dtype=torch.float64)
                self.strategie.moyenner(moyenne)
                valeur=moyenne.item()
            signature=hashlib.sha256(b"".join(v.detach().cpu().contiguous().numpy().tobytes() for v in self.temoin)).hexdigest()
            self.calendrier.observer(self.pas,valeur,signature)
        self.stats["taux_pages"]=self.calendrier.bilan(self.pas)
        if self.suivi:
            self.suivi.etat["taux_pages"]=self.stats["taux_pages"]
        if self.strategie:
            self.strategie.mesure(self.stats.get("perte_temoin"),self.pas)
            self.stats["efficacite"]=self.strategie.bilan()
            if self.suivi:
                self.suivi.etat["efficacite"]=self.stats["efficacite"]
        if (curseur or {}).get("corpus"):
            self.stats["corpus"]=curseur["corpus"]
            if self.suivi:
                self.suivi.etat["corpus"]=curseur["corpus"]
        self.curseur = curseur
        self.stats.update(
            step=self.pas,
            pertes_etages=pertes, entrainement_nats=pertes,
            params=self.params,
            secondes=time.perf_counter() - t,
            kernels=self.pilote.bilan() if self.pilote else None,
        )
        if c["stockage"] == "disque":
            self.sauvegarder(False)
        else:
            self.sauver_ram()
        self.stats["secondes"] = time.perf_counter() - t
        return self.stats


def recette_pages(args, objectif, actif, joint):
    from sauvegarde import recette_run
    recette=recette_run(args,objectif)
    recette.update(taux_pages.options(args))
    for k in ("mode_experts","retour_direct","precision_experts","stockage","cache_mio","sauvegarde_minutes","anticiper","cache_adaptatif","cache_predictif","ouverture_fusionnee","placement_global","efficacite"):
        if hasattr(args,k):recette[k]=getattr(args,k)
    # L’étage ajouté appartient déjà au modèle. Ne jamais le recréer.
    if actif>=0:
        recette["construction_int4"]=dict(actif=actif,joint=joint)
    return recette


def entrainer(args, arret):
    from donnees import construire_lot, plan, preparer_donnees
    from flux_donnees import FluxHF, ouvrir_lots

    if (
        args.resume
        or args.finetune
        or args.greffer_etage0
        or args.ajouter_etage
        or args.worker
        or args.offload
        or args.vision
        or args.cycle_etages
        or args.cycle_sft is not None
        or args.etage_actif != -1
        or args.compile
        or args.objectif_tokens
        or len(args.modes) != 1
        or args.modes[0] == "predit"
    ):
        raise ValueError(
            "Le stockage paginé exige un pré-entraînement texte local avec experts à chaque étage. Reprise avec le même dossier paginé."
        )
    if args.sft and (args.streaming or args.hf_dataset or getattr(args,"atelier_corpus",None) or getattr(args,"base_longue",None)):
        raise ValueError("SFT paginé · utilise un corpus conversationnel local, sans streaming, packing ni contexte segmenté.")
    if getattr(args,"base_longue",None):
        from progression_int4 import entrainer as parcours
        return parcours(args,arret)
    dossier = args.out
    depart = getattr(args,"base_construction",None)
    if depart and (depart.resolve()==dossier.resolve() or (dossier/"hierarchie.json").exists()):
        raise ValueError("Choisis un nouveau dossier pour la construction.")
    index = (depart or dossier) / "hierarchie.json"
    if bool(args.reprendre_pages or depart) != index.exists():
        raise ValueError("Vérifie le dossier paginé et l’option --reprendre-pages avant le lancement.")
    dernier = json.loads(index.read_text()) if index.exists() else {}
    if dernier.get("progression"):
        raise ValueError("Ce modèle utilise la lecture segmentée. Active le parcours de contexte paginé pour continuer au même contexte ou l’étendre.")
    if not dernier and any(dossier.glob("page-*-*.pt")):
        raise ValueError("Dossier paginé sans manifeste. Choisis un nouveau dossier.")
    if dernier.get("fusion") and not (depart and getattr(args,"couture_int4",False)):
        raise ValueError("Réaligne la fusion dans un nouveau dossier avec --base-construction et --couture-int4.")
    if depart and dernier.get("branche"):
        raise ValueError("Assemble les branches avec fusionner-int4 avant toute autre phase.")
    if not depart and dernier.get("sft_masque") and not args.sft:
        raise ValueError("Reprends le SFT paginé avec --sft et le même corpus.")
    if args.sft and not dernier:
        raise ValueError("Indique un checkpoint INT4 avec --base-construction ou --reprendre-pages.")
    if args.sft and not args.train_file and not all((args.data/f"{g}.txt").is_file() for g in ("train","validation")):
        raise ValueError("SFT · le dossier --data doit contenir train.txt et validation.txt.")
    args.sft_depart=0 if depart else dernier.get("fenetres_sft_vues",0)
    args.tokenizer_pages = dernier.get("tokenizer")
    args.debut_pages = dernier.get("step", 0) * dernier.get("architecture",{}).get("batch",args.batch_size)
    if not depart and dernier and not args.lr_auto and args.lr is None:
        args.lr = (dernier.get("recette_run") or {}).get("lr")
    if args.lr_auto or not args.lr:
        args.lr_auto = False
        args.lr = 1e-5 if args.sft else 6e-5
    ((train, tailles, _), (val, vt, val_octets)), vocab, tok, indices, validation = preparer_donnees(args)
    source = {
        k: str(getattr(args, k, None))
        for k in (
            "hf_dataset",
            "hf_config",
            "hf_split",
            "hf_rows",
            "text_field",
            "data",
            "train_file",
            "val_file",
            "streaming",
        )
    }
    if isinstance(train, FluxHF):
        if getattr(args,"atelier_corpus",None):
            source["atelier_corpus"]=args.atelier_corpus
        source["identite"] = train.identite_melange(forcer=True)
    else:
        import hashlib

        empreinte = hashlib.sha256()
        for table in (train, val):
            for tenseur in ((table.tokens,table.cibles) if args.sft else (table,)):
                empreinte.update(memoryview(tenseur.cpu().contiguous().numpy()))
        if args.sft:source["sft_masque"]=True
        source["sha256"] = empreinte.hexdigest()
    c = dict(
        vocab=vocab,
        contexte=args.context,
        width=args.width,
        layers=args.layers,
        etages=args.etages,
        experts=args.experts,
        top_k=args.top_k,
        partage=args.partage,
        porte_contexte=args.porte_contexte,
        attention_config=args.attention_config or {},
        contexte_direct=args.modes[0] != "sans",
        tranche=args.tranche,
        seed=args.seed,
        batch=args.batch_size,
        source=source,
        tokenizer=tok,
        device=args.device,
        lr=6e-5 if args.lr_auto else args.lr,
        kernels=args.kernels or {},
        cache_mio=args.cache_mio,
        sauvegarde_minutes=getattr(args,"sauvegarde_minutes",5),
        anticiper=args.anticiper, cache_adaptatif=getattr(args,"cache_adaptatif",False),
        mode_experts=getattr(args,"mode_experts","standard"),retour_direct=getattr(args,"retour_direct",False), cache_predictif=getattr(args,"cache_predictif",False), ouverture_fusionnee=getattr(args,"ouverture_fusionnee",False),
        stockage=args.stockage,
        checkpointing=args.gradient_checkpointing,
        refresh=min(args.steps, args.refresh),
    )
    # La CLI peut omettre les réglages lors d'une reprise directe.
    if not depart and dernier:
        recette_lr = dernier.get("recette_run") or {}
        for cle in taux_pages.DEFAUTS:
            if not hasattr(args,cle) and cle in recette_lr:
                setattr(args,cle,recette_lr[cle])
    c.update(taux_pages.options(args))
    c["precision_experts"] = getattr(args,"precision_experts",None) or dernier.get("architecture",{}).get("precision_experts","int4")
    c.update(champs_repartition(args) | champs_largeurs(args))
    if depart:
        base=dernier["architecture"]
        if base["source"]!=source and isinstance(train,FluxHF):
            args.debut_pages=0
        for cle in ("contexte_direct","attention_config"):
            c[cle]=base[cle]
    c.update(sft=bool(args.sft),sft_depart=args.sft_depart,pas_initial=dernier.get("step",0),
             couture=getattr(args,"couture_int4",False),cache_persistant=getattr(args,"cache_persistant",True))
    from construction_int4 import configurer, calibrer_pages
    configurer(c,args,dernier.get("architecture"),args.steps)
    if getattr(args,"branche_int4",None) is not None:
        from fusion_int4 import signature
        if depart:
            c["branche"]=dict(base=signature(depart),etage=args.branche_int4)
        elif dernier.get("branche",{}).get("etage")==args.branche_int4:
            c["branche"]=dernier["branche"]
        else:
            raise ValueError("La branche demandée ne correspond pas au checkpoint.")
    elif not depart and dernier.get("branche"):
        c["branche"]=dernier["branche"]
        if c["actif"]!=c["branche"]["etage"] or c["joint"] or args.profondeur!=1:
            raise ValueError("Reprends cette branche avec --branche-int4 et le même étage.")
    c["efficacite"]=getattr(args,"efficacite",None)
    c["placement_global"]=getattr(args,"placement_global","auto")
    c.update(profondeur=getattr(args,"profondeur",1),rotation=getattr(args,"rotation",False),auxiliaire=getattr(args,"auxiliaire",0.))
    c["collectif"]=getattr(args,"collectif",None)
    from arbitre_continu import validation as validation_jury
    if (c["collectif"] or {}).get("continu"):
        validation_jury(args,val,plan(vt,validation,val.device,args.context))
    a = Atelier(c, dossier,depart=depart)
    a.mode = args.modes[0]
    taille = a.verifier()
    from efficacite import creer
    a.strategie=creer(args,tok,a.pas,dernier.get("efficacite"))
    if a.strategie and a.strategie.distribue:
        a.strategie.identique((vars(a.calendrier),a.placement,a.model.token.state_dict(),a.arch.get("largeurs_experts"),
                                a.arch.get("largeurs_partages"),a.model.couches_etages,a.model.experts_etages,
                                a.model.top_k_etages,a.arch["contexte_direct"],a.arch["porte_contexte"]),"architecture ou placement")
        if a.pas:
            for i in ["token",*range(c["etages"])]:
                a.strategie.identique(lire(a.chemin(i)),"checkpoint")
    objectif = a.pas + args.steps
    c["recette_run"]=recette_pages(args,objectif,c["actif"],c["joint"])
    c["recette_run"].update(lr_plan=a.calendrier.plan,lr_routeur=a.calendrier.routeur,lr_lion=a.calendrier.lion)
    print(
        f"Experts paginés · {a.params:,} paramètres · Lion {a.cache.precision.upper()} + AdamW · LR {a.calendrier.plan} · base {c['lr']} · {taille / 2**30:.2f} Gio par génération",
        flush=True,
    )
    sauvegardes = Sauvegardes()
    suivi = a.suivi = SuiviDirect(a.pas, objectif, -1, 0, sauvegardes)
    if isinstance(train, FluxHF):
        flux = train.ouvrir(args.debut_pages, args.steps, etat_hf=a.curseur, annulation=arret, suivi=suivi)
    else:

        def produire(stop):
            for b, l in plan(tailles, indices, train.device, args.context):
                if stop.is_set():
                    return
                yield construire_lot(train, b, l)

        flux = (
            ouvrir_lots(produire, annulation=arret, suivi=suivi)
            if args.prefetch
            else nullcontext(produire(arret))
        )
    b, l = plan(vt, validation[:1], val.device, args.context)[0]
    temoin = construire_lot(val, b, l)
    a.octets_temoin = int(val_octets[b.cpu()].sum())
    debut = time.monotonic()
    from pilotage import CommandeKernels
    commande = CommandeKernels(suivi,a.pilote,c["kernels"],a.device.type=="cuda" and torch.cuda.get_device_capability(a.device)[0]>=8)
    if (args.reprendre_pages and (dernier.get("recette_run") or {}).get("device")==args.device
            and (dernier.get("recette_run") or {}).get("refresh")==args.refresh):
        commande.reference_pages(dossier,a.pas,args.refresh,c["actif"])
    lus = dernier.get("tokens", 0)
    suivi.demarrer()
    try:
        with flux as it:
            while a.pas < objectif:
                if a.strategie.stop(arret.is_set()) if a.strategie else arret.is_set():
                    break
                suivi.actualiser("Attente des données")
                t = time.perf_counter()
                lots = list(islice(it, a.taille_paquet(min(args.refresh, objectif - a.pas))))
                if a.strategie.stop(arret.is_set()) if a.strategie else arret.is_set():
                    break
                if a.strategie.stop(not lots) if a.strategie else not lots:
                    raise ValueError("Le corpus s’est terminé avant le nombre de pas demandé.")
                attente = time.perf_counter() - t
                a.temoin = (
                    temoin
                    if (a.pas + len(lots)) // args.report > a.pas // args.report
                    or a.pas + len(lots) == objectif
                    else None
                )
                tokens = sum(int((lot[1] != PAD).sum()) for lot in lots)
                if getattr(args,"collectif",None):
                    from collectif import capturer
                    capturer(args,lots)
                a.pilote = commande.lire(a.pilote,a.model,a.device)
                args.kernels = c["kernels"] = c["recette_run"]["kernels"] = commande.config
                stats = a.paquet(lots, lots[-1][5] if isinstance(train, FluxHF) else None)
                if a.temoin is None and len(lots)==args.refresh:
                    commande.relever(len(lots),tokens,stats["secondes"])
                stats["pilotage"] = commande.etat.copy()
                suivi.avancer(a.pas, tokens, attente, a.calendrier.dernier)
                suivi.actualiser("Paquet terminé", kernels=stats["kernels"], stockage=c["stockage"])
                lus += tokens
                print(
                    args.modes[0],
                    json.dumps(
                        dict(
                            **stats,
                            objectif=objectif,
                            tokens=lus,
                            seconds=time.monotonic() - debut,
                            tokens_paquet=tokens,
                            lr_effectif=a.calendrier.dernier,
                        )
                    ),
                    flush=True,
                )
        a.sauver_ram(final=True)
    finally:
        suivi.fermer()
        sauvegardes.fermer()
    if not arret.is_set() and not args.sft and getattr(args,"controleur_auto",False) and c["etages"]>=3 and (dernier or c["actif"]<0):
        del a
        echantillon = val[:2048,:2048].flatten()
        ids = echantillon[echantillon!=PAD][:2048].tolist()
        calibrer_pages(dossier,ids=ids,automatique=True)
