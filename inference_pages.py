"""Lecture seule des checkpoints INT4 de l’Atelier pour le banc d’essai."""
import json
import time
from pathlib import Path
from pickle import UnpicklingError

import os
import torch
from tokenizers import Tokenizer
from torch import nn

from contexte_long import deplier
from experts_pages import Banque, Cache
from modeling_syncro import construire_modele


class BanqueLecture(Banque):
    """Les entrées du cache sont des spécialistes, indépendamment du découpage disque."""

    def __init__(self, d, routeur, tranche, cache, blocs, groupe):
        super().__init__(d, len(routeur.experts), tranche, cache, 0, blocs, routeur.largeur)
        self.etat = []
        self.groupe = groupe
        lignes = self.pas // 128
        if len(blocs) != (self.n + tranche - 1) // tranche:
            raise ValueError("Nombre de tranches INT4 incohérent.")
        for i, bloc in enumerate(blocs):
            # Les deux tenseurs suivants du fichier appartiennent à Lion.
            codes, echelles = bloc[:2]
            self.etat.extend(zip(codes.split(lignes), echelles.split(lignes), strict=True))

    def __call__(self, x, indices, poids, pilote):
        # Un seul transfert de la liste des routes vers le CPU par couche.
        ids = indices.flatten()
        if x.size(0) == 1:
            actifs = [(j, slice(r, r+1)) for r, j in enumerate(ids.tolist())]
            ordre = torch.arange(ids.numel(), device=x.device)
        else:
            ordre = ids.argsort()
            actifs, debut = [], 0
            for j, nb in enumerate(torch.bincount(ids, minlength=self.n).tolist()):
                if nb:
                    actifs.append((j, slice(debut, debut+nb)))
                    debut += nb
        if self.cache.flux and self.cache.prediction and x.size(0)==1:
            self.cache.anticiper_route(self,actifs)
        resultat = torch.zeros_like(x)
        groupe = []
        for numero, (j, plage, data) in enumerate(self.cache.parcourir(self, actifs), 1):
            self.cache.memoriser((self, j), data)
            groupe.append((plage, data))
            if len(groupe) == self.groupe or numero == len(actifs):
                self.projeter(x, poids, ordre, groupe, resultat)
                groupe.clear()
        return resultat

    def projeter(self, x, poids, ordre, groupe, resultat):
        tailles = [s.stop-s.start for s, _ in groupe]
        positions = ordre[groupe[0][0].start:groupe[-1][0].stop]
        paire = groupe[0][1] if len(groupe) == 1 else tuple(
            torch.cat(t) for t in zip(*(data for _, data in groupe), strict=True)
        )
        cache = self.cache
        if (x.size(0)==1 and cache.fusion and x.is_cuda and not cache.repli
                and self.d%8==self.h%8==0):
            try:
                from projection_int4 import projeter
                cle = f"{self.d}x{self.h}x{len(groupe)}"
                def rapide():
                    return projeter(paire,x,self.h,self.pas)
                if getattr(cache,"calibrer",False) and cle not in cache.mesures:
                    import time
                    def classique():
                        w = deplier(paire,x.device,x.dtype).view(len(groupe),self.pas)
                        return self.calcul(x.expand(len(groupe),-1),w,tailles,dtype=x.dtype)
                    def mesurer(fn):
                        y = fn()
                        torch.cuda.synchronize(x.device)
                        debut = time.perf_counter()
                        for _ in range(5):
                            fn()
                        torch.cuda.synchronize(x.device)
                        return y, (time.perf_counter()-debut)*200
                    ref,ms = mesurer(classique)
                    y,ms2 = mesurer(rapide)
                    err = float((y-ref).float().norm()/ref.float().norm().clamp_min(1e-8))
                    cache.mesures[cle] = dict(reference_ms=ms,fusion_ms=ms2,
                                              actif=ms2<ms*.95 and err<.02)
                if cache.mesures.get(cle,{}).get("actif",True):
                    z = rapide()
                    resultat.add_((z*poids.flatten()[positions,None]).to(x.dtype).sum(0))
                    cache.ouvertures += 1
                    return
            except (ImportError,RuntimeError,AssertionError,OSError):
                cache.repli = True
        w = (paire[0].to(x.dtype) if cache.precision=="bf16" else deplier(paire,x.device,x.dtype)).view(len(groupe),self.pas)
        for experts, plage, ns in self.decouper(tailles):
            pos = positions[plage]
            lignes = pos // poids.shape[-1]
            z = self.calcul(x[lignes], w[experts], ns, dtype=x.dtype)
            resultat.index_add_(0, lignes, (z * poids.flatten()[pos, None]).to(x.dtype))


def revision(fichier):
    stat = fichier.stat()
    return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size


def fichier(dossier, nom):
    chemin = dossier / nom
    if chemin.is_symlink() or not chemin.is_file():
        raise ValueError(f"Checkpoint INT4 incomplet ou lien non autorisé · {nom}")
    return chemin


def charger_pages(dossier: Path, appareil, cache_mio, groupe, anticiper, etages_dynamiques=False):
    index = fichier(dossier, "hierarchie.json")
    version = revision(index)
    meta = json.loads(index.read_text(encoding="utf-8"))
    arch = meta["architecture"]
    generation = meta["generation"]
    if generation not in (0, 1) or not 1 <= arch["tranche"] <= 32:
        raise ValueError("Manifeste paginé incompatible.")
    device = torch.device(appareil)
    if device.type == "cuda" and (not torch.cuda.is_available() or
                                  (device.index or 0) >= torch.cuda.device_count()):
        raise ValueError("Ce GPU est indisponible. Choisis le CPU ou un autre GPU.")
    gpu = device.type == "cuda"
    dtype = torch.bfloat16 if gpu and torch.cuda.get_device_capability(device)[0] >= 8 else torch.float32
    model = construire_modele(arch)
    for r in model.routeurs():
        r.experts = nn.ModuleList(nn.Identity() for _ in r.experts)
    cache = Cache(device, cache_mio if gpu else 0, anticiper and gpu)

    cache.precision = arch.get("precision_experts","int4")
    if cache.precision not in ("int4","bf16"):
        raise ValueError("Précision inconnue.")

    def ouvrir(nom):
        path = fichier(dossier, f"page-{generation}-{nom}.pt")
        # Les pages restent adossées aux fichiers. Aucun moment Lion/AdamW n'est copié.
        return torch.load(path, weights_only=True, map_location="cpu", mmap=os.name != "nt")

    def installer(modules, poids):
        modules.load_state_dict(poids, strict=True, assign=True)
        modules.to(device=device, dtype=dtype)

    installer(model.token, ouvrir("token")["poids"])
    # Copies maîtresses immuables. Les hooks couvrent aussi les chemins
    # de génération qui appellent les blocs directement.
    import weakref
    niveaux = weakref.ref(model.etages)
    originaux = []
    actif = None
    cache.changements = cache.octets_communs = 0

    def activer(i):
        def entrer(bloc, args):
            nonlocal actif
            if actif==i:
                return
            etages = niveaux()
            if actif is not None:
                etages[actif].load_state_dict(originaux[actif],assign=True)
            etages[i].to(device=device)
            cache.octets_communs += sum(t.nbytes for t in originaux[i].values())
            cache.changements += 1
            actif = i
        return entrer

    for i, etage in enumerate(model.etages):
        etat = ouvrir(i)
        modules = nn.ModuleList([etage, model.normes_sortie[i]])
        if gpu and etages_dynamiques and model.nb_etages>1:
            modules.load_state_dict(etat["commun"],strict=True,assign=True)
            etage.to(dtype=dtype)
            model.normes_sortie[i].to(device=device,dtype=dtype)
            originaux.append(etage.state_dict())
            etage[0].register_forward_pre_hook(activer(i))
        else:
            installer(modules,etat["commun"])
        for r, blocs in zip(model.routeurs(i), etat["banques"], strict=True):
            r.banque = BanqueLecture(arch["width"], r, arch["tranche"], cache, blocs, groupe)
        del etat
    # Une sauvegarde remplace les fichiers par renommage atomique. Une fois toutes
    # les vues ouvertes, elles restent sur les mêmes inodes durant la réponse.
    if revision(index) != version:
        raise ValueError("Une sauvegarde vient de se terminer. Relance la génération sur le nouveau pas.")
    from controleur_sortie import lire
    model.revision_collectif = [version[2],version[3],version[1]]
    model.controleur_int4 = lire(index,version[2])
    tokenizer = Tokenizer.from_str(meta["tokenizer"]["json"])
    return (model.eval().requires_grad_(False), tokenizer, device), cache, meta["step"]


def regler_cache(model,cache,c):
    from config import memoire_disponible
    banques = [r.banque for r in model.routeurs()]
    cache.predictif = getattr(c,"favoris",False)
    cache.fusion = cache.precision=="int4" and getattr(c,"projection","non")!="non"
    cache.calibrer = getattr(c,"projection","non")=="auto"
    cache.prediction = getattr(c,"prediction",False)
    for a,b in zip(banques,banques[1:]):
        a.suivant = b
    cache.placement = "mmap" if os.name!="nt" else "RAM"
    if not getattr(c,"placement_auto",False):
        return
    total = sum(t.nbytes for b in banques for paire in b.etat for t in paire)
    if cache.device.type=="cuda":
        libre = torch.cuda.mem_get_info(cache.device)[0]
        cache.max = min(cache.max,int(libre*.5))
        if total<=cache.max:
            for b in banques:
                for i,data in enumerate(b.etat):
                    cache.memoriser((b,i),cache.lire((b,i),data))
            cache.placement = "VRAM"
            return
    if os.name!="nt" and total<(memoire_disponible()["libre"] or 0)*.25:
        for b in banques:
            b.etat = [tuple(t.clone() for t in paire) for paire in b.etat]
        cache.placement = "RAM"


def inferer(dossier, c, generer):
    debut = time.perf_counter()
    cache = None
    try:
        try:
            charge, cache, pas = charger_pages(dossier, c.appareil_int4, c.cache_int4,
                                               c.groupe_int4, c.anticiper_int4, getattr(c,"etages_dynamiques",False))
        except (KeyError, TypeError, IndexError, EOFError, UnpicklingError) as exc:
            raise ValueError("Checkpoint paginé incomplet ou incompatible.") from exc
        regler_cache(charge[0],cache,c)
        resultat = generer(charge)
        resultat["int4"] = dict(changements=cache.changements,octets_communs=cache.octets_communs,precision=cache.precision,total_s=time.perf_counter()-debut, pas=pas, appareil=str(charge[2]), succes=cache.succes,
                                  octets=cache.transferts if charge[2].type == "cuda" else 0,
                                  cache=cache.taille, placement=cache.placement, **cache.bilan())
        return resultat
    finally:
        if cache is not None:
            cache.valeurs.clear()
            cache.frequences.clear()
            cache.attente = None
            if cache.device.type == "cuda":
                del charge
                cache.slots.clear()
