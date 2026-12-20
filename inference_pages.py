"""Lecture seule des checkpoints INT4 de l’Atelier pour le banc d’essai."""
import json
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
        super().__init__(d, len(routeur.experts), tranche, cache, 0, [], routeur.largeur)
        self.groupe = groupe
        lignes = self.pas // 128
        if len(blocs) != (self.n + tranche - 1) // tranche:
            raise ValueError("Nombre de tranches INT4 incohérent.")
        for i, bloc in enumerate(blocs):
            # Les deux tenseurs suivants du fichier appartiennent à Lion.
            codes, echelles = bloc[:2]
            nb = min(tranche, self.n - i * tranche)
            if (codes.dtype != torch.uint8 or codes.shape != (nb*lignes, 64)
                    or echelles.shape != (nb*lignes, 1) or not echelles.is_floating_point()):
                raise ValueError("Dimensions ou type des poids INT4 incompatibles.")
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
        w = deplier(paire, x.device, x.dtype).view(len(groupe), self.pas)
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


def charger_pages(dossier: Path, appareil, cache_mio, groupe, anticiper):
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

    def ouvrir(nom):
        path = fichier(dossier, f"page-{generation}-{nom}.pt")
        # Les pages restent adossées aux fichiers. Aucun moment Lion/AdamW n'est copié.
        return torch.load(path, weights_only=True, map_location="cpu", mmap=os.name != "nt")

    def installer(modules, poids):
        modules.load_state_dict(poids, strict=True, assign=True)
        modules.to(device=device, dtype=dtype)

    installer(model.token, ouvrir("token")["poids"])
    for i, etage in enumerate(model.etages):
        etat = ouvrir(i)
        installer(nn.ModuleList([etage, model.normes_sortie[i]]), etat["commun"])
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


def inferer(dossier, c, generer):
    cache = None
    try:
        try:
            charge, cache, pas = charger_pages(dossier, c.appareil_int4, c.cache_int4,
                                               c.groupe_int4, c.anticiper_int4)
        except (KeyError, TypeError, IndexError, EOFError, UnpicklingError) as exc:
            raise ValueError("Checkpoint paginé incomplet ou incompatible.") from exc
        resultat = generer(charge)
        resultat["int4"] = dict(pas=pas, appareil=str(charge[2]), succes=cache.succes,
                                  octets=cache.transferts if charge[2].type == "cuda" else 0,
                                  cache=cache.taille)
        return resultat
    finally:
        if cache is not None:
            cache.valeurs.clear()  # rompt le cycle cache → banque → cache
            if cache.device.type == "cuda":
                del charge
                cache.slots.clear()
