"""Comparaison locale en lecture seule sur un checkpoint INT4."""
import argparse
import gc
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from inference_pages import charger_pages, regler_cache
from modeling_syncro import iterer_jetons


def mesurer(args, mode):
    depart = time.perf_counter()
    charge, cache, pas = charger_pages(args.dossier,args.device,args.cache,4,True)
    modele, tok, device = charge
    ids = [1]+tok.encode(args.texte,add_special_tokens=False).ids
    if len(ids)+args.tokens>modele.contexte:
        raise ValueError("Réduis la longueur du test.")
    torch.cuda.synchronize(device)
    debut = time.perf_counter()
    regler_cache(modele,cache,SimpleNamespace(projection="auto" if mode else "non",
                  favoris=mode, prediction=mode, placement_auto=mode))
    def essai(n):
        stats = {"performance":dict(kv=mode,speculation=args.brouillon if mode else 0)}
        suite = list(iterer_jetons(modele,ids,n,0,19,stats=stats))
        torch.cuda.synchronize(device)
        return suite,stats
    essai(4)
    t = time.perf_counter()
    suite,stats = essai(args.tokens)
    vitesse = len(suite)/(time.perf_counter()-t)
    print(pas,"auto" if mode else "standard",round(t-debut,3),"s préparation",len(suite),
          round(vitesse,2),"tok/s",round(time.perf_counter()-depart,3),"s avec chargement",stats,cache.bilan(),flush=True)
    cache.valeurs.clear()
    cache.frequences.clear()
    return vitesse,suite,pas


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dossier",type=Path)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--cache",type=int,default=384)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--brouillon",type=int,choices=range(5),default=0)
    p.add_argument("--texte",default="La capitale de la France est")
    args = p.parse_args()
    valeurs = [[],[]]
    reference = None
    for mode in [False,True,True,False]*2:
        vitesse,suite,pas = mesurer(args,mode)
        if reference is None:
            reference = suite,pas
        if reference[1]!=pas:
            raise RuntimeError("Checkpoint modifié pendant la mesure.")
        print("Suite identique",reference[0]==suite)
        valeurs[mode].append(vitesse)
        gc.collect()
        torch.cuda.empty_cache()
    a,b = map(statistics.median,valeurs)
    print("Médianes",a,b,"tok/s",100*(b/a-1),"%")
