"""Mesure locale sans checkpoint utilisateur, données synthétiques identiques."""
import tempfile
import statistics
import time

import torch
from hierarchie import Atelier


def essai(precision, placement):
    config = dict(vocab=1024,contexte=256,width=512,layers=4,etages=2,experts=8,top_k=2,
                  partage=True,porte_contexte=False,attention_config={},contexte_direct=True,
                  tranche=2,seed=19,batch=1,source="synthétique",device="cuda:0",lr=.00006,
                  kernels=dict(mode="standard"),cache_mio=64,anticiper=True,stockage="ram",
                  checkpointing=True,refresh=1,profondeur=0,precision_experts=precision,
                  placement_global=placement)
    x = torch.arange(4,260)[None]
    with tempfile.TemporaryDirectory() as d:
        a = Atelier(config,d)
        temps = []
        for i in range(7):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            debut = time.perf_counter()
            s = a.paquet([(x,x+1)])
            torch.cuda.synchronize()
            if i>=2:
                temps.append(time.perf_counter()-debut)
        print(precision,placement,a.params,round(256/statistics.median(temps),1),"tok/s",
              round(s["pic_gpu"]/2**20,1),"MiB",round(s["octets_transmis"]/2**20,1),"MiB H2D",flush=True)


if __name__=="__main__":
    for p in ("int4","bf16"):
        for mode in ("resident","pagine"):
            essai(p,mode)
            torch.cuda.empty_cache()
