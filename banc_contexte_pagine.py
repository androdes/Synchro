"""Contrôle de la position sur 1 Mi tokens synthétiques. Ne mesure pas le rappel."""
import tempfile
import time

import torch
from hierarchie import Atelier


def parcours(precision,bits):
    cible,segment=1048576,4096
    c=dict(vocab=512,contexte=cible,segment=segment,deport=True,width=64,layers=2,
           etages=2,experts=4,top_k=2,partage=True,porte_contexte=False,
           attention_config=dict(fenetres=[512],page=512,distantes=[1],cpu=True,bits=bits,facteur=16),
           contexte_direct=True,tranche=2,seed=19,batch=1,source="synthétique",device="cuda:0",
           lr=.00006,kernels=dict(mode="standard"),cache_mio=4,anticiper=True,stockage="ram",
           checkpointing=True,refresh=1,profondeur=0,precision_experts=precision,placement_global="auto")
    with tempfile.TemporaryDirectory() as d:
        atelier=Atelier(c,d)
        atelier.caches=[[[None]] for _ in range(2)]
        texte=torch.randint(4,512,(1,cible+1),generator=torch.Generator().manual_seed(19))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        debut=time.perf_counter()
        pic=0
        for pos in range(0,cible,segment):
            fin=pos+segment
            atelier.progression=dict(position=fin,palier=cible,bits_kv=bits)
            stats=atelier.paquet([(texte[:,pos:fin],texte[:,pos+1:fin+1])])
            pic=max(pic,stats["pic_gpu"])
            assert stats["gradient"]["placement"]=="pagine"
            assert all(niveau[0][0].position==fin for niveau in atelier.caches)
            if fin%(cible//4)==0:
                torch.cuda.synchronize()
                print(precision,fin,"positions",atelier.pas,"pas",round(fin/(time.perf_counter()-debut),1),
                      "tok/s",round(pic/2**20,2),"MiB",flush=True)
        atelier.sauver_ram(final=True)


if __name__=="__main__":
    parcours("bf16",0)
    parcours("int4",4)
