"""Mesure de pas réels sur tokens synthétiques, avec écriture puis relecture."""

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch

from config import memoire_disponible
from hierarchie import Atelier


def mesurer(
    d,
    e,
    l,
    s,
    nb=2,
    contexte=128,
    cache=256,
    dossier=".",
    refresh=1,
    stockage="disque",
    anticiper=True,
    batch=1,
):
    c = dict(
        vocab=8192,
        contexte=contexte,
        width=d,
        layers=l,
        etages=s,
        experts=e,
        top_k=2,
        partage=True,
        porte_contexte=False,
        attention_config={},
        contexte_direct=True,
        tranche=4,
        seed=19,
        batch=batch,
        source="synthétique",
        device="cuda:0",
        lr=6e-5,
        kernels=dict(mode="optimise"),
        cache_mio=cache,
        anticiper=anticiper,
        stockage=stockage,
        checkpointing=False,
        refresh=refresh,
    )
    with tempfile.TemporaryDirectory(dir=dossier, prefix=".banc-pages-") as tmp:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        a = Atelier(c, tmp)
        print(
            json.dumps(
                dict(
                    config=c,
                    params=a.params,
                    disque=a.verifier(),
                    libre=shutil.disk_usage(tmp).free,
                    ram=memoire_disponible()["libre"],
                )
            ),
            flush=True,
        )
        for k in range(nb):
            x = torch.randint(4, c["vocab"], (refresh, batch, contexte + 1))
            t = time.perf_counter()
            stats = a.paquet([(lot[:, :-1], lot[:, 1:]) for lot in x])
            torch.cuda.synchronize()
            stats.update(
                pic=torch.cuda.max_memory_allocated(),
                debit=batch * refresh * contexte / (time.perf_counter() - t),
                octets_disque=sum(f.stat().st_size for f in Path(tmp).iterdir()),
            )
            print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    mesurer(*map(int, sys.argv[1:]))
