"""Essai isolé de la configuration proposée. Ne lit ni corpus ni optimiseur sauvegardé."""

import json
import sys
import time
from types import SimpleNamespace

import torch

from modele import Modele, entrainer_etage
from optimiseurs import optimiser
from pilotage import installer
from validation import entropie_supervisee


def essai(c):
    device = torch.device(c["device"])
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        torch.set_num_threads(2)
    torch.manual_seed(c["seed"])
    args = SimpleNamespace(moteur=c["moteur"], adam8bit=c["adam8bit"], liberer=c["liberer"], lr=1.0e-4)
    model = Modele(
        c["vocab"],
        c["contexte"],
        width=c["width"],
        layers=c["layers"],
        etages=c["etages"],
        experts=c["experts"],
        top_k=c["top_k"],
        partage=c["partage"],
        attention_config=c["attention_config"],
        largeurs_experts=c.get("largeurs_experts"), largeurs_partages=c.get("largeurs_partages"),
        porte_contexte=c["porte_contexte"],
    ).to(device)
    opt = optimiser(model, model.parameters(), device, args, False)
    pilote = installer(model, c["kernels"], device, opt)
    x = torch.randint(4, c["vocab"], (c["batch"], c["contexte"] + 1), device=device)
    y = x[:, 1:].flatten()

    def sync():
        if gpu:
            torch.cuda.synchronize(device)

    for pas in range(5):
        if pas == 2:
            sync()
            debut = time.perf_counter()
        h = ctx = model.entree(x[:, :-1])
        for i, etage in enumerate(model.etages):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu):
                h, aux = entrainer_etage(etage, model.entree_etage(i, h, ctx), c["checkpointing"])
                perte = entropie_supervisee(h, (slice(None), y), model.normes_sortie[i], model.token.weight)
            (perte + 0.01 * aux).backward()
            opt.step()
            h = h.detach()
    sync()
    duree = time.perf_counter() - debut
    if not torch.isfinite(perte):
        raise ValueError("Perte non finie pendant la sonde.")
    return dict(
        debit=round(3 * y.numel() / duree),
        pic=torch.cuda.max_memory_allocated(device) if gpu else None,
        params=sum(p.numel() for p in model.parameters()),
        replis=pilote.erreurs if pilote else {},
        appels=pilote.appels.copy() if pilote else {},
    )


if __name__ == "__main__":
    try:
        c = json.load(sys.stdin)
        if "checkpoint" in c:
            from banc_syncro import rappel
            from pathlib import Path

            resultat = rappel(Path(c["checkpoint"]), c["longueur"], torch.device(c["device"]))
        else:
            resultat = essai(c)
    except torch.OutOfMemoryError:
        resultat = dict(erreur="Mémoire insuffisante. Réduis le batch ou la largeur.")
    print(json.dumps(resultat))
