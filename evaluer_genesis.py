"""Évaluation fixe de la sortie complète, indépendante du routage de sortie du Studio."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from genesis import CORPUS, verifier
from inference_pages import charger_pages, revision
from validation import entropie_supervisee, supervision


def fenetres(path, tok, longueur, nombre=128):
    # Écarter le premier segment utilisé pour le témoin par le moteur.
    taille = path.stat().st_size
    with path.open("rb") as f:
        for i in range(1, nombre+1):
            f.seek(taille*i//(nombre+1))
            f.readline()
            texte = f.read(65536).decode("utf-8", errors="ignore")
            ids = tok.encode(texte, add_special_tokens=False).ids[:longueur+1]
            if len(ids) != longueur+1 or any(t < 4 for t in ids):
                raise ValueError(f"Fenêtre {i} invalide. Vérifie le corpus et le tokenizer ByteLevel.")
            yield ids


@torch.inference_mode()
def mesurer(dossier, validation, device):
    index = dossier / "hierarchie.json"
    version = revision(index)
    meta = json.loads(index.read_text())
    if meta.get("branche") or meta.get("fusion") or meta.get("sft_masque"):
        raise ValueError("Mesure réservée aux phases de pré-entraînement E et G.")
    (m, tok, dev), cache, pas = charger_pages(dossier, device, 512, 2, False)
    sommes = [0.] * m.nb_etages
    hachage = hashlib.sha256()
    n = 0
    for ids in fenetres(validation, tok, m.contexte):
        hachage.update(json.dumps(ids).encode())
        t = torch.tensor([ids], device=dev)
        x, y = t[:, :-1], t[:, 1:]
        n += y.numel()
        selection = supervision(y, dev)
        ctx = h = m.entree(x)
        for i in range(m.nb_etages):
            h = m.executer_etage(i, h, ctx)
            sommes[i] += float(entropie_supervisee(h, selection, m.normes_sortie[i],
                                                   m.token.weight, reduction="sum"))
    if revision(index) != version:
        raise ValueError("Le checkpoint a changé pendant la mesure.")
    return dict(pas=pas, tokens_entrainement=meta["tokens"], cibles=n,
                appareil=str(dev), precision=str(m.token.weight.dtype),
                tokenizer=hashlib.sha256(meta["tokenizer"]["json"].encode()).hexdigest(),
                fenetres=hachage.hexdigest(), bits_par_token=[s/(n*math.log(2)) for s in sommes])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--corpus", type=Path, default=CORPUS)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    verifier(args.corpus)
    print(json.dumps(mesurer(args.checkpoint, args.corpus/"validation.txt", args.device),
                     indent=2, allow_nan=False))
