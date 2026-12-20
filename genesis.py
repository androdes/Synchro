"""Plan de référence Genesis 7B. Sans --lancer, ne démarre aucun entraînement."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

RACINE = Path(__file__).resolve().parent
CORPUS = Path("corpus_qwen/pret/genesis")
PHASES = ["E0"] + [f"{type_}{i}" for i in range(1, 7) for type_ in ("E", "G")]
AJOUT = dict(couches=5, experts=64, top_k=2, specialiste=1472, partage=1024)
ATELIER = dict(packing=True, recycler=True, dedup=True, proches=False,
               pedagogie="domaine", seuil=0, unite="tokens", langue="toutes", etages={})


def verifier(dossier):
    fichiers = ("train.txt", "validation.txt", "bilan.json", "annotations.jsonl")
    lignes = (dossier / "genesis.sha256").read_text().splitlines()
    if len(lignes) != len(fichiers):
        raise ValueError("Manifeste incomplet. Voir docs/genesis/protocole.md.")
    for ligne, nom in zip(lignes, fichiers):
        attendu, fichier = ligne.split()
        if fichier != nom:
            raise ValueError(f"Fichier attendu dans le manifeste : {nom}")
        h = hashlib.sha256()
        with (dossier / nom).open("rb") as f:
            for bloc in iter(lambda: f.read(4 << 20), b""):
                h.update(bloc)
        if h.hexdigest() != attendu:
            raise ValueError(f"{nom} diffère de la version de référence.")


def pas(phase):
    tokens = 3_000_000_000 if phase == "E0" else 100_000_000 if phase[0] == "E" else 10_000_000
    return (tokens + 8191) // 8192


def commande(phase, donnees, sortie):
    i = int(phase[1:])
    ajout = phase[0] == "E" and i > 0
    args = [sys.executable, "app.py", "entrainer", "--data", str(donnees),
            "--out", str(sortie / phase), "--stockage", "ram", "--device", "cuda:0",
            "--modes", "avec", "--context", "1024", "--batch-size", "8",
            "--steps", str(pas(phase)), "--seed", "19", "--lr", "0.00006",
            "--report", "250", "--refresh", "10", "--sauvegarde-minutes", "10",
            "--etages", str(i+1), "--layers", str(5*(i+1)), "--width", "1024",
            "--experts", "64", "--top-k", "2", "--partage", "--vocab-size", "32768",
            "--largeurs-experts", "1472", "--largeurs-partages", "1024",
            "--tranche", "8", "--cache-mio", "1152", "--anticiper", "--prefetch",
            "--kernels", json.dumps(dict(mode="optimise", ordonnanceur=True)),
            "--atelier-corpus", json.dumps(ATELIER),
            "--profondeur", "0" if phase[0] == "G" else "1", "--placement-global", "auto"]
    if i:
        precedent = PHASES[PHASES.index(phase)-1]
        args += ["--base-construction", str(sortie / precedent), "--gradient-checkpointing"]
        if ajout:
            args += ["--construction-int4", json.dumps(dict(actif=i, joint=-1, ajout=AJOUT))]
        else:
            # La base issue de l’ajout enregistre les listes complètes.
            for cle, valeur in (("couches-etages",5), ("experts-etages",64),
                                ("top-k-etages",2), ("largeurs-experts",1472), ("largeurs-partages",1024)):
                option = "--"+cle
                valeur = ",".join([str(valeur)]*(i+1))
                if option in args:
                    args[args.index(option)+1] = valeur
                else:
                    args += [option,valeur]
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, default=CORPUS)
    p.add_argument("--sortie", type=Path, default=Path("essais/genesis"))
    p.add_argument("--phase", choices=PHASES)
    p.add_argument("--verifier", action="store_true", help="Vérifier les quatre empreintes du corpus")
    p.add_argument("--lancer", action="store_true", help="Entraîner une seule phase explicitement choisie")
    a = p.parse_args()
    if a.lancer and not a.phase:
        p.error("Choisis une seule --phase.")
    if a.verifier or a.lancer:
        try:
            verifier(a.corpus)
        except (OSError,ValueError) as exc:
            p.error(str(exc))
        print("Corpus Genesis vérifié.", flush=True)
    for phase in ([a.phase] if a.phase else PHASES):
        cmd = commande(phase,a.corpus.resolve(),a.sortie.resolve())
        print(phase, pas(phase), "pas", shlex.join(cmd), flush=True)
        if a.lancer:
            if (a.sortie / phase).exists():
                p.error("La destination existe déjà. Conserve-la et utilise un nouveau dossier.")
            if phase != "E0":
                parent = a.sortie / PHASES[PHASES.index(phase)-1] / "hierarchie.json"
                if not parent.is_file():
                    p.error(f"Checkpoint précédent manquant · {parent}")
                attendu = sum(map(pas,PHASES[:PHASES.index(phase)]))
                if json.loads(parent.read_text())["step"] != attendu:
                    p.error("Le pas du checkpoint précédent ne correspond pas au protocole.")
            return subprocess.call(cmd,cwd=RACINE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
