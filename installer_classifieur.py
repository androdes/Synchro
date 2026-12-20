"""Télécharge le classifieur qualité local utilisé par le tri intelligent de la Fabrique.

Usage : python installer_classifieur.py [--repo DEPOT] [--json]
Le dépôt par défaut est public ; rien n'est envoyé automatiquement vers Hugging Face
au-delà du téléchargement des poids.
"""
import argparse
import json
import sys
from pathlib import Path

from fabrique import RACINE

DEPOT_DEFAUT = "HuggingFaceFW/fineweb-edu-classifier"


def principal():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEPOT_DEFAUT,
                        help="Dépôt Hugging Face du classifieur qualité")
    parser.add_argument("--json", action="store_true", help="Une ligne JSON sur la sortie standard")
    args = parser.parse_args()

    destination = RACINE / "moteurs" / "qualite"
    try:
        from huggingface_hub import snapshot_download
        destination.mkdir(parents=True, exist_ok=True)
        snapshot_download(args.repo, local_dir=str(destination))
        rapport = {"etat": "pret", "repo": args.repo, "dossier": str(destination)}
    except Exception as exc:  # réseau indisponible, dépôt introuvable, espace insuffisant…
        rapport = {"etat": "erreur", "repo": args.repo, "details": str(exc)[:400]}
    if args.json:
        print(json.dumps(rapport, ensure_ascii=False))
    else:
        print(f"{rapport['etat']} · {rapport.get('dossier') or rapport.get('details', '')}")
    return 0 if rapport["etat"] == "pret" else 1


if __name__ == "__main__":
    sys.exit(principal())