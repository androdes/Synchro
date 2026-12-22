"""Exécution locale isolée des lots importés et publication de leurs résultats."""
from contextlib import closing
import json
from pathlib import Path
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile

from collaboratif import (ErreurCollab, _canonical, _ecrire_atomique, _extraire,
                          empreinte_base, empreinte_fichier, fabrique_racine, valider_params)

HERE = Path(__file__).resolve().parent


def corpus_verifie(archive, sha, dossier):
    """Le SHA-256 porte sur les octets du tar.gz, y compris les deux partitions."""
    archive = Path(archive)
    if not archive.is_file():
        raise ErreurCollab("Indique l’archive locale .tar.gz fournie par le coordinateur.")
    if empreinte_fichier(archive) != sha:
        raise ErreurCollab("SHA-256 du corpus incorrect. Aucun entraînement lancé.")
    _extraire(archive, dossier)
    candidats = list(dossier.rglob("train.txt"))
    if len(candidats) != 1:
        raise ErreurCollab("Il faut un seul dossier avec train.txt et validation.txt.")
    base = candidats[0].parent
    for fichier in ("train.txt", "validation.txt"):
        if not (base / fichier).is_file() or not (base / fichier).stat().st_size:
            raise ErreurCollab(f"Partition manquante ou vide · {fichier}")
    return base


def projet_fabrique(dossier, params, gpu):
    from fabrique import Projet
    from donnees import sources_huggingface
    valider_params("fabrique_corpus", params)
    chemin = dossier / "annotations" / (params["projet"] + ".sqlite")
    with closing(sqlite3.connect(chemin.as_uri()+"?mode=ro", uri=True)) as db:
        cfg = json.loads(db.execute("SELECT config FROM meta").fetchone()[0])
    if json.loads(json.dumps(sources_huggingface(params["recette"]))) != cfg[2]:
        raise ErreurCollab("La recette du lot diffère des sources de la base.")
    options = {}
    for spec in cfg[7:]:
        if spec == "logprobs":
            options["probabilites"] = True
        elif spec[0] == "echantillon":
            options["intervalle"] = spec[1]
        else:
            options.update(zip(("mode","court","semantique","similarite","classifieur","apprentissage"),
                               spec, strict=True))
    c = Projet(nom=params["projet"], modele=cfg[1], recette=params["recette"], validation=cfg[3],
               segment=cfg[4], plafond=cfg[5], filtre=cfg[6], seuil=params["seuil"], gpu_aux=gpu, **options)
    if not (dossier/"moteurs").exists() and (c.classifieur or c.semantique):
        moteurs = fabrique_racine()/"moteurs"
        if not moteurs.is_dir():
            raise ErreurCollab("Installe les moteurs de la Fabrique ou demande un kit avec moteurs.")
        # Seuls les encodeurs sont partagés. Les apprentissages restent propres au kit.
        (dossier/"moteurs").mkdir()
        for nom in ("qualite", "embeddings"):
            if (moteurs/nom).is_dir():
                if os.name == "nt":
                    shutil.copytree(moteurs/nom, dossier/"moteurs"/nom)
                else:
                    (dossier/"moteurs"/nom).symlink_to((moteurs/nom).resolve(), target_is_directory=True)
    return c


def executer_lot(dossier, lot, options, job, env):
    dossier = Path(dossier).resolve()
    p = lot["params"]
    gpu = options.get("gpu") or "cpu"
    run = dossier / "resultat"
    if lot["type"] == "fabrique_corpus":
        from fabrique import construire
        c = projet_fabrique(dossier, p, gpu)
        if c.mode in ("professeur", "auto") and not options.get("juge_local"):
            raise ErreurCollab("Ce projet requiert le juge local. Confirme son utilisation dans le Studio.")
        def suivi(etat):
            job["progression"] = etat["progression"]
        construire(c, lambda: False, suivi, dossier, plages=p["plages"])
        run = dossier
    elif lot["type"] == "etage_int4":
        if empreinte_base(dossier/"base") != lot["empreinte_base"]:
            raise ErreurCollab("Base INT4 du kit différente du projet.")
        archive = dossier/"corpus.tar.gz"
        if not archive.exists():
            archive = Path(options.get("archive") or "")
        batch = int(options.get("batch") or p["batch"])
        if p.get("tour") and batch != p["batch"]:
            raise ErreurCollab("Relay impose le batch commun du tour.")
        if batch < 1:
            raise ErreurCollab("Batch local invalide.")
        with tempfile.TemporaryDirectory(dir=dossier) as tmp:
            data = corpus_verifie(archive, p["corpus_sha256"], Path(tmp))
            cmd = [sys.executable, str(HERE/"app.py"), "entrainer", "--base-construction", str(dossier/"base"),
                   "--branche-int4", str(p["etage"]), "--stockage", "ram", "--out", str(run),
                   "--steps", str(p["pas"]), "--batch-size", str(batch), "--data", str(data),
                   "--seed", str(p["seed"]), "--device", gpu]
            _processus(cmd, dossier, env, job)
        if not (run/"hierarchie.json").is_file():
            raise ErreurCollab("Le moteur n’a publié aucun checkpoint.")
        manifeste = json.loads((run/"hierarchie.json").read_text())
        parent = json.loads((dossier/"base"/"hierarchie.json").read_text())
        if manifeste["step"] != parent["step"] + p["pas"]:
            raise ErreurCollab("Nombre de pas incomplet. Vérifie le journal de ce lot.")
        manifeste["branche"]["corpus_sha256"] = p["corpus_sha256"]
        _ecrire_atomique(run/"hierarchie.json", _canonical(manifeste))
    elif lot["type"] == "evaluation":
        from evaluation import mode_modele
        from sauvegarde import chemin_checkpoint
        checkpoint = dossier/"checkpoint"
        index = checkpoint/"hierarchie.json"
        mode = "int4" if index.is_file() else mode_modele(checkpoint)
        if not mode:
            raise ErreurCollab("Aucun checkpoint compatible dans le kit.")
        if mode != "int4":
            index = chemin_checkpoint(checkpoint, mode)
        cmd = [sys.executable, "-u", str(HERE/"audit_qualite.py"), str(checkpoint), mode,
               p["profil_audit"], "", str(index.stat().st_mtime_ns), json.dumps(p["graines"])]
        rapport = _processus(cmd, dossier, env, job, audit=True)
        if not rapport or rapport.get("profil") != p["profil_audit"]:
            raise ErreurCollab("L’audit n’a pas renvoyé le rapport attendu.")
        rapport.update(graines=p["graines"], etape_ou_branche=p["etape_ou_branche"])
        run.mkdir(exist_ok=True)
        _ecrire_atomique(run/"rapport.json", _canonical(rapport))
    else:
        raise ErreurCollab("Type de lot inconnu.")
    return {"run": str(run), "tache": lot["tache_id"]}


def _processus(cmd, dossier, env, job, audit=False):
    rapport = None
    journal = dossier/"execution.log"
    with journal.open("w", encoding="utf-8") as log, subprocess.Popen(
            cmd, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace") as proc:
        for ligne in proc.stdout:
            log.write(ligne)
            if audit:
                try:
                    obj = json.loads(ligne)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    if "resultat" in obj:
                        rapport = obj["resultat"]
                    if "progression" in obj:
                        job["progression"] = str(obj["progression"])
            elif ligne.strip():
                job["progression"] = ligne.strip()[:240]
                if ligne.startswith(("avec {","sans {")):
                    try:
                        point=json.loads(ligne.split(" ",1)[1])
                    except ValueError:
                        continue
                    job["mesures"]={k:point[k] for k in ("step","objectif","validation_bpb","pic_gpu",
                        "tokens_paquet","secondes","precision_experts") if k in point}
                    job["progression"]=f"{point.get('step')} / {point.get('objectif')}"
    if proc.returncode:
        raise ErreurCollab(f"Échec du lot (code {proc.returncode}). Journal local · {journal}")
    return rapport
