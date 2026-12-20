"""Mesures auxiliaires sur un instantané immuable du checkpoint publié."""

import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from collectif import calibrer, enregistrer, lire, revision
from sauvegarde import ecrire_atomique


def historique(f):
    return f.with_name(f.name + ".courbes.json")


def consulter(f):
    try:
        return json.loads(historique(f).read_text())
    except (OSError, ValueError):
        return {}


def mesurer(
    f,
    mode,
    pas,
    options,
    blocs,
    *,
    source=None,
    miroir=None,
    origine="lots",
    serie=None,
):
    f = Path(f)
    source = source or f
    rev = revision(source)
    etat = consulter(f)
    if serie and etat.get("serie") != serie:
        etat = {}
    points = etat.get("points", [])
    debut = time.monotonic()

    def publier(action):
        meta = dict(points=points, action=action, pas=pas, origine=origine, serie=serie)
        ecrire_atomique(historique(f), meta, json_format=True)
        if miroir:
            ecrire_atomique(miroir, meta, json_format=True)

    appareil = options.get("appareil_calibration","cpu")
    publier(("Évaluation sur " if options.get("continu") else "Calibration sur ")+appareil)
    try:
        with TemporaryDirectory(dir=f.parent, prefix=".arbitre-") as tmp:
            copie = Path(tmp) / f.name
            figer(source, copie, mode)
            import torch
            try:
                bilan = calibrer(copie, mode, options, blocs=blocs)
            except torch.cuda.OutOfMemoryError:
                if appareil=="cpu":raise
                bilan=None
            if bilan is None:
                publier("VRAM insuffisante · reprise sur CPU")
                torch.cuda.empty_cache()
                bilan=calibrer(copie,mode,dict(options,appareil_calibration="cpu"),blocs=blocs)
            data = lire(copie)
            if rev == revision(f):
                ancien = lire(f)
                if not ancien or ancien.get("automatique"):
                    enregistrer(f, rev, data)
        points[:] = [p for p in points if p["pas"] < pas]
        points.append(
            dict(pas=pas, secondes=round(time.monotonic() - debut, 2), **bilan)
        )
        publier("Mesure terminée")
        return bilan
    except Exception:
        publier("Mesure impossible")
        raise


def suivre(dossier, pid, identifiant, depart):
    """Raccordement à chaud d'un run dense Atelier déjà lancé."""
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    f = dossier / "avec.pt"
    miroir = Path(__file__).parent / "studio_web" / ("jury-" + identifiant + ".json")
    (cache,) = dossier.glob(".validation-atelier-*.pt")
    table, tailles, _ = torch.load(cache, map_location="cpu", weights_only=True)
    # 64 fenêtres différentes, un bloc par fenêtre. Aucun texte n'est publié.
    blocs = []
    for i in torch.linspace(0, len(table) - 1, min(len(table), 64)).long():
        t = table[i, : min(129, int(tailles[i]) + 1)].long()
        blocs.append((t[:-1], t[1:]))
    options = json.loads(f.with_suffix(".json").read_text())["recette_run"]["collectif"]
    fait = None
    while True:
        if os.name == "nt":
            import psutil
            actif = psutil.pid_exists(pid)
        else:
            actif = Path(f"/proc/{pid}").exists()
        source = depart or f
        try:
            rev = revision(source)
            if rev != fait:
                meta = torch.load(
                    source, map_location="cpu", weights_only=True, mmap=os.name != "nt"
                )
                pas = meta["step"]
                del meta
                if rev != revision(source):
                    continue
                print("Calibration", pas, flush=True)
                bilan = mesurer(
                    f,
                    "avec",
                    pas,
                    options,
                    blocs,
                    source=source,
                    miroir=miroir,
                    origine="validation",
                    serie=identifiant,
                )
                print(pas, json.dumps(bilan), flush=True)
                fait = rev
                if depart:
                    depart.unlink()
                    depart = None
                continue
        except Exception:
            import traceback

            traceback.print_exc()
            time.sleep(8)
        if not actif:
            break
        time.sleep(2)


# Une invocation CLI entraîne un run. Les écritures arrivent du fil de sauvegarde.
_session = None
INTERVALLE = 500


def initialiser(args):
    global _session
    from uuid import uuid4
    from concurrent.futures import ThreadPoolExecutor

    _session = dict(
        pool=ThreadPoolExecutor(max_workers=1),
        tache=None,
        serie=uuid4().hex,
        blocs=args.blocs_collectifs,
        echantillon=None,
        options=args.collectif,
    )


def limite(pas, taille):
    return min(taille, INTERVALLE - pas % INTERVALLE) if _session else taille


def echeance(pas):
    return bool(_session and pas > 0 and pas % INTERVALLE == 0)


def figer(source, copie, mode):
    os.link(source, copie)
    if mode == "int4":
        m = json.loads(copie.read_text())
        for i in [*range(m["architecture"]["etages"]), "token"]:
            nom = f"page-{m['generation']}-{i}.pt"
            os.link(source.parent / nom, copie.parent / nom)
    if revision(copie) != revision(source):
        raise ValueError("Changement de checkpoint pendant la prise d’image.")


def lancer_cpu(tmp, f, mode, pas, options, blocs, serie):
    import subprocess, sys, torch

    with tmp:
        donnees = Path(tmp.name) / "blocs.pt"
        cible=os.environ.get("SYNCRO_AUXILIAIRE","cpu")
        torch.save((dict(options,appareil_calibration=cible), blocs), donnees)
        env = dict(
            os.environ,
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
        )
        if cible=="cpu":env["CUDA_VISIBLE_DEVICES"]=""
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--mesure",
                str(f.resolve()),
                mode,
                str(pas),
                str(donnees.resolve()),
                serie,
            ],
            env=env,
            check=True,
        )


def publier_checkpoint(f, mode, pas, *, final=False, etat=None):
    s = _session
    if not s:
        return
    try:
        if etat and etat["pas"]:
            o = s["options"]
            n = (
                json.loads(f.read_text())["architecture"]["etages"]
                if mode == "int4"
                else json.loads(f.with_suffix(".json").read_text())["etages"]
            )
            enregistrer(
                f,
                revision(f),
                dict(
                    params=[p.tolist() for p in etat["params"]],
                    attention=[p.tolist() for p in etat["attention"]],
                    gains={},
                    etages=n,
                    automatique=True,
                    bilan=None,
                    k=o["k"],
                    memoire=False,
                ),
            )
        if not (final or echeance(pas)):
            return
        if s["tache"] and not s["tache"].done():
            if not final:
                print(f"Arbitre · pas {pas} ignoré, mesure précédente encore en cours", flush=True)
                return
            try:
                s["tache"].result()
            except Exception as exc:
                print("Arbitre · mesure précédente impossible", exc, flush=True)
        if (
            final
            and consulter(f).get("serie") == s["serie"]
            and (lire(f) or {}).get("bilan")
        ):
            return
        tmp = TemporaryDirectory(dir=f.parent, prefix=".jury-")
        try:
            figer(f, Path(tmp.name) / f.name, mode)
            if s["echantillon"] is None:
                blocs = list(s["blocs"])
                if len(blocs) >= 4 and sum(y.numel() for _, y in blocs) >= 512:
                    s["echantillon"] = blocs
            s["tache"] = s["pool"].submit(
                lancer_cpu,
                tmp,
                f,
                mode,
                pas,
                s["options"],
                s["echantillon"] or list(s["blocs"]),
                s["serie"],
            )
        except Exception:
            tmp.cleanup()
            raise
        if final:
            s["tache"].result()
    except Exception as exc:
        print("Arbitre non calibré ·", exc, flush=True)


def terminer():
    global _session
    if _session:
        _session["pool"].shutdown()
        _session = None


def courbes_dossier(dossier):
    fichiers = [
        p
        for p in Path(dossier).glob("*.courbes.json")
        if p.is_file() and not p.is_symlink()
    ]
    try:
        return (
            json.loads(max(fichiers, key=lambda p: p.stat().st_mtime_ns).read_text())
            if fichiers
            else {}
        )
    except (OSError, ValueError):
        return {}


def travail(argv):
    import torch

    os.nice(10)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    f, mode, pas, donnees, serie = argv
    f = Path(f)
    options, blocs = torch.load(donnees, map_location="cpu", weights_only=True)
    cible=options.get("appareil_calibration","cpu")
    if cible.startswith("cuda"):
        if torch.cuda.device_count()<=torch.device(cible).index:
            options["appareil_calibration"]="cpu"
        else:
            torch.cuda.set_device(cible)
            if torch.cuda.mem_get_info(cible)[0] < 1024**3:
                options["appareil_calibration"]="cpu"
    bilan = mesurer(
        f,
        mode,
        int(pas),
        options,
        blocs,
        source=Path(donnees).parent / f.name,
        origine="validation" if options.get("continu") else "lots",
        serie=serie,
    )
    print("COLLECTIF", json.dumps(bilan), flush=True)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "--mesure":
        travail(sys.argv[2:])
    else:
        suivre(
            Path(sys.argv[1]),
            int(sys.argv[2]),
            sys.argv[3],
            Path(sys.argv[4]) if len(sys.argv) > 4 else None,
        )
