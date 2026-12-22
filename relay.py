"""Synchro Relay · rotations synchronisées sur une base paginée commune."""
from contextlib import closing
import json
from pathlib import Path
import secrets
import sqlite3
import sys
import tempfile
import tarfile

from collaboratif import ErreurCollab, _temps, empreinte_base, empreinte_fichier
from execution_collab import HERE, corpus_verifie, _processus
from fusion_int4 import manifeste, page


def lire(db):
    row = db.execute("SELECT valeur FROM meta WHERE cle='relay'").fetchone()
    return json.loads(row[0]) if row else None


def enregistrer(db, etat):
    db.execute("INSERT OR REPLACE INTO meta VALUES ('relay',?)", (json.dumps(etat),))


def plan(base, options, tour=1):
    m = manifeste(Path(base))
    a = m["architecture"]
    n = a["etages"]
    if n < 2 or m.get("branche") or m.get("fusion") or m.get("sft_masque"):
        raise ErreurCollab("Choisis une base paginée alignée avec au moins deux étages.")
    noms = [s.strip() for s in str(options.get("machines","")).split(",")]
    if not all(0 < len(s) <= 40 for s in noms) or len(set(noms)) != len(noms) or not 2 <= len(noms) <= n:
        raise ErreurCollab(f"Indique de 2 à {n} pseudos distincts, séparés par des virgules.")
    pas, batch, global_ = (options.get(k) for k in ("pas","batch","global"))
    if not all(type(v) is int and v > 0 for v in (pas,batch,global_)):
        raise ErreurCollab("Pas locaux, batch et pas globaux doivent être positifs.")
    taille = sum(page(Path(base),m,i).stat().st_size for i in ["token",*range(n)])
    return dict(tour=tour, precision=a.get("precision_experts","int4"), base_pas=m["step"],
                affectations=[noms[(i+1-tour)%len(noms)] for i in range(n)],
                suivant=[noms[(i-tour)%len(noms)] for i in range(n)],
                lots=n, pas=pas, batch=batch, consolidation=global_, octets_base=taille,
                positions=(pas*n+global_)*batch*a["contexte"], seed=a.get("seed",19))


def ouvrir(projet, options):
    with projet._conn() as db:
        ancien = lire(db)
    if ancien:
        if not ancien.get("sortie") or options.get("tour") != ancien["tour"]:
            raise ErreurCollab("Tour déjà ouvert ou incomplet.")
        options = ancien["options"]
        base = ancien["sortie"]
        tour = ancien["tour"]+1
        cle = ancien["signature"]
    else:
        base = projet.manifeste.get("base")
        if not base:
            raise ErreurCollab("Associe une base paginée.")
        tour, cle = 1, projet.manifeste["empreinte_base"]
    p = plan(base,options,tour)
    archive = Path(options.get("archive") or "").resolve()
    if not ancien and archive.is_dir() and options.get("archive"):
        source = archive
        archive = projet.dossier/f"corpus-{secrets.token_hex(5)}.tar.gz"
        try:
            with tarfile.open(archive,"w:gz",compresslevel=1) as tar:
                for nom in ("train.txt","validation.txt"):
                    fichier = source/nom
                    if fichier.is_symlink() or not fichier.is_file() or not fichier.stat().st_size:
                        raise ErreurCollab(f"Fichier absent ou vide · {nom}")
                    tar.add(fichier,arcname=nom)
        except Exception:
            archive.unlink(missing_ok=True)
            raise
    if not archive.is_file() or not archive.name.endswith(".tar.gz"):
        raise ErreurCollab("Choisis une archive .tar.gz avec train.txt et validation.txt.")
    sha = empreinte_fichier(archive)
    if ancien and sha != ancien["sha"]:
        raise ErreurCollab("Le corpus a changé.")
    if not ancien:
        with tempfile.TemporaryDirectory(dir=projet.dossier) as tmp:
            data = corpus_verifie(archive,sha,Path(tmp))
            if any(x.is_file() and x not in (data/"train.txt",data/"validation.txt") for x in Path(tmp).rglob("*")):
                raise ErreurCollab("Garde uniquement train.txt et validation.txt dans l’archive.")
    if empreinte_base(base) != cle:
        raise ErreurCollab("La base a changé.")
    opts = {k: options[k] for k in ("machines","pas","global","batch")}
    opts["archive"] = str(archive)
    r = dict(p, options=opts, base=str(base), empreinte_base=cle, sha=sha,
             octets_archive=archive.stat().st_size, debut=_temps())
    with projet._conn() as db:
        db.execute("BEGIN IMMEDIATE")
        if lire(db)!=ancien or (not ancien and db.execute("SELECT 1 FROM taches").fetchone()):
            raise ErreurCollab("Utilise un projet vide ou actualise le tour.")
        if ancien:
            ancien["lots_termines"] = [projet._ligne(db,row[0]) for row in db.execute("SELECT id FROM taches")]
            db.execute("INSERT INTO meta VALUES (?,?)",(f"tour_{tour-1}",json.dumps(ancien)))
            db.execute("DELETE FROM taches")
        for i,nom in enumerate(p["affectations"]):
            tid = f"t{(tour-1)*p['lots']+i+1:03d}"
            params = dict(etage=i,pas=p["pas"],batch=p["batch"],seed=p["seed"],
                          corpus_sha256=sha,corpus_archive=str(archive),machine=nom,tour=tour)
            db.execute("INSERT INTO taches(id,type,statut,params,maj) VALUES (?,'etage_int4','disponible',?,?)",
                       (tid,json.dumps(params),_temps()))
        enregistrer(db,r)
    return p


def remplacer(projet, tour, tid, nom):
    """Réaffecter un lot libre sans invalider une réservation active."""
    if not isinstance(nom,str) or not 1<=len(nom.strip())<=40:
        raise ErreurCollab("Pseudo invalide.")
    with projet._conn() as db:
        db.execute("BEGIN IMMEDIATE")
        projet._liberer_expires(db)
        r = lire(db)
        t = projet._ligne(db,tid)
        if not r or tour!=r["tour"] or t["statut"]!="disponible":
            raise ErreurCollab("Le lot doit être libre.")
        params=t["params"]
        params["machine"]=nom.strip()
        r["affectations"][params["etage"]]=nom.strip()
        projet.chemin_kit(tid).unlink(missing_ok=True)
        db.execute("UPDATE taches SET params=? WHERE id=?",(json.dumps(params),tid))
        enregistrer(db,r)
    return {"ok":True}


def consolider(projet, tour, device, job, env, catalogue=None):
    with closing(sqlite3.connect(projet.dossier/"integration.sqlite",timeout=0)) as verrou:
        verrou.execute("BEGIN IMMEDIATE")
        with projet._conn() as db:
            r = lire(db)
        if not r or r["tour"]!=tour or r.get("sortie") or r["base"]!=projet.manifeste["base"]:
            raise ErreurCollab("Tour indisponible.")
        lots = projet.taches()
        if len(lots)!=r["lots"] or any(t["statut"] not in ("terminee","integree") for t in lots):
            raise ErreurCollab("Attends le retour de tous les étages.")
        if empreinte_base(r["base"])!=r["empreinte_base"]:
            raise ErreurCollab("Base modifiée.")
        if not r.get("fusion"):
            job["progression"]="Fusion"
            # Une interruption entre fusion et sauvegarde peut laisser des lots intégrés.
            with projet._conn() as db:
                db.execute("UPDATE taches SET statut='terminee' WHERE statut='integree'")
            fusion = projet._integrer(False)["fusion"]
            r.update(fusion=fusion, signature_fusion=empreinte_base(fusion))
            with projet._conn() as db:
                enregistrer(db,r)
        if empreinte_base(r["fusion"])!=r["signature_fusion"]:
            raise ErreurCollab("Fusion modifiée.")
        dossier = projet.dossier/"fusion"/f"relay-{tour}-{secrets.token_hex(4)}"
        dossier.mkdir()
        sortie = dossier/"modele"
        with tempfile.TemporaryDirectory(dir=dossier) as tmp:
            data = corpus_verifie(r["options"]["archive"],r["sha"],Path(tmp))
            cmd = [sys.executable,str(HERE/"app.py"),"entrainer","--base-construction",r["fusion"],
                   "--couture-int4","--stockage","ram","--placement-global","pagine",
                   "--precision-experts",r["precision"],"--steps",str(r["consolidation"]),
                   "--batch-size",str(r["batch"]),"--device",device,"--data",str(data),"--out",str(sortie)]
            _processus(cmd,dossier,env,job)
        m = manifeste(sortie)
        if (not m.get("couture_int4") or m["step"]!=r["base_pas"]+r["consolidation"]
                or m["architecture"].get("precision_experts","int4")!=r["precision"]):
            raise ErreurCollab("Consolidation incomplète.")
        signature = empreinte_base(sortie)
        if catalogue:
            cible = catalogue/f"Relay-{projet.manifeste['projet_id']}-T{tour}-{secrets.token_hex(3)}"
            sortie.rename(cible)
            sortie = cible
        r.update(sortie=str(sortie), signature=signature, fin=_temps(), mesures=job.get("mesures",{}))
        with projet._conn() as db:
            enregistrer(db,r)
        return dict(sortie=str(sortie),pas=m["step"])
