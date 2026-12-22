"""Synchro Relay · rotations synchronisées sur une base paginée commune."""
from contextlib import closing
import json
from concurrent.futures import ThreadPoolExecutor
import shutil
import hashlib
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


def appareils(options, n):
    mode = options.get("mode","distribue")
    tours = options.get("tours",1)
    if mode not in ("solo","multi","distribue") or type(tours) is not int or not 1<=tours<=100:
        raise ErreurCollab("Choisis un mode Relay et entre 1 et 100 tours.")
    device = options.get("device","cpu")
    cartes = options.get("cartes",[]) if mode=="multi" else [device]
    if not isinstance(cartes,list) or not cartes or not all(isinstance(x,str) for x in cartes):
        raise ErreurCollab("Appareils invalides.")
    if mode=="multi" and (not 2<=len(cartes)<=n or len(set(cartes))!=len(cartes) or "cpu" in cartes or device not in cartes):
        raise ErreurCollab("Choisis au moins deux GPU distincts et inclus celui de la consolidation.")
    if cartes!=["cpu"]:
        import torch
        if not set(cartes)<=set(f"cuda:{i}" for i in range(torch.cuda.device_count())):
            raise ErreurCollab("Une carte sélectionnée est absente.")
    return mode,tours,cartes


def empreinte_locale(d):
    h = hashlib.sha256()
    for nom in ("train.txt","validation.txt"):
        f = d/nom
        if f.is_symlink() or not f.is_file() or not f.stat().st_size:
            raise ErreurCollab(f"Fichier absent ou vide · {nom}")
        h.update(empreinte_fichier(f).encode())
    return h.hexdigest()


def plan(base, options, tour=1):
    m = manifeste(Path(base))
    a = m["architecture"]
    n = a["etages"]
    if n < 2 or m.get("branche") or m.get("fusion") or m.get("sft_masque"):
        raise ErreurCollab("Choisis une base paginée alignée avec au moins deux étages.")
    noms = [s.strip() for s in str(options.get("machines","")).split(",")]
    mode,tours,cartes = appareils(options,n)
    if mode!="distribue":
        noms = cartes
    elif not all(0 < len(s) <= 40 for s in noms) or len(set(noms)) != len(noms) or not 2 <= len(noms) <= n:
        raise ErreurCollab(f"Indique de 2 à {n} pseudos distincts, séparés par des virgules.")
    pas, batch, global_ = (options.get(k) for k in ("pas","batch","global"))
    if not all(type(v) is int and v > 0 for v in (pas,batch,global_)):
        raise ErreurCollab("Pas locaux, batch et pas globaux doivent être positifs.")
    from config import repartition_etages, dimensions_experts, champs_repartition, champs_largeurs
    from hierarchie import estimer_etages
    l,e,k = repartition_etages(a["layers"],n,a["experts"],a["top_k"],**champs_repartition(a))
    h,q = dimensions_experts(a["width"],n,**champs_largeurs(a))
    if min(e)<1:
        raise ErreurCollab("Chaque étage doit comporter des experts.")
    tokens = batch*a["contexte"]
    _,pics,economies = estimer_etages(dict(a,tranche=a.get("tranche",4),checkpointing=False),
        zip(l,e,h,q,k,strict=True),a.get("precision_experts","int4"),tokens)
    cache = 256*2**20
    gel = max(p-v for p,v in zip(pics,economies))
    locaux = [max(p,gel)+cache for p in pics]
    global_gpu = max(pics)+cache+24*tokens*a["width"]
    taille = sum(page(Path(base),m,i).stat().st_size for i in ["token",*range(n)])
    positions=(pas*n+global_)*batch*a["contexte"]
    return dict(pics_locaux=locaux,pic_global=global_gpu,
                mode=mode,tours=tours,device=options.get("device","cpu"),auto=bool(options.get("auto")) or mode!="distribue",
                ordre=[(i+tour-1)%n for i in range(n)], positions_total=positions*tours,
                octets_reseau=taille*n*tours if mode=="distribue" else 0,
                vagues=(n+len(noms)-1)//len(noms),tour=tour, precision=a.get("precision_experts","int4"), base_pas=m["step"],
                affectations=[noms[(i+1-tour)%len(noms)] for i in range(n)],
                suivant=[noms[(i-tour)%len(noms)] for i in range(n)],
                lots=n, pas=pas, batch=batch, consolidation=global_, octets_base=taille,
                positions=positions, seed=a.get("seed",19))


def ouvrir(projet, options, *, automate=False):
    with projet._conn() as db:
        ancien = lire(db)
    if ancien:
        if not ancien.get("sortie") or options.get("tour") != ancien["tour"]:
            raise ErreurCollab("Tour déjà ouvert ou incomplet.")
        if ancien.get("auto") and (not automate or ancien["tour"]>=ancien["tours"]):
            raise ErreurCollab("Ce tour est géré par le programme automatique.")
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
    local = p["mode"]!="distribue" and archive.is_dir() and bool(options.get("archive"))
    if not local and not ancien and archive.is_dir() and options.get("archive"):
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
    if not local and (not archive.is_file() or not archive.name.endswith(".tar.gz")):
        raise ErreurCollab("Choisis une archive .tar.gz avec train.txt et validation.txt.")
    sha = empreinte_locale(archive) if local else empreinte_fichier(archive)
    if ancien and sha != ancien["sha"]:
        raise ErreurCollab("Le corpus a changé.")
    if not ancien and not local:
        with tempfile.TemporaryDirectory(dir=projet.dossier) as tmp:
            data = corpus_verifie(archive,sha,Path(tmp))
            if any(x.is_file() and x not in (data/"train.txt",data/"validation.txt") for x in Path(tmp).rglob("*")):
                raise ErreurCollab("Garde uniquement train.txt et validation.txt dans l’archive.")
    if empreinte_base(base) != cle:
        raise ErreurCollab("La base a changé.")
    opts = {k: options[k] for k in ("machines","pas","global","batch","tours","mode","cartes","device","auto") if k in options}
    opts["archive"] = str(archive)
    r = dict(p, options=opts, base=str(base), empreinte_base=cle, sha=sha,
             octets_archive=0 if local else archive.stat().st_size, debut=_temps())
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
        if not r or r.get("mode","distribue")!="distribue" or tour!=r["tour"] or t["statut"]!="disponible":
            raise ErreurCollab("Le lot doit être libre.")
        params=t["params"]
        params["machine"]=nom.strip()
        r["affectations"][params["etage"]]=nom.strip()
        projet.chemin_kit(tid).unlink(missing_ok=True)
        db.execute("UPDATE taches SET params=? WHERE id=?",(json.dumps(params),tid))
        enregistrer(db,r)
    return {"ok":True}


def consolider(projet, tour, device, job, env, catalogue=None, *, automate=False):
    with closing(sqlite3.connect(projet.dossier/"integration.sqlite",timeout=0)) as verrou:
        verrou.execute("BEGIN IMMEDIATE")
        with projet._conn() as db:
            r = lire(db)
        if not r or r["tour"]!=tour or r.get("sortie") or r["base"]!=projet.manifeste["base"]:
            raise ErreurCollab("Tour indisponible.")
        if r.get("auto") and not automate:
            raise ErreurCollab("Utilise la reprise automatique.")
        local = r.get("mode","distribue")!="distribue"
        lots = projet.taches()
        if len(lots)!=r["lots"] or any(t["statut"] not in ("terminee","integree") for t in lots):
            raise ErreurCollab("Attends le retour de tous les étages.")
        if empreinte_base(r["base"])!=r["empreinte_base"]:
            raise ErreurCollab("Base modifiée.")
        if not r.get("fusion"):
            job["progression"]="Fusion"
            if local:
                from fusion_int4 import fusionner
                fusion = str(projet.dossier/"fusion"/f"local-{tour}-{secrets.token_hex(4)}")
                fusionner(r["base"],[projet.dossier/"local"/t["id"]/"resultat" for t in lots],fusion)
            else:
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
            data = corpus_tour(r,Path(tmp))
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
        if local:
            for t in lots:
                shutil.rmtree(projet.dossier/"local"/t["id"]/"resultat",ignore_errors=True)
            shutil.rmtree(r["fusion"],ignore_errors=True)
        return dict(sortie=str(sortie),pas=m["step"])


def corpus_tour(r,tmp):
    source = Path(r["options"]["archive"])
    if source.is_dir():
        if empreinte_locale(source)!=r["sha"]:
            raise ErreurCollab("Le corpus local a changé.")
        return source
    return corpus_verifie(source,r["sha"],tmp)


def entrainer_locaux(projet,r,job,env,stop):
    """Une file séquentielle par appareil, avec une base commune en lecture seule."""
    lots = {t["params"]["etage"]:t for t in projet.taches()}
    if empreinte_base(r["base"])!=r["empreinte_base"]:
        raise ErreurCollab("Base modifiée.")
    with tempfile.TemporaryDirectory(dir=projet.dossier) as tmp:
        data = corpus_tour(r,Path(tmp))
        def file(device):
            for i in r["ordre"]:
                t = lots[i]
                if r["affectations"][i]!=device or t["statut"]=="terminee" or stop.is_set():
                    continue
                dossier = projet.dossier/"local"/t["id"]
                dossier.mkdir(parents=True,exist_ok=True)
                dest = dossier/"resultat"
                courant = {}
                job["calculs"][device] = courant
                courant["etage"] = i
                projet.marquer(t["id"],"reservee",device)
                try:
                    with tempfile.TemporaryDirectory(dir=dossier) as essai:
                        sortie = Path(essai)/"branche"
                        cmd = [sys.executable,str(HERE/"app.py"),"entrainer","--base-construction",r["base"],
                               "--branche-int4",str(i),"--stockage","ram","--device",device,
                               "--steps",str(r["pas"]),"--batch-size",str(r["batch"]),"--data",str(data),
                               "--precision-experts",r["precision"],"--out",str(sortie)]
                        _processus(cmd,dossier,env,courant)
                        m = manifeste(sortie)
                        if m["step"]!=r["base_pas"]+r["pas"] or m.get("branche",{}).get("etage")!=i:
                            raise ErreurCollab("Entraînement local incomplet.")
                        if dest.exists():
                            shutil.rmtree(dest)
                        sortie.rename(dest)
                    projet.marquer(t["id"],"terminee",device)
                    courant["fini"] = True
                except Exception:
                    projet.marquer(t["id"],"disponible")
                    stop.set()
                    raise
        devices = set(r["affectations"])
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            list(pool.map(file,devices))


def piloter(projet,job,env,catalogue,stop):
    """Un pilote par projet, même avec deux Studios ouverts."""
    from collaboratif import ProjetCollab
    with closing(sqlite3.connect(projet.dossier/"pilote.sqlite",timeout=0)) as verrou:
        verrou.execute("BEGIN IMMEDIATE")
        while not stop.is_set():
            projet = ProjetCollab(projet.dossier)
            with projet._conn() as db:
                r = lire(db)
            if not r or not r.get("auto"):
                raise ErreurCollab("Aucun programme automatique.")
            job.update(tour=r["tour"],tours=r["tours"],calculs={})
            if r.get("sortie"):
                if r["tour"]>=r["tours"]:
                    job["phase"]="fin"
                    return r["sortie"]
                job.update(phase="rotation",mesures={})
                ouvrir(projet,{"tour":r["tour"]},automate=True)
                continue
            if r["mode"]=="distribue":
                job["phase"]="attente"
                while any(t["statut"] not in ("terminee","integree") for t in projet.taches()):
                    if stop.wait(3):
                        break
            else:
                job["phase"]="local"
                entrainer_locaux(projet,r,job,env,stop)
            if not stop.is_set():
                job["phase"]="global"
                consolider(projet,r["tour"],r["device"],job,env,catalogue,automate=True)
        job["phase"]="pause"
