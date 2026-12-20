"""Bibliothèque locale, audit indicatif et diffusion volontaire d’exports de la Fabrique."""
from collections import Counter
from contextlib import ExitStack, closing
import sqlite3
from typing import Literal
import hashlib
import json
from pathlib import Path
import re
import tempfile
import threading
from uuid import uuid4

from pydantic import BaseModel, Field

FICHIERS = ("train.txt", "validation.txt", "annotations.jsonl", "bilan.json")
PARTITIONS = ("train", "validation")
LICENCES = {"cc0-1.0", "cc-by-4.0", "apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause"}
NOM = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}"
SECRET = re.compile(r"(?i)(?:hf_[A-Za-z0-9]{20,}|sk-[\w-]{20,}|github_pat_|-----BEGIN (?:\w+ )?PRIVATE KEY-----|[\w.+-]{1,64}@[\w.-]{1,253}\.[a-z]{2,})")


class Selection(BaseModel):
    export: str = Field(max_length=210)


class Preparation(Selection):
    mode: Literal["physical","recipe"] = "physical"
    audit: str = Field(pattern=r"^[a-f0-9]{64}$")
    sources: dict[str, str] = Field(min_length=1, max_length=100)
    taille: int = Field(default=128, ge=16, le=512)
    seuil: int = Field(default=0, ge=0, le=100)


class Depot(BaseModel):
    depot: str = Field(pattern=rf"^{NOM}/{NOM}$")


class Importation(Depot):
    reconstruire: bool = False
    limite: int = Field(default=250000, ge=1, le=1000000)


class Envoi(Depot):
    paquet: str = Field(pattern=r"^[0-9a-f]{32}$")
    public: bool = False
    confirmation: str = Field(max_length=200)
    droits: bool = False


def identifiant(nom):
    if not re.fullmatch(NOM, nom) or ".." in nom or "--" in nom or nom.endswith((".", ".git")):
        raise ValueError("Nom invalide.")
    return nom


def dossier_export(base, cle):
    projet, version = cle.split("/")
    dossier = base / "pret" / identifiant(projet) / identifiant(version)
    if dossier.resolve() != dossier.absolute() or not all(
        (dossier / f).is_file() and not (dossier / f).is_symlink() for f in FICHIERS):
        raise ValueError("Export introuvable ou incomplet.")
    return dossier


def lire_json(fichier):
    if fichier.stat().st_size > 4_000_000:
        raise ValueError("Manifeste trop volumineux.")
    return json.loads(fichier.read_text(encoding="utf-8"))


def catalogue(base):
    sorties = []
    for f in (base / "pret").glob("*/*/bilan.json"):
        try:
            cle = f.parent.relative_to(base / "pret").as_posix()
            dossier = dossier_export(base, cle)
            bilan = lire_json(f)
            reglages = {k:v for k,v in (bilan.get("parametres") or {}).items() if k in ("nombre","seuil") and type(v) is int}
            sorties.append(dict(export=cle, reglages=reglages, chemin=str(dossier), date=f.stat().st_mtime,
                                depot=bilan.get("depot",""), documents={k:int(bilan["documents"][k]) for k in PARTITIONS},
                                octets=sum((dossier / (k+".txt")).stat().st_size for k in PARTITIONS)))
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return sorted(sorties, key=lambda x:x["date"], reverse=True)


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def etat(dossier):
    return [(st.st_size, st.st_mtime_ns) for st in ((dossier/f).stat() for f in FICHIERS)]


def licence(api, nom):
    from huggingface_hub.utils import validate_repo_id
    try:
        validate_repo_id(nom)
        info = api.dataset_info(nom, timeout=12, token=False)
        licences = (info.card_data or {}).get("license", [])
        if isinstance(licences, str):
            licences = [licences]
        codes = sorted(set(str(x).strip().lower() for x in licences))
        etiquette = ", ".join(codes) or "?"
        if not re.fullmatch(r"[a-z0-9.?_ +,-]{1,250}", etiquette):
            etiquette = "?"
        statut, motif = "uncertain", "unknown"
        if len(codes)==1 and codes[0] in {"no-redistribution","no-redistribute","redistribution-prohibited"}:
            statut, motif = "incompatible", "forbidden"
        elif info.gated or info.private:
            motif = "restricted"
        elif len(codes)>1:
            motif = "multiple"
        elif codes == ["cc0-1.0"]:
            statut, motif = "compatible", "cc0"
        elif len(codes)==1 and codes[0] in LICENCES | {
                "cc-by-3.0","cc-by-sa-3.0","cc-by-sa-4.0","cc-by-nc-4.0","cc-by-nc-sa-4.0",
                "cc-by-nc-3.0","cc-by-nc-sa-3.0","odc-by","odbl-1.0"}:
            statut, motif = "conditional", "terms"
        if not info.sha:
            statut, motif = "uncertain", "offline"
        return dict(licence=etiquette, revision=info.sha, statut=statut, motif=motif)
    except Exception:
        return dict(licence="?", revision=None, statut="uncertain", motif="offline")


def annotations(dossier, suivi):
    with (dossier/"annotations.jsonl").open(encoding="utf-8") as flux:
        for i, ligne in enumerate(flux):
            if i % 2000 == 0:
                suivi("scan", i)
            a = json.loads(ligne)
            if a["retenu"]:
                yield a


def auditer(dossier, api, suivi):
    if lire_json(dossier/"bilan.json").get("depot"):
        raise ValueError("Utilise le dépôt d’origine pour partager cet import.")
    avant = etat(dossier)
    compte = Counter(a["source"][0] for a in annotations(dossier, suivi))
    if not 0 < len(compte) <= 100:
        raise ValueError("Nombre de sources invalide.")
    lignes = {}
    for nom, nb in compte.most_common():
        suivi("licenses", len(lignes), len(compte))
        lignes[nom] = dict(nombre=nb, **licence(api, nom))
    if avant != etat(dossier):
        raise ValueError("Export modifié. Relance l’audit.")
    return dict(audit=signature([avant, lignes]), sources=lignes)


def lire_texte(flux, a):
    from atelier_corpus import empreinte
    if "octets" in a:
        n = int(a["octets"])
        if not 0 < n <= 8_388_608:
            raise ValueError("Taille de document invalide.")
        texte = flux.read(n).decode()
        if flux.read(2) == b"\n\n" and empreinte(texte) == a["id"]:
            return texte
    else:
        # Les anciens exports autorisent des lignes vides à l’intérieur du texte.
        bloc = bytearray()
        for _ in range(8192):
            ligne = flux.readline(8_388_608)
            if not ligne or len(bloc)+len(ligne)>8_388_608:
                break
            bloc.extend(ligne)
            if ligne == b"\n":
                texte = bloc[:-2].decode()
                if empreinte(texte) == a["id"]:
                    return texte
    raise ValueError("Le texte ne correspond pas à ses annotations.")


def empreinte_fichier(fichier):
    with fichier.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fiche(meta):
    stats = meta["stats"]
    lignes = ["---", "license: other", "license_name: mixed-source-terms",
              "license_link: README.md#sources", "configs:", "- config_name: default", "  data_files:"]
    for part in PARTITIONS:
        lignes.extend([f"  - split: {part}", f'    path: "data/{part}-*.parquet"'])
    lignes.extend(["---", "# Synchro corpus", "", "Multisource text for experimental language modelling.",
                   "The train and validation splits are preserved from the local export.",
                   "Language labels are estimates. Scores reflect filtering heuristics, not factual accuracy.",
                   "Pattern checks for sensitive content are incomplete. Review examples before use.",
                   "", "## Statistics", "", "~~~json", json.dumps(stats, indent=2, ensure_ascii=False), "~~~",
                   "", "## Sources", "", "Each source retains its own terms. Links identify the cards consulted during review, not necessarily the revision collected."])
    if meta.get("mode")=="recipe":
        lignes[lignes.index("# Synchro corpus")] = "# Synchro reconstruction recipe (no document text)"
        lignes.insert(lignes.index("## Statistics"), "In Synchro Corpus Builder, import this repository and enable reconstruction. Review upstream terms and obtain access first. Read the upstream train split using source, subset and field via donnees.flux_huggingface. Match sha256 of UTF-8 bytes and keep the original Parquet order within each split. The selected fingerprints encode the filtering result. Current upstream streams may differ from collection. Missing exact matches stop the import. Fingerprints can reveal document membership.\n")
    for nom, src in meta["sources"].items():
        url = f"https://huggingface.co/datasets/{nom}"
        if src["revision"]:
            url += "/tree/"+src["revision"]
        lignes.extend(["", f"- [{nom}]({url}) · {src['licence']} · {src['statut']}",
                       "", "      " + src["notice"].replace("\n","\n      ")])
    return "\n".join(lignes)+"\n"


def preparer(base, c, audit, suivi):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from atelier_corpus import diagnostic, type_source
    dossier = dossier_export(base, c.export)
    avant = etat(dossier)
    if c.audit != signature([avant, audit["sources"]]):
        raise ValueError("Export modifié. Relance l’audit.")
    retenues = {}
    for nom, notice in c.sources.items():
        src = audit["sources"].get(nom)
        verifier_depot(nom)
        if not src or (c.mode=="physical" and (src["statut"] not in {"compatible","conditional"} or not src["revision"])):
            raise ValueError("Source exclue par l’audit.")
        if c.mode=="recipe" and not notice.strip():
            notice = "References only. Check upstream access and terms."
        if not 8 <= len(notice.strip()) <= 5000 or SECRET.search(notice) or re.search(r"/home/|/run/media/|[<>]",notice):
            raise ValueError("Vérifie les mentions publiques de chaque source.")
        retenues[nom] = dict(**src, notice=notice.strip())
    parent = base / "publications"
    parent.mkdir(exist_ok=True)
    stats = dict(documents=Counter(), languages=Counter(), domains=Counter(), repositories=Counter(),
                 excluded=Counter(), minimum_score=c.seuil)
    total = sum(v["nombre"] for v in audit["sources"].values())
    somme = 0
    with tempfile.TemporaryDirectory(dir=parent) as tmp, ExitStack() as stack:
        sortie = Path(tmp)/"dataset"
        (sortie/"data").mkdir(parents=True)
        flux = {k:stack.enter_context((dossier/(k+".txt")).open("rb")) for k in PARTITIONS}
        compte = Counter()
        taille = tampon = 0
        lot = []
        writer = None
        def vider():
            nonlocal writer, lot, tampon
            if not lot:
                return
            table = pa.Table.from_pylist(lot)
            if writer is None:
                fichier = sortie / "data" / f"{part}-{compte[part]:05d}.parquet"
                compte[part] += 1
                writer = stack.enter_context(pq.ParquetWriter(fichier, table.schema, compression="zstd"))
            writer.write_table(table)
            tampon = 0
            lot = []
        part = None
        for i, a in enumerate(annotations(dossier, lambda _,n:suivi("read",sum(stats["documents"].values())))):
            if i % 1000 == 0:
                suivi("parquet",i,total)
            if part != a["partition"] or taille >= c.taille * 1024**2:
                vider()
                if writer:
                    writer.close()
                writer, taille, part = None, 0, a["partition"]
            texte = lire_texte(flux[part], a)
            src = a["source"]
            if src[0] not in retenues:
                stats["excluded"]["source"] += 1
                continue
            if a["decision"]!="ACCEPTER" or a["score"] < c.seuil or any(
                    x.get("sensible") or x.get("invalide") for x in a["segments"]) or SECRET.search(texte):
                stats["excluded"]["quality_or_privacy"] += 1
                continue
            langue = diagnostic(texte[:1200])[0]
            genre = {"texte":"text","maths":"math","sciences":"science"}.get(type_source(src),type_source(src))
            ligne = dict(source=src[0], subset=src[1] or "", id=a["id"],
                            language=langue, domain=genre, score=int(a["score"]), license=retenues[src[0]]["licence"])
            if c.mode=="recipe":
                ligne.update(field=src[2], split="train", sha256=hashlib.sha256(texte.encode()).hexdigest(),
                             rank=int(a.get("rang",0)), audit_revision=retenues[src[0]]["revision"] or "")
            else:
                ligne["text"]=texte
            lot.append(ligne)
            for cle, val in (("documents",part),("languages",langue),("domains",genre),("repositories",src[0])):
                stats[cle][val] += 1
            somme += int(a["score"])
            poids = len(texte.encode()) if c.mode=="physical" else len(json.dumps(ligne))
            taille += poids
            tampon += poids
            if tampon >= 4*1024**2 or len(lot)>=256 or taille>=c.taille*1024**2:
                vider()
        vider()
        if writer:
            writer.close()
        if any(f.read(1) for f in flux.values()) or avant!=etat(dossier):
            raise ValueError("Le texte ne correspond pas à ses annotations.")
        if not all(stats["documents"][k] for k in PARTITIONS):
            raise ValueError("Sélection vide pour l’entraînement ou la validation.")
        stats["mean_score"]=round(somme/sum(stats["documents"].values()),2)
        meta = dict(mode=c.mode, stats=stats, sources={k:v for k,v in retenues.items() if stats["repositories"][k]})
        (sortie/"README.md").write_text(fiche(meta),encoding="utf-8")
        fichiers = {f.relative_to(sortie).as_posix():dict(sha256=empreinte_fichier(f),size=f.stat().st_size)
                    for f in sorted(sortie.rglob("*")) if f.is_file()}
        paquet = uuid4().hex
        meta.update(fichiers=fichiers, paquet=paquet, export=c.export)
        (sortie/"local.json").write_text(json.dumps(meta))
        sortie.rename(parent/paquet)
        return resume(meta)


def resume(meta):
    return {k:meta[k] for k in ("paquet","export","stats")} | dict(
        mode=meta.get("mode","physical"), octets=sum(f["size"] for f in meta["fichiers"].values()), fichiers=len(meta["fichiers"]))


def verifier_depot(depot):
    from huggingface_hub.utils import validate_repo_id
    validate_repo_id(depot)
    for partie in depot.split("/"):
        identifiant(partie)


def paquet_local(base, numero):
    if not re.fullmatch("[0-9a-f]{32}", numero):
        raise ValueError("Version invalide.")
    dossier = base / "publications" / numero
    if dossier.resolve()!=dossier.absolute() or (dossier/"local.json").is_symlink():
        raise ValueError("Version invalide.")
    meta = lire_json(dossier/"local.json")
    for nom in meta["fichiers"]:
        if nom!="README.md" and not re.fullmatch(r"data/(train|validation)-[0-9]{5}\.parquet",nom):
            raise ValueError("Version invalide.")
        if (dossier/nom).resolve()!=dossier/nom:
            raise ValueError("Version invalide.")
    return dossier,meta


def correspond(f, chemin, attendu):
    if f.size != attendu["size"]:
        return False
    if f.lfs:
        return f.lfs.sha256 == attendu["sha256"]
    h = hashlib.sha1(f"blob {f.size}\0".encode(), usedforsecurity=False)
    with chemin.open("rb") as flux:
        for bloc in iter(lambda:flux.read(1024**2), b""):
            h.update(bloc)
    return h.hexdigest() == f.blob_id


def envoyer(base, c, api, suivi):
    verifier_depot(c.depot)
    if not c.droits or c.confirmation != c.depot:
        raise ValueError("Confirme les droits et le dépôt.")
    dossier, meta = paquet_local(base,c.paquet)
    fichiers = meta["fichiers"]
    for nom, info in fichiers.items():
        if empreinte_fichier(dossier/nom)!=info["sha256"]:
            raise ValueError("Fichier local modifié. Recrée la version.")
    # Un dépôt neuf par version. Ne jamais rendre public un dépôt préexistant.
    recu = dossier / ("envoi-"+signature(c.depot)+".json")
    if not recu.exists():
        api.create_repo(c.depot, repo_type="dataset", private=True, exist_ok=False)
        recu.write_text(json.dumps(dict(depot=c.depot,version=signature(fichiers))))
    if lire_json(recu)!=dict(depot=c.depot,version=signature(fichiers)):
        raise ValueError("Dépôt différent de la version préparée.")

    def verifier():
        info = api.dataset_info(c.depot, files_metadata=True)
        if not info.private or info.id.lower()!=c.depot.lower():
            raise ValueError("Le dépôt doit rester privé pendant le transfert.")
        presents = set()
        for f in info.siblings:
            nom = f.rfilename
            if nom==".gitattributes":
                continue
            if nom not in fichiers or not correspond(f,dossier/nom,fichiers[nom]):
                raise ValueError("Contenu distant inattendu. Utilise un nouveau dépôt.")
            presents.add(nom)
        return info.sha, presents

    sha, presents = verifier()
    for nom in sorted(fichiers,key=lambda x:x=="README.md"):
        if nom in presents:
            continue
        suivi("upload",len(presents),len(fichiers))
        commit = api.upload_file(path_or_fileobj=str(dossier/nom),path_in_repo=nom,
                                 repo_id=c.depot,repo_type="dataset",parent_commit=sha,
                                 commit_message="Synchro dataset · "+nom)
        sha = commit.oid
        presents.add(nom)
    sha, presents = verifier()
    if presents!=set(fichiers):
        raise ValueError("Transfert incomplet. Relance l’envoi.")
    suivi("verify",len(presents),len(fichiers))
    api.create_tag(c.depot,repo_type="dataset",tag="synchro-"+c.paquet,revision=sha,exist_ok=True)
    if c.public:
        api.update_repo_settings(c.depot,repo_type="dataset",private=False)
    final = api.dataset_info(c.depot, files_metadata=True)
    if final.sha != sha or final.private != (not c.public):
        raise ValueError("Vérifie la révision et la visibilité sur Hugging Face.")
    return dict(depot=c.depot,revision=sha,public=c.public)


def reconstituer(db, limite, suivi):
    from donnees import flux_huggingface
    db.execute("CREATE INDEX group_refs ON refs(repo,config,champ)")
    for repo, config, champ, restant in db.execute("SELECT repo,config,champ,count(*) FROM refs GROUP BY repo,config,champ").fetchall():
        verifier_depot(repo)
        if Path(repo).exists():
            raise ValueError("Version invalide.")
        if not all(re.fullmatch(r"[a-zA-Z0-9_+./ -]{0,150}",x) and ".." not in x for x in (config,champ)):
            raise ValueError("Version invalide.")
        from itertools import islice
        flux = flux_huggingface(repo,config or None,"train",champ)
        for i, row in enumerate(islice(flux,limite)):
            if i%100==0:
                suivi("rebuild",i,limite)
            t=row["texte"]
            if not t:
                continue
            h=hashlib.sha256(t.encode()).hexdigest()
            restant-=db.execute("UPDATE refs SET texte=? WHERE hash=? AND repo=? AND config=? AND champ=? AND texte IS NULL",
                                (t,h,repo,config,champ)).rowcount
            if not restant:
                break
        if restant:
            raise ValueError(f"{repo} · {config} · {restant} · " + "Empreintes introuvables. Vérifie la source et la limite de lecture.")
        db.commit()


def recuperer(base, depot, api, suivi, reconstruire=False, limite=250000):
    """Lit uniquement les fragments Synchro d’une révision figée, sans script distant."""
    import pyarrow.parquet as pq
    from atelier_corpus import empreinte
    verifier_depot(depot)
    info = api.dataset_info(depot,files_metadata=True)
    if not re.fullmatch("[0-9a-f]{40,64}",info.sha):
        raise ValueError("Révision invalide.")
    noms = sorted(f.rfilename for f in info.siblings if re.fullmatch(
        r"data/(?:train|validation)-[0-9]{5}\.parquet",f.rfilename))
    if not all(any(n.startswith("data/"+k+"-") for n in noms) for k in PARTITIONS):
        raise ValueError("Ce dépôt ne contient pas les deux partitions Synchro.")
    cle = "HF-"+signature([depot,info.sha])[:12]
    parent = base/"pret"/cle
    parent.mkdir(parents=True,exist_ok=True)
    cible = parent/info.sha
    if cible.exists():
        return dict(export=cle+"/"+info.sha)
    with tempfile.TemporaryDirectory(dir=parent) as tmp, ExitStack() as stack:
        dossier = Path(tmp)/"dataset"
        dossier.mkdir()
        comptes=Counter()
        flux={k:stack.enter_context((dossier/(k+".txt")).open("wb")) for k in PARTITIONS}
        notes=stack.enter_context((dossier/"annotations.jsonl").open("w",encoding="utf-8"))
        chemins=[]
        db=stack.enter_context(closing(sqlite3.connect(str(Path(tmp)/"index.db"))))
        db.execute("CREATE TABLE refs(hash TEXT PRIMARY KEY,repo TEXT,config TEXT,champ TEXT,texte TEXT)")
        for i,nom in enumerate(noms):
            suivi("download",i,len(noms))
            fichier=api.hf_hub_download(repo_id=depot,filename=nom,repo_type="dataset",revision=info.sha)
            chemins.append((nom,fichier))
            pf=pq.ParquetFile(fichier)
            if ("text" not in pf.schema_arrow.names) != reconstruire:
                raise ValueError("Vérifie le mode d’import. Une recette nécessite la reconstruction.")
            if reconstruire:
                for batch in pf.iter_batches(batch_size=512,columns=["source","subset","field","sha256","split"]):
                    suivi("download",i,len(noms))
                    for r in batch.to_pylist():
                        if r["split"]!="train" or not re.fullmatch("[a-f0-9]{64}",r["sha256"]):
                            raise ValueError("Version invalide.")
                        db.execute("INSERT INTO refs VALUES(?,?,?,?,NULL)",(r["sha256"],r["source"],r["subset"],r["field"]))
        if reconstruire:
            reconstituer(db,limite,suivi)
        for i,(nom,fichier) in enumerate(chemins):
            part=nom.split("/")[1].split("-")[0]
            for batch in pq.ParquetFile(fichier).iter_batches(batch_size=128,columns=["sha256" if reconstruire else "text","id","score"]):
                suivi("download",i,len(noms))
                for ligne in batch.to_pylist():
                    texte=db.execute("SELECT texte FROM refs WHERE hash=?",(ligne["sha256"],)).fetchone()[0] if reconstruire else ligne["text"]
                    if not isinstance(texte,str) or empreinte(texte)!=ligne["id"]:
                        raise ValueError("Empreinte de document invalide.")
                    contenu=texte.encode()
                    flux[part].write(contenu+b"\n\n")
                    comptes[part]+=1
                    print(json.dumps(dict(id=ligne["id"],source=[depot,"default","text",1],
                        partition=part,retenu=True,octets=len(contenu),score=int(ligne["score"]),
                        decision="ACCEPTER",segments=[])),file=notes)
        if not all(comptes[k] for k in PARTITIONS):
            raise ValueError("Partition vide.")
        stack.close()
        (dossier/"bilan.json").write_text(json.dumps(dict(documents=comptes,depot=depot,revision=info.sha)))
        dossier.rename(cible)
    return dict(export=cle+"/"+info.sha)


def installer(app, racine, soumettre, environnement, annule, local):
    from fastapi import Request
    from huggingface_hub import HfApi
    audits = {}

    def client(ecriture=False):
        token = environnement().get("HF_TOKEN")
        if ecriture and not token:
            raise ValueError("Configure un jeton Hugging Face autorisé en écriture.")
        return HfApi(endpoint="https://huggingface.co",token=token if ecriture else False)

    def travail(operation):
        stop = threading.Event()
        def executer(job):
            def suivi(phase, fait, total=0):
                if stop.is_set():
                    raise annule()
                job.update(phase=phase, fait=fait, total=total)
                if phase=="verify":
                    job["publication"]=True
            try:
                return operation(suivi)
            except (annule, ValueError):
                raise
            except Exception:
                raise ValueError("Opération interrompue. Vérifie le disque, la connexion, les droits et le nom du dépôt.") from None
        return soumettre("Distribution du corpus",executer,annulation=stop)

    @app.get("/api/corpus/bibliotheque")
    def bibliotheque(request: Request):
        local(request)
        base = racine()
        versions = []
        for f in (base/"publications").glob("*/local.json"):
            try:
                _,meta=paquet_local(base,f.parent.name)
                versions.append(dict(**resume(meta),date=f.stat().st_mtime))
            except (OSError,ValueError,TypeError,KeyError):
                continue
        return dict(exports=catalogue(base), versions=sorted(versions,key=lambda v:v["date"],reverse=True))

    @app.post("/api/corpus/recuperer")
    def importer(c:Importation,request:Request):
        local(request)
        api=HfApi(endpoint="https://huggingface.co",token=environnement().get("HF_TOKEN") or False)
        return travail(lambda suivi:recuperer(racine(),c.depot,api,suivi,c.reconstruire,c.limite))

    @app.post("/api/corpus/licences")
    def licences(c:Selection,request:Request):
        local(request)
        dossier=dossier_export(racine(),c.export)
        def operation(suivi):
            a=auditer(dossier,client(),suivi)
            audits[c.export]=a
            return a
        return travail(operation)

    @app.post("/api/corpus/parquet")
    def parquet(c:Preparation,request:Request):
        local(request)
        audit=audits.get(c.export)
        if not audit or audit["audit"]!=c.audit:
            raise ValueError("Relance l’audit des licences.")
        return travail(lambda suivi:preparer(racine(),c,audit,suivi))

    @app.get("/api/corpus/fiche/{numero}")
    def apercu(numero:str,request:Request):
        local(request)
        dossier,meta=paquet_local(racine(),numero)
        return dict(fiche=(dossier/"README.md").read_text(encoding="utf-8"), **resume(meta))

    @app.post("/api/corpus/publier")
    def publier(c:Envoi,request:Request):
        local(request)
        api=client(True)
        return travail(lambda suivi:envoyer(racine(),c,api,suivi))
