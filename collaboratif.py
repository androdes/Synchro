"""Projet collaboratif Syncro : manifeste, lots de travail et double transport.

Un projet possède une identité immuable (empreinte SHA-256 de la base), un catalogue
de lots verrouillés et une base d'état SQLite qui arbitre les réservations entre les
serveurs Studio. Deux transports cohabitent : les archives .tar.gz échangées librement
et les routes HTTP /api/collab/* protégées par jeton.
"""
import hashlib
import re
from contextlib import closing, contextmanager
import json
import os
import secrets
import shutil
import sqlite3
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

TYPES_TACHE = ("etage_int4", "fabrique_corpus", "evaluation")
STATUTS = ("disponible", "reservee", "terminee", "integree")
PROFILS_AUDIT = ("express", "complet")
BAIL_DEFAUT = 6 * 3600
LIMITE_TELEVERSEMENT = 1_600_000_000
_FICHIER_MANIFESTE = "projet_collab.json"
_FICHIER_ETAT = "collab.sqlite"


class ErreurCollab(ValueError):
    """Demande invalide côté collaboratif."""


def _maintenant():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _temps():
    return time.time()


def empreinte_fichier(chemin):
    with Path(chemin).open("rb") as fichier:
        return hashlib.file_digest(fichier, "sha256").hexdigest()


def empreinte_base(dossier_base, bpe=None):
    """Même identité que les branches produites par le moteur de fusion."""
    from fusion_int4 import signature
    cle = signature(Path(dossier_base))
    if bpe:
        return hashlib.sha256((cle + "|" + empreinte_fichier(bpe)).encode()).hexdigest()
    return cle


def _ecrire_atomique(chemin, donnees):
    chemin = Path(chemin)
    temporaire = chemin.with_name(chemin.name + f".tmp{os.getpid()}")
    temporaire.write_bytes(donnees)
    os.replace(temporaire, chemin)


def _signature(donnees):
    return hashlib.sha256(donnees).hexdigest()


def _canonical(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")


def _verifier_membre(membre):
    nom = membre.name
    if nom.startswith("/") or ".." in Path(nom).parts or not (membre.isfile() or membre.isdir()):
        raise ErreurCollab(f"Archive suspecte · entrée interdite : {nom}")


def _extraire(archive, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    budget = min(128 * 2**30, int(shutil.disk_usage(destination).free * .9))
    vus = set()
    with tarfile.open(archive, "r|gz") as tar:
        for membre in tar:
            _verifier_membre(membre)
            nom = Path(membre.name)
            budget -= membre.size
            if nom in vus or len(vus) >= 50000 or budget < 0:
                raise ErreurCollab("Archive dupliquée ou trop volumineuse pour le disque.")
            vus.add(nom)
            tar.extract(membre, destination, filter="data", set_attrs=False)
    return destination


class ProjetCollab:
    """État d'un projet collaboratif : manifeste JSON + SQLite pour la concurrence."""

    def __init__(self, dossier):
        self.dossier = Path(dossier)
        self.chemin_manifeste = self.dossier / _FICHIER_MANIFESTE
        self.chemin_etat = self.dossier / _FICHIER_ETAT
        if not self.chemin_manifeste.is_file():
            raise ErreurCollab(f"Projet introuvable : {self.dossier}")
        self.manifeste = json.loads(self.chemin_manifeste.read_text(encoding="utf-8"))

        if self.chemin_etat.is_file():
            with self._conn() as db:
                row = db.execute("SELECT valeur FROM meta WHERE cle='relay'").fetchone()
                if row:
                    r = json.loads(row[0])
                    self.manifeste.update(base=r["base"], empreinte_base=r["empreinte_base"])

    @classmethod
    def creer(cls, dossier, nom, description, base=None, taches=(), jeton=None):
        dossier = Path(dossier)
        if (dossier / _FICHIER_MANIFESTE).exists():
            raise ErreurCollab("Ce projet existe déjà.")
        base = Path(base) if base else None
        if base and not (base / "hierarchie.json").is_file():
            raise ErreurCollab(f"Base INT4 invalide : {base}")
        dossier.mkdir(parents=True, exist_ok=True)
        manifeste = {
            "projet_id": secrets.token_urlsafe(6),
            "nom": nom,
            "description": description,
            "version_moteur": _version_moteur(),
            "empreinte_base": empreinte_base(base) if base else None,
            "base": str(base.resolve()) if base else None,
            "cree": _maintenant(),
        }
        _ecrire_atomique(dossier / _FICHIER_MANIFESTE,
                         json.dumps(manifeste, ensure_ascii=False, indent=2).encode("utf-8"))
        projet = cls(dossier)
        projet.jeton = jeton or secrets.token_urlsafe(24)
        with projet._conn() as connexion:
            connexion.execute("INSERT OR REPLACE INTO meta VALUES ('jeton', ?)", (projet.jeton,))
        for type_tache, params in taches:
            projet.ajouter_tache(type_tache, params)
        return projet

    @property
    def jeton(self):
        with self._conn() as connexion:
            ligne = connexion.execute("SELECT valeur FROM meta WHERE cle='jeton'").fetchone()
        return ligne[0] if ligne else None

    @jeton.setter
    def jeton(self, valeur):
        with self._conn() as connexion:
            connexion.execute("INSERT OR REPLACE INTO meta VALUES ('jeton', ?)", (valeur,))

    @contextmanager
    def _conn(self):
        connexion = sqlite3.connect(self.chemin_etat, timeout=30.0)
        connexion.executescript("""
            CREATE TABLE IF NOT EXISTS taches(
                id TEXT PRIMARY KEY, type TEXT NOT NULL, statut TEXT NOT NULL DEFAULT 'disponible',
                contributeur TEXT, materiel TEXT, ttl REAL, params TEXT NOT NULL,
                maj REAL NOT NULL, progression TEXT);
            CREATE TABLE IF NOT EXISTS meta(cle TEXT PRIMARY KEY, valeur TEXT NOT NULL);
        """)
        with closing(connexion), connexion:
            yield connexion

    def _ligne(self, connexion, tid):
        ligne = connexion.execute(
            "SELECT id, type, statut, contributeur, materiel, ttl, params, maj, progression"
            " FROM taches WHERE id=?", (tid,)).fetchone()
        if not ligne:
            raise ErreurCollab(f"Tâche inconnue : {tid}")
        clefs = ("id", "type", "statut", "contributeur", "materiel", "ttl", "params", "maj", "progression")
        tache = dict(zip(clefs, ligne))
        tache["params"] = json.loads(tache["params"])
        tache["progression"] = json.loads(tache["progression"]) if tache["progression"] else None
        return tache

    def attacher_base(self, base):
        base = Path(base).resolve()
        cle = empreinte_base(base)
        with self._conn() as db:
            db.execute("BEGIN IMMEDIATE")
            manifeste = json.loads(self.chemin_manifeste.read_text())
            if manifeste.get("base"):
                raise ErreurCollab("Une base est déjà attachée. Crée un autre projet pour changer de base.")
            manifeste.update(base=str(base), empreinte_base=cle)
            _ecrire_atomique(self.chemin_manifeste, _canonical(manifeste))
            self.manifeste = manifeste

    def ajouter_tache(self, type_tache, params):
        return self.ajouter_lots(type_tache, [params])[0]

    def ajouter_lots(self, type_tache, propositions):
        """Publier toute la série ou aucune si un seul lot est déjà attribué."""
        if type_tache not in TYPES_TACHE or not 1 <= len(propositions) <= 500:
            raise ErreurCollab("Choisis un type de tâche et entre 1 et 500 lots.")
        base = self.manifeste.get("base")
        if type_tache == "etage_int4" and not base:
            raise ErreurCollab("Attache une base INT4 avant de répartir ses étages.")
        if type_tache == "evaluation" and not base and any(not p.get("checkpoint") for p in propositions):
            raise ErreurCollab("Indique le checkpoint à évaluer.")
        lots = [valider_params(type_tache, p, base) for p in propositions]
        ids = []
        with self._conn() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM meta WHERE cle='relay'").fetchone():
                raise ErreurCollab("Relay gère les lots de ce projet.")
            existants = [json.loads(row[0]) for row in db.execute(
                "SELECT params FROM taches WHERE type=?", (type_tache,))]
            nombre = db.execute("SELECT COUNT(*) FROM taches").fetchone()[0]
            for params in lots:
                for autre in existants:
                    if type_tache == "etage_int4" and autre["etage"] == params["etage"]:
                        raise ErreurCollab(f"Étage E{params['etage']} déjà proposé dans ce projet.")
                    if type_tache == "fabrique_corpus" and autre["projet"] == params["projet"]:
                        for src, (a, b) in params["plages"].items():
                            if src in autre["plages"]:
                                x, y = autre["plages"][src]
                                if a < y and x < b:
                                    raise ErreurCollab(f"Source {src} déjà attribuée sur cette plage.")
                tid = f"t{nombre + len(ids) + 1:03d}"
                db.execute("INSERT INTO taches(id, type, statut, params, maj) VALUES (?, ?, 'disponible', ?, ?)",
                           (tid, type_tache, json.dumps(params, ensure_ascii=False), _temps()))
                ids.append(tid)
                existants.append(params)
        return ids

    def empreinte_lot(self, type_tache):
        # Une collecte réservée avant la fixation du modèle reste valable ensuite.
        return None if type_tache == "fabrique_corpus" else self.manifeste["empreinte_base"]

    def taches(self):
        self.liberer_expires()
        with self._conn() as connexion:
            identifiants = [r[0] for r in connexion.execute("SELECT id FROM taches ORDER BY id")]
            return [self._ligne(connexion, tid) for tid in identifiants]

    def _liberer_expires(self, connexion):
        connexion.execute("UPDATE taches SET statut='disponible', contributeur=NULL, materiel=NULL,"
                          " ttl=NULL, progression=NULL WHERE statut='reservee' AND ttl IS NOT NULL AND ttl < ?", (_temps(),))

    def liberer_expires(self):
        with self._conn() as connexion:
            self._liberer_expires(connexion)

    def reserver(self, tid, pseudo, materiel, bail=BAIL_DEFAUT, cle=None):
        if not 1 <= bail <= 86400:
            raise ErreurCollab("Durée de réservation invalide.")
        if not pseudo or not str(pseudo).strip():
            raise ErreurCollab("Indique un pseudo de contributeur.")
        with self._conn() as connexion:
            connexion.isolation_level = None
            try:
                connexion.execute("BEGIN IMMEDIATE")
                self._liberer_expires(connexion)
                row = connexion.execute("SELECT valeur FROM meta WHERE cle='relay'").fetchone()
                if row and json.loads(row[0]).get("mode","distribue")!="distribue":
                    raise ErreurCollab("Ce tour est réservé au pilote local.")
                affectation = self._ligne(connexion,tid)["params"].get("machine")
                if affectation and affectation != pseudo.strip():
                    raise ErreurCollab("Ce lot est attribué à " + affectation)
                res = connexion.execute(
                    "UPDATE taches SET statut='reservee', contributeur=?, materiel=?, ttl=?, maj=?"
                    " WHERE id=? AND statut='disponible'",
                    (str(pseudo).strip(), str(materiel or ""), _temps() + bail, _temps(), tid))
                if res.rowcount != 1:
                    raise ErreurCollab("Tâche déjà réservée ou indisponible.")
                connexion.execute("DELETE FROM meta WHERE cle=?", ("reservation_"+tid,))
                if cle:
                    connexion.execute("INSERT INTO meta VALUES (?,?)", ("reservation_"+tid, cle))
                connexion.execute("COMMIT")
            except Exception:
                if connexion.in_transaction:
                    connexion.execute("ROLLBACK")
                raise
            return self._ligne(connexion, tid)

    def _controler_reservation(self, db, tid, cle):
        db.execute("BEGIN IMMEDIATE")
        self._liberer_expires(db)
        tache = self._ligne(db, tid)
        detenteur = db.execute("SELECT valeur FROM meta WHERE cle=?", ("reservation_"+tid,)).fetchone()
        if cle is not None and (not isinstance(cle, str) or not cle.isascii()):
            raise ErreurCollab("Clé de réservation invalide.")
        row = db.execute("SELECT valeur FROM meta WHERE cle='relay'").fetchone()
        if row and json.loads(row[0]).get("mode","distribue")!="distribue":
            raise ErreurCollab("Ce lot est piloté localement.")
        if tache["params"].get("tour") and tache["statut"]!="reservee":
            raise ErreurCollab("Réserve cet étage avant de le remettre.")
        if detenteur or cle:
            if not detenteur or tache["statut"] != "reservee" or not secrets.compare_digest(
                    detenteur[0], cle or ""):
                raise ErreurCollab("Cette réservation ne t’appartient plus.")
        return tache

    def verifier_reservation(self, tid, cle=None, *, liberer=False):
        with self._conn() as db:
            self._controler_reservation(db, tid, cle)
            if liberer:
                if not cle:
                    raise ErreurCollab("Réservation sans clé de libération.")
                db.execute("UPDATE taches SET statut='disponible', contributeur=NULL, materiel=NULL,"
                           " ttl=NULL, progression=NULL, maj=? WHERE id=?", (_temps(), tid))
                db.execute("DELETE FROM meta WHERE cle=?", ("reservation_"+tid,))

    def battement(self, tid, pseudo, pas=None, perte=None, tok_s=None, bail=BAIL_DEFAUT, *, cle=None):
        if not 1 <= bail <= 86400:
            raise ErreurCollab("Durée de réservation invalide.")
        with self._conn() as connexion:
            tache = self._controler_reservation(connexion, tid, cle)
            if tache["statut"] != "reservee" or tache["contributeur"] != str(pseudo).strip():
                raise ErreurCollab("Ce contributeur ne détient pas cette réservation.")
            progression = {"pas": pas, "perte": perte, "tok_s": tok_s, "date": _maintenant()}
            connexion.execute("UPDATE taches SET progression=?, ttl=?, maj=? WHERE id=?",
                              (json.dumps(progression), _temps() + bail, _temps(), tid))
        return progression

    def marquer(self, tid, statut, contributeur=None):
        if statut not in STATUTS:
            raise ErreurCollab(f"Statut invalide : {statut}")
        with self._conn() as connexion:
            connexion.execute("UPDATE taches SET statut=?, contributeur=COALESCE(?, contributeur), maj=?"
                              " WHERE id=?", (statut, contributeur, _temps(), tid))

    def tableau(self):
        taches = self.taches()
        avancement = {statut: 0 for statut in STATUTS}
        for tache in taches:
            avancement[tache["statut"]] += 1
            for champ in ("corpus_archive", "checkpoint"):
                tache["params"].pop(champ, None)
        identite = {cle: self.manifeste[cle] for cle in
                    ("projet_id", "nom", "description", "version_moteur", "empreinte_base", "cree")}
        if self.manifeste.get("base"):
            fichier = Path(self.manifeste["base"]) / "hierarchie.json"
            if fichier.is_file():
                arch = json.loads(fichier.read_text())["architecture"]
                identite.update(etages=arch["etages"], graine=arch.get("seed"), precision=arch.get("precision_experts","int4"))
        with self._conn() as db:
            row = db.execute("SELECT valeur FROM meta WHERE cle='relay'").fetchone()
            if row:
                r = json.loads(row[0])
                identite["relay"] = {k:r[k] for k in ("tour","pas","batch","consolidation","positions",
                    "affectations","suivant","octets_base","octets_archive","debut")}
                identite["relay"].update({k:r[k] for k in ("mode","auto","tours","ordre","vagues","device",
                    "positions_total","octets_reseau","pics_locaux","pic_global") if k in r})
                identite["relay"].update(mesures=r.get("mesures",{}),fini=bool(r.get("sortie")), fusion=bool(r.get("fusion")))
        return {"identite": identite, "avancement": avancement, "taches": taches}

    # -- Transport fichier : kits et contributions ------------------------------------

    def chemin_kit(self, tid):
        return self.dossier / "kits" / f"lot_{self.manifeste['projet_id']}_{tid}.tar.gz"

    def exporter_kit(self, tid, avec_moteurs=False, force=False):
        with self._conn() as connexion:
            row = connexion.execute("SELECT valeur FROM meta WHERE cle='relay'").fetchone()
            if row and json.loads(row[0]).get("mode","distribue")!="distribue":
                raise ErreurCollab("Aucun kit pour un tour local.")
            tache = self._ligne(connexion, tid)
        archive = self.chemin_kit(tid)
        if archive.is_file() and not force:
            return archive
        with tempfile.TemporaryDirectory(dir=self.dossier, prefix=".kit-") as tmp:
            stage = Path(tmp) / "lot"
            stage.mkdir()
            lot = {"projet_id": self.manifeste["projet_id"], "nom": self.manifeste["nom"],
                   "tache_id": tid, "type": tache["type"], "params": tache["params"],
                   "empreinte_base": self.empreinte_lot(tache["type"]), "date": _maintenant()}
            if tache["type"] == "etage_int4":
                base = Path(self.manifeste["base"])
                copie = stage / "base"
                copie.mkdir()
                generation = json.loads((base / "hierarchie.json").read_text())["generation"]
                for chemin in sorted(base.glob(f"page-{generation}-*.pt")):
                    shutil.copy2(chemin, copie / chemin.name)
                shutil.copy2(base / "hierarchie.json", copie / "hierarchie.json")
                if empreinte_base(copie) != lot["empreinte_base"]:
                    raise ErreurCollab("Base modifiée ou ancien format de projet. Recrée le projet depuis la base stable.")
                archive_corpus = tache["params"].get("corpus_archive")
                if archive_corpus and Path(archive_corpus).is_file():
                    shutil.copy2(archive_corpus, stage / "corpus.tar.gz")
                    if empreinte_fichier(stage / "corpus.tar.gz") != lot["params"]["corpus_sha256"]:
                        raise ErreurCollab("Le corpus a changé depuis la création du lot.")
            elif tache["type"] == "fabrique_corpus":
                _squelette(tache["params"], stage / "annotations")
                bpe = Path(fabrique_racine()) / "annotations" / f"{tache['params']['projet']}.bpe.json"
                if bpe.is_file():
                    shutil.copy2(bpe, stage / "annotations" / f"{tache['params']['projet']}.bpe.json")
                if avec_moteurs:
                    moteurs = Path(fabrique_racine()) / "moteurs"
                    if moteurs.is_dir():
                        shutil.copytree(moteurs, stage / "moteurs")
            else:
                if not tache["params"].get("checkpoint"):
                    raise ErreurCollab("Indique le checkpoint à sonder dans les paramètres du lot.")
                checkpoint = Path(tache["params"]["checkpoint"])
                if not checkpoint.is_dir():
                    raise ErreurCollab(f"Dossier de checkpoint introuvable : {checkpoint}")
                shutil.copytree(checkpoint, stage / "checkpoint")
            lot["params"].pop("checkpoint", None)
            if lot["params"].pop("corpus_archive", None):
                lot["params"]["corpus_inclus"] = True
            lot["fichiers"] = {str(f.relative_to(stage)): empreinte_fichier(f)
                               for f in stage.rglob("*") if f.is_file()}
            lot["signature"] = _signature(_canonical(lot))
            (stage / "lot.json").write_bytes(_canonical(lot))
            archive.parent.mkdir(parents=True, exist_ok=True)
            temporaire = Path(tmp) / "kit.tar.gz"
            with tarfile.open(temporaire, "w:gz") as tar:
                tar.add(stage, arcname="lot")
            os.replace(temporaire, archive)
        return archive


    def dossier_contribution(self, tid, pseudo):
        nom = re.sub(r"[^a-zA-Z0-9_-]", "_", pseudo)[:64] or "local"
        return self.dossier / "contributions" / f"contrib_{tid}_{nom}.tar.gz"

    def soumettre(self, archive, pseudo=None, *, tid_attendu=None, cle=None):
        archive = Path(archive)
        with tempfile.TemporaryDirectory(dir=self.dossier, prefix=".soumis-") as tmp:
            extrait = _extraire(archive, tmp) / "contribution"
            tete = json.loads((extrait / "contribution.json").read_text(encoding="utf-8"))
            if tid_attendu and tete["tache_id"] != tid_attendu:
                raise ErreurCollab("Archive destinée à un autre lot.")
            self.verifier_reservation(tete["tache_id"], cle)
            with self._conn() as connexion:
                tache = self._ligne(connexion, tete["tache_id"])
            if tache["statut"] in ("terminee", "integree"):
                raise ErreurCollab("Ce lot a déjà été remis.")
            if tache["statut"] == "reservee" and tache["contributeur"] != tete.get("pseudo"):
                raise ErreurCollab("Le pseudo ne correspond pas à la réservation.")
            lot = {"projet_id": self.manifeste["projet_id"], "tache_id": tete["tache_id"],
                   "type": tache["type"], "params": tache["params"],
                   "empreinte_base": self.empreinte_lot(tache["type"])}
            contribution = valider_contribution(lot, extrait, base=self.manifeste["base"])
            auteur = pseudo or contribution["pseudo"]
            if tache["params"].get("tour") and auteur!=tache["contributeur"]:
                raise ErreurCollab("Remise hors affectation.")
            destination = self.dossier_contribution(tete["tache_id"], auteur)
            destination.parent.mkdir(parents=True, exist_ok=True)
            copie = Path(tmp) / "remise.tar.gz"
            shutil.copy2(archive, copie)
            with self._conn() as db:
                tid = tete["tache_id"]
                actuel = self._controler_reservation(db, tid, cle)
                if (actuel["statut"], actuel["contributeur"]) != (tache["statut"], tache["contributeur"]):
                    raise ErreurCollab("La réservation a changé pendant la remise.")
                copie.replace(destination)
                db.execute("UPDATE taches SET statut='terminee', contributeur=?, maj=? WHERE id=?",
                           (auteur, _temps(), tid))
        return destination

    # -- Intégration côté coordinateur -------------------------------------------------

    def contributions_terminees(self):
        with self._conn() as connexion:
            lignes = connexion.execute(
                "SELECT id, type, params, contributeur FROM taches WHERE statut='terminee'").fetchall()
        retour = []
        for tid, type_tache, params, pseudo in lignes:
            archive = self.dossier_contribution(tid, pseudo)
            if archive.is_file():
                retour.append({"tid": tid, "type": type_tache, "params": json.loads(params),
                               "contributeur": pseudo, "archive": archive})
        return retour

    def integrer(self, lancer_couture=False):
        # A separate SQLite lock serializes merges without blocking lease renewal.
        with closing(sqlite3.connect(self.dossier / "integration.sqlite", timeout=0)) as verrou:
            try:
                verrou.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise ErreurCollab("Intégration déjà en cours.") from exc
            with self._conn() as db:
                if db.execute("SELECT 1 FROM meta WHERE cle='relay'").fetchone():
                    raise ErreurCollab("Utilise la consolidation Relay.")
            return self._integrer(lancer_couture)

    def _integrer(self, lancer_couture):
        import subprocess
        import sys
        resultat = {"fabrique": [], "int4": [], "evaluation": [], "couture": None}
        branches, rapports = [], []
        nouvelles = self.contributions_terminees()
        types = {x["type"] for x in nouvelles}
        # A later wave of results must include earlier branches and evaluation reports.
        for t in self.taches():
            if t["statut"] != "integree" or t["type"] not in types:
                continue
            if t["type"] == "etage_int4":
                branches.append(str(self.dossier / "branches" / t["id"]))
            elif t["type"] == "evaluation" and not rapports:
                rapports = json.loads((self.dossier / "bilan_evaluations.json").read_text())
        for entree in nouvelles:
            with tempfile.TemporaryDirectory(dir=self.dossier, prefix=".integ-") as tmp:
                extrait = _extraire(entree["archive"], tmp) / "contribution"
                valider_contribution(dict(projet_id=self.manifeste["projet_id"], tache_id=entree["tid"],
                    type=entree["type"], params=entree["params"], empreinte_base=self.empreinte_lot(entree["type"])),
                    extrait, base=self.manifeste["base"])
                if entree["type"] == "fabrique_corpus":
                    from delegation import fusionner_bases
                    fusionner_bases(entree["params"]["projet"], extrait / f"{entree['params']['projet']}.sqlite",
                                    seuil=entree["params"]["seuil"], exporter=True, base=fabrique_racine())
                    resultat["fabrique"].append(entree["tid"])
                elif entree["type"] == "etage_int4":
                    branche = self.dossier / "branches" / entree["tid"]
                    if branche.exists():
                        shutil.rmtree(branche)
                    branche.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(extrait, branche)
                    branches.append(str(branche))
                    resultat["int4"].append(entree["tid"])
                else:
                    rapports.append(json.loads((extrait / "rapport.json").read_text(encoding="utf-8")))
                    resultat["evaluation"].append(entree["tid"])
        if branches:
            from fusion_int4 import fusionner
            fusion = self.dossier / "fusion" / f"fusion-{int(_temps())}-{secrets.token_hex(3)}"
            fusionner(self.manifeste["base"], branches, fusion)
            resultat["fusion"] = str(fusion)
            commande = [sys.executable, "app.py", "entrainer", "--base-construction", str(fusion),
                        "--couture-int4", "--stockage", "ram", "--out", str(fusion.parent / f"couture-{fusion.name}")]
            resultat["commande_couture"] = commande
            if lancer_couture:
                subprocess.Popen(commande, cwd=Path(__file__).resolve().parent)
        if rapports:
            _ecrire_atomique(self.dossier / "bilan_evaluations.json", _canonical(rapports))
            lignes = ["# Bilans d'évaluation collaboratifs", ""]
            for rapport in rapports:
                score = rapport.get("domaines", {}).get("general", {}).get("score")
                note = f"{score:.2f} / 100" if isinstance(score, (int, float)) else "score indisponible"
                lignes.append(f"- **{rapport.get('etape_ou_branche', '?')}** · {note} · **{rapport.get('profil')}** · {rapport.get('date', '?')} · "
                              f"empreinte `{rapport.get('empreinte_base', '?')[:12]}`")
            _ecrire_atomique(self.dossier / "bilan_evaluations.md", ("\n".join(lignes) + "\n").encode("utf-8"))
            resultat["bilan"] = str(self.dossier / "bilan_evaluations.md")
        for tid in resultat["fabrique"] + resultat["int4"] + resultat["evaluation"]:
            self.marquer(tid, "integree")
        return resultat


def importer_kit(archive, dossier_travail):
    """Vérifie la signature du lot et l'installe dans le dossier de travail du contributeur."""
    dossier_travail = Path(dossier_travail)
    dossier_travail.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dossier_travail, prefix=".kit-") as tmp:
        extrait = _extraire(archive, tmp) / "lot"
        lot = json.loads((extrait / "lot.json").read_text(encoding="utf-8"))
        signature = lot.pop("signature", None)
        if signature != _signature(_canonical(lot)):
            raise ErreurCollab("Spécification du lot signée invalide.")
        if not re.fullmatch(r"t[0-9]+", lot["tache_id"]):
            raise ErreurCollab("Identifiant de tâche incorrect.")
        if lot["type"] not in TYPES_TACHE:
            raise ErreurCollab(f"Type de lot inconnu : {lot['type']}")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", lot["projet_id"]):
            raise ErreurCollab("Identifiant de projet invalide.")
        if "fichiers" in lot:
            fichiers = {str(f.relative_to(extrait)): empreinte_fichier(f)
                        for f in extrait.rglob("*") if f.is_file() and f != extrait / "lot.json"}
            if lot["fichiers"] != fichiers:
                raise ErreurCollab("Le contenu du kit a changé.")
        if any(lot["params"].get(k) for k in ("checkpoint", "corpus_archive")):
            raise ErreurCollab("Chemin externe interdit dans le kit.")
        valider_params(lot["type"], lot["params"], extrait/"base" if lot["type"]=="etage_int4" else None)
        destination = dossier_travail / "lots" / lot["tache_id"]
        if destination.exists():
            raise ErreurCollab("Dossier de lot déjà utilisé. Choisis un nouveau dossier.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(extrait), str(destination))
    return lot


def construire_contribution(lot, dossier_run, pseudo, destination, materiel="", metriques=None):
    """Archive légère contrib_<tache>_<pseudo>.tar.gz : uniquement le delta utile au lot."""
    dossier_run = Path(dossier_run)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metriques = dict(metriques or {})
    metriques["materiel"] = materiel
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".contrib-") as tmp:
        stage = Path(tmp) / "contribution"
        stage.mkdir()
        empreintes = {}
        if lot["type"] == "etage_int4":
            branche = json.loads((dossier_run / "hierarchie.json").read_text(encoding="utf-8"))
            generation = branche["generation"]
            etage = lot["params"]["etage"]
            fichiers = ["hierarchie.json", f"page-{generation}-token.pt", f"page-{generation}-{etage}.pt"]
            for nom in fichiers:
                shutil.copy2(dossier_run / nom, stage / nom)
        elif lot["type"] == "fabrique_corpus":
            source = dossier_run if dossier_run.suffix == ".sqlite" else \
                dossier_run / "annotations" / f"{lot['params']['projet']}.sqlite"
            copie = stage / f"{lot['params']['projet']}.sqlite"
            db = sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=30.0)
            cible = sqlite3.connect(copie)
            try:
                db.backup(cible)
            finally:
                cible.close()
                db.close()
            db_contribution = sqlite3.connect(copie)
            try:
                with db_contribution:
                    db_contribution.execute("DELETE FROM docs WHERE notes='[]'")
                    # Une base de retour ne doit jamais avancer un curseur non attribué.
                    db_contribution.execute("CREATE TABLE IF NOT EXISTS delegation_plage(src INTEGER PRIMARY KEY, debut INT, decalage INT)")
                    db_contribution.execute("DELETE FROM delegation_plage")
                    db_contribution.executemany("INSERT INTO delegation_plage VALUES(?,?,0)",
                                                [(int(k), v[0]) for k,v in lot["params"]["plages"].items()])
                    _verifier_plages(db_contribution, lot["params"]["plages"])
                db_contribution.execute("VACUUM")
            finally:
                db_contribution.close()
            fichiers = [copie.name]
        else:
            if not (dossier_run / "rapport.json").is_file():
                raise ErreurCollab("Attends la fin de l’évaluation avant l’envoi.")
            rapport = json.loads((dossier_run / "rapport.json").read_text(encoding="utf-8"))
            rapport["empreinte_base"] = lot["empreinte_base"]
            rapport["signature"] = _signature(_canonical({k: v for k, v in rapport.items()
                                                          if k != "signature"}))
            (stage / "rapport.json").write_bytes(_canonical(rapport))
            fichiers = ["rapport.json"]
        for nom in fichiers:
            empreintes[nom] = empreinte_fichier(stage / nom)
        contribution = {"projet_id": lot["projet_id"], "tache_id": lot["tache_id"], "type": lot["type"],
                        "pseudo": str(pseudo).strip(), "materiel": materiel,
                        "empreinte_base": lot["empreinte_base"], "metriques": metriques,
                        "empreintes": empreintes, "date": _maintenant()}
        contribution["signature"] = _signature(_canonical({"empreinte_base": contribution["empreinte_base"],
                                                           "empreintes": empreintes,
                                                           "tache_id": lot["tache_id"]}))
        (stage / "contribution.json").write_bytes(_canonical(contribution))
        temporaire = destination.with_name(destination.name + ".tmp" + secrets.token_hex(8))
        with tarfile.open(temporaire, "w:gz") as tar:
            tar.add(stage, arcname="contribution")
        os.replace(temporaire, destination)
    return destination


def valider_contribution(lot, dossier_contrib, base=None):
    """Vérifie signatures et empreintes SHA-256 avant d'accepter une contribution."""
    dossier_contrib = Path(dossier_contrib)
    contribution = json.loads((dossier_contrib / "contribution.json").read_text(encoding="utf-8"))
    if contribution.get("type") != lot["type"] or contribution["projet_id"] != lot["projet_id"] or contribution["tache_id"] != lot["tache_id"]:
        raise ErreurCollab("Contribution destinée à un autre lot.")
    if contribution["empreinte_base"] != lot["empreinte_base"]:
        raise ErreurCollab("Empreinte de base différente du projet.")
    signature = contribution.pop("signature", None)
    if signature != _signature(_canonical({"empreinte_base": contribution["empreinte_base"],
                                           "empreintes": contribution["empreintes"],
                                           "tache_id": contribution["tache_id"]})):
        raise ErreurCollab("Signature de contribution invalide.")
    presents = {f.name for f in dossier_contrib.iterdir() if f.name != "contribution.json"}
    if not presents or set(contribution["empreintes"]) != presents:
        raise ErreurCollab("Liste des fichiers de contribution incohérente.")
    for nom, attendu in contribution["empreintes"].items():
        if Path(nom).name != nom or empreinte_fichier(dossier_contrib / nom) != attendu:
            raise ErreurCollab(f"Empreinte SHA-256 invalide pour {nom}.")
    if lot["type"] == "etage_int4":
        branche = json.loads((dossier_contrib / "hierarchie.json").read_text(encoding="utf-8"))
        reference = json.loads((Path(base) / "hierarchie.json").read_text(encoding="utf-8")) if base else None
        info = branche.get("branche") or {}
        if info.get("etage") != lot["params"]["etage"] or info.get("base") != lot["empreinte_base"]:
            raise ErreurCollab("Branche INT4 hors lot ou issue d'une autre base.")
        if info.get("corpus_sha256") != lot["params"].get("corpus_sha256"):
            raise ErreurCollab("Corpus de la branche différent du lot.")
        if reference:
            if branche.get("step") != reference["step"] + lot["params"]["pas"]:
                raise ErreurCollab("La branche ne couvre pas le nombre de pas demandé.")
            clefs = ("precision_experts", "width", "layers", "etages", "experts", "top_k", "partage", "contexte", "vocab",
                     "couches_etages", "experts_etages", "top_k_etages", "largeurs_experts", "largeurs_partages", "attention_config")
            if any(branche["architecture"].get(c) != reference["architecture"].get(c) for c in clefs):
                raise ErreurCollab("Dimensions de la branche différentes de la base.")
            if branche["tokenizer"] != reference["tokenizer"]:
                raise ErreurCollab("Vocabulaire modifié dans la branche.")
    elif lot["type"] == "fabrique_corpus":
        db = dossier_contrib / f"{lot['params']['projet']}.sqlite"
        source = Path(fabrique_racine()) / "annotations" / f"{lot['params']['projet']}.sqlite"
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as connexion:
            _verifier_plages(connexion, lot["params"]["plages"])
            meta = connexion.execute("SELECT config FROM meta").fetchone()
        if not source.is_file() or not meta:
            raise ErreurCollab("Base du corpus fabrique illisible.")
        with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=30.0)) as reference:
            meta_source = reference.execute("SELECT config FROM meta").fetchone()
        if meta != meta_source:
            raise ErreurCollab("Base du corpus fabrique incompatible avec le lot.")
    else:
        rapport = json.loads((dossier_contrib / "rapport.json").read_text(encoding="utf-8"))
        if rapport.get("profil") != lot["params"]["profil_audit"] or rapport.get("graines") != lot["params"]["graines"]:
            raise ErreurCollab("Profil ou graines du rapport différents du lot.")
        if rapport.get("empreinte_base") != lot["empreinte_base"]:
            raise ErreurCollab("Rapport d'évaluation signé sur une autre base.")
    return contribution


def _verifier_plages(db, plages):
    reserves = {int(k): tuple(v) for k, v in plages.items()}
    for src, debut, fin in db.execute("SELECT src, min(rang), max(rang) FROM docs GROUP BY src"):
        if src not in reserves or not reserves[src][0] < debut <= fin <= reserves[src][1]:
            raise ErreurCollab("Document hors des plages du lot.")
    for src, rang in db.execute("SELECT src, rang FROM positions"):
        if src not in reserves or not reserves[src][0] <= rang <= reserves[src][1]:
            raise ErreurCollab("Curseur hors des plages du lot.")
    if dict(db.execute("SELECT src, debut FROM delegation_plage")) != {k:v[0] for k,v in reserves.items()}:
        raise ErreurCollab("Les plages retournées ne correspondent pas au lot.")
    if dict(db.execute("SELECT src, rang FROM positions")) != {k:v[1] for k,v in reserves.items()}:
        raise ErreurCollab("Une plage n’est pas terminée.")


def fabrique_racine():
    from fabrique import RACINE
    return RACINE


def _version_moteur():
    chemin = Path(__file__).resolve().parent / "version.py"
    if chemin.is_file():
        import version
        return str(getattr(version, "VERSION", "inconnue"))
    return "inconnue"


def _squelette(params, dossier_annotations):
    """Copie allégée de la base Fabrique avec plages réservées (même schéma que delegation.py)."""
    dossier_annotations.mkdir(parents=True, exist_ok=True)
    projet = params["projet"]
    source = fabrique_racine() / "annotations" / f"{projet}.sqlite"
    if not source.is_file():
        raise ErreurCollab(f"Base Fabrique introuvable : {source}")
    cible = dossier_annotations / f"{projet}.sqlite"
    source_db = sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=30.0)
    cible_db = sqlite3.connect(cible)
    try:
        source_db.backup(cible_db)
    finally:
        cible_db.close()
        source_db.close()
    db = sqlite3.connect(cible)
    try:
        with db:
            db.execute('UPDATE docs SET texte="", notes="[]"')
            db.execute("CREATE TABLE IF NOT EXISTS delegation_plage(src INTEGER PRIMARY KEY, debut INT, decalage INT)")
            db.execute("DELETE FROM delegation_plage")
            db.execute("DELETE FROM positions")
            for src_id, (debut, _fin) in params["plages"].items():
                db.execute("INSERT INTO positions VALUES (?, ?)", (int(src_id), debut))
                db.execute("INSERT OR REPLACE INTO delegation_plage VALUES (?, ?, 0)", (int(src_id), int(debut)))
        db.execute("VACUUM")
    finally:
        db.close()


def valider_params(type_tache, params, base=None):
    params = dict(params)
    if type_tache == "etage_int4":
        for cle in ("pas", "batch", "seed"):
            if type(params.get(cle)) is not int:
                raise ErreurCollab(f"Paramètre entier requis pour la tâche INT4 : {cle}")
        if base:
            arch = json.loads((Path(base) / "hierarchie.json").read_text(encoding="utf-8"))["architecture"]
            etages = arch["etages"]
            if params["seed"] != arch.get("seed", params["seed"]):
                raise ErreurCollab(f"La base impose sa graine {arch['seed']}. Utilise-la pour ce lot.")
            if not isinstance(params.get("etage"), int) or not 0 <= params["etage"] < etages:
                raise ErreurCollab(f"Étage hors de la base (0..{etages - 1}).")
        if params["pas"] < 1 or params["batch"] < 1:
            raise ErreurCollab("Le batch et le nombre de pas doivent être positifs.")
        if params.get("corpus_archive"):
            archive = Path(params["corpus_archive"]).resolve()
            if not archive.is_file():
                raise ErreurCollab("Archive du corpus introuvable.")
            sha = empreinte_fichier(archive)
            if params.get("corpus_sha256") and params["corpus_sha256"] != sha:
                raise ErreurCollab("Empreinte de l’archive différente du SHA-256 annoncé.")
            params.update(corpus_sha256=sha, corpus_archive=str(archive))
        if not re.fullmatch("[0-9a-f]{64}", str(params.get("corpus_sha256") or "")):
            raise ErreurCollab("Indique corpus_sha256 ou corpus_archive pour la tâche INT4.")
    elif type_tache == "fabrique_corpus":
        for cle in ("recette", "projet"):
            if not isinstance(params.get(cle), str) or not params[cle].strip():
                raise ErreurCollab(f"Chaîne requise pour la tâche Fabrique : {cle}")
        plages = params.get("plages")
        if not isinstance(plages, dict) or not plages or any(
                not isinstance(v, list) or len(v) != 2 or not all(isinstance(x, int) for x in v)
                for v in plages.values()):
            raise ErreurCollab("plages doit associer chaque source à [rang_debut, rang_fin].")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", params["projet"]):
            raise ErreurCollab("Nom de projet invalide.")
        if any(not re.fullmatch(r"0|[1-9][0-9]?", str(k)) or not 0 <= a < b
               for k, (a, b) in plages.items()):
            raise ErreurCollab("Plage invalide. Indique deux bornes croissantes à partir de zéro.")
        if not isinstance(params.get("seuil"), int) or not 0 <= params["seuil"] <= 100:
            raise ErreurCollab("seuil entier requis pour la tâche Fabrique.")
    elif type_tache == "evaluation":
        if not isinstance(params.get("etape_ou_branche"), str) or not params["etape_ou_branche"].strip():
            raise ErreurCollab("etape_ou_branche requis pour la tâche d'évaluation.")
        graines = params.get("graines")
        if not isinstance(graines, list) or not graines or not all(type(g) is int for g in graines):
            raise ErreurCollab("graines doit être une liste d'entiers.")
        if params.get("profil_audit") not in PROFILS_AUDIT:
            raise ErreurCollab("profil_audit doit valoir express ou complet.")
        if len(set(graines)) != len(graines):
            raise ErreurCollab("Choisis des graines distinctes pour le bilan.")
        if not params.get("checkpoint") and base:
            params["checkpoint"] = str(Path(base).resolve())
        if params.get("checkpoint") and not Path(params["checkpoint"]).is_dir():
            raise ErreurCollab("Dossier de checkpoint introuvable.")
    else:
        raise ErreurCollab(f"Type de tâche inconnu : {type_tache}")
    return params


def projets_ouverts(racine):
    """Liste les projets collaboratifs d'un dossier racine (avancement global)."""
    retour = []
    for chemin in sorted(Path(racine).glob(f"*/{_FICHIER_MANIFESTE}")):
        try:
            projet = ProjetCollab(chemin.parent)
            retour.append(projet.tableau())
        except (ErreurCollab, OSError, ValueError):
            continue
    return retour

def preparer_collecte(params, nombre):
    # La création du squelette express ne demande aucune ligne à Hugging Face.
    from donnees import sources_huggingface
    from fabrique import Projet, construire
    params = valider_params("fabrique_corpus", params)
    sources = sources_huggingface(params["recette"])
    if not 1 <= nombre <= 500 or len(params["plages"]) != 1 and nombre != 1:
        raise ErreurCollab("Découpe une seule source à la fois, en 1 à 500 lots.")
    for src, (a, b) in params["plages"].items():
        if int(src) >= len(sources) or b-a < nombre:
            raise ErreurCollab("Source absente ou moins de lignes que de lots.")
    base = fabrique_racine()
    chemin = base/"annotations"/(params["projet"]+".sqlite")
    if not chemin.exists():
        c = Projet(nom=params["projet"], recette=params["recette"], seuil=params["seuil"], mode="express")
        construire(c, lambda: False, lambda _: None, base, plages={})
    with closing(sqlite3.connect(chemin.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        cfg = json.loads(db.execute("SELECT config FROM meta").fetchone()[0])
        if cfg[2] != json.loads(json.dumps(sources)):
            raise ErreurCollab("Ce nom de corpus existe avec une autre recette. Choisis un nouveau nom.")
    if nombre == 1:
        return [params]
    limites = [a + (b-a)*i//nombre for i in range(nombre+1)]
    return [dict(params, plages={src:[x,y]}) for x,y in zip(limites, limites[1:])]
