"""Tests du projet collaboratif : trois types de lots, deux transports, verrous et empreintes."""
import json
import shutil
import sqlite3
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from contextlib import closing

import collaboratif
from collaboratif import ErreurCollab, ProjetCollab, construire_contribution, importer_kit

ARCH = {"etages": 2, "width": 128, "layers": 4, "experts": 4, "top_k": 2,
        "partage": True, "contexte": 256, "vocab": 2048}


def base_factice(dossier):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "hierarchie.json").write_text(json.dumps(
        {"generation": 0, "architecture": ARCH, "tokenizer": "tok", "step": 10}), encoding="utf-8")
    for page in ("page-0-token.pt", "page-0-0.pt", "page-0-1.pt"):
        (dossier / page).write_bytes(page.encode())
    return dossier


def fabrique_factice(dossier):
    """Base Fabrique minimale : docs annotés et à annoter, positions et meta."""
    dossier = Path(dossier)
    (dossier / "annotations").mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(dossier / "annotations" / "pilote.sqlite")
    db.executescript("""
        CREATE TABLE docs(id INTEGER PRIMARY KEY, src INT, rang INT, groupe TEXT,
                          texte TEXT, notes TEXT, score REAL, decision TEXT);
        CREATE TABLE positions(src INT, rang INT);
        CREATE TABLE meta(config TEXT);
    """)
    db.execute("INSERT INTO docs VALUES (1, 0, 0, 'g', 'texte', '[]', 1.0, '')")
    db.execute("INSERT INTO docs VALUES (2, 0, 1, 'g', 'texte annoté', '[{\"q\": 1}]', 2.0, 'ok')")
    db.execute("INSERT INTO positions VALUES (0, 2)")
    db.execute("INSERT INTO meta VALUES (?)", (json.dumps({"recette": "fineweb"}),))
    db.commit()
    db.close()
    return dossier


class ProjetBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="collab-test-"))
        self.base = base_factice(self.tmp / "base")
        self.projet = ProjetCollab.creer(self.tmp / "projet", "Test", "desc", self.base)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestManifeste(ProjetBase):
    def test_identite_immuable(self):
        manifeste = self.projet.manifeste
        for cle in ("projet_id", "nom", "description", "version_moteur", "empreinte_base"):
            self.assertIn(cle, manifeste)
        self.assertEqual(len(self.projet.jeton), 32)
        again = ProjetCollab(self.tmp / "projet")
        self.assertEqual(again.manifeste["empreinte_base"], manifeste["empreinte_base"])

    def test_empreinte_sensible_au_manifeste_et_aux_poids_du_vocabulaire(self):
        avant = self.projet.manifeste["empreinte_base"]
        (self.base / "hierarchie.json").write_text(
            (self.base / "hierarchie.json").read_text(encoding="utf-8").replace('"step": 10', '"step": 11'),
            encoding="utf-8")
        self.assertNotEqual(collaboratif.empreinte_base(self.base), avant)
        (self.base / "hierarchie.json").write_text(json.dumps(
            {"generation": 0, "architecture": ARCH, "tokenizer": "tok", "step": 10}), encoding="utf-8")
        (self.base / "page-0-token.pt").write_bytes(b"modifie")
        self.assertNotEqual(collaboratif.empreinte_base(self.base), avant)

    def test_base_invalide_refusee(self):
        with self.assertRaises(ErreurCollab):
            ProjetCollab.creer(self.tmp / "vide", "x", "", self.tmp / "absent")


class TestLots(ProjetBase):
    def test_trois_types_valides(self):
        self.projet.ajouter_tache("etage_int4", {"etage": 1, "pas": 100, "batch": 4,
                                                 "seed": 7, "corpus_sha256": "ab"*32})
        self.projet.ajouter_tache("fabrique_corpus", {"projet": "pilote", "recette": "r",
                                                      "plages": {"0": [0, 10]}, "seuil": 30})
        self.projet.ajouter_tache("evaluation", {"etape_ou_branche": "E0", "graines": [1],
                                                 "profil_audit": "express"})
        statuts = [t["type"] for t in self.projet.taches()]
        self.assertEqual(statuts, ["etage_int4", "fabrique_corpus", "evaluation"])

    def test_params_incomplets_refuses(self):
        with self.assertRaises(ErreurCollab):
            self.projet.ajouter_tache("etage_int4", {"etage": 99, "pas": 1, "batch": 1,
                                                     "seed": 1, "corpus_sha256": "a"*64})
        with self.assertRaises(ErreurCollab):
            self.projet.ajouter_tache("fabrique_corpus", {"projet": "p", "recette": "r",
                                                          "plages": "pas-un-dictionnaire", "seuil": 1})
        with self.assertRaises(ErreurCollab):
            self.projet.ajouter_tache("evaluation", {"etape_ou_branche": "E0", "graines": [],
                                                      "profil_audit": "rapide"})

    def test_reservation_unique_et_ttl(self):
        tid = self.projet.ajouter_tache("etage_int4", {"etage": 0, "pas": 1, "batch": 1,
                                                       "seed": 1, "corpus_sha256": "a"*64})
        self.projet.reserver(tid, "alice", "RTX 3060")
        with self.assertRaises(ErreurCollab):
            self.projet.reserver(tid, "bob", "autre")
        with self.projet._conn() as connexion:
            connexion.execute("UPDATE taches SET ttl=1 WHERE id=?", (tid,))
        self.assertEqual(self.projet.taches()[0]["statut"], "disponible")

    def test_reservation_concurrente(self):
        tid = self.projet.ajouter_tache("evaluation", {"etape_ou_branche": "E0", "graines": [1],
                                                       "profil_audit": "complet"})
        gagnants, Echecs = [], []

        def réserver(pseudo):
            try:
                self.projet.reserver(tid, pseudo, "gpu")
                gagnants.append(pseudo)
            except ErreurCollab:
                Echecs.append(pseudo)

        threads = [threading.Thread(target=réserver, args=(f"p{i}",)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(gagnants), 1)
        self.assertEqual(len(Echecs), 5)

    def test_battement_reserve_seulement(self):
        tid = self.projet.ajouter_tache("etage_int4", {"etage": 0, "pas": 1, "batch": 1,
                                                       "seed": 1, "corpus_sha256": "a"*64})
        with self.assertRaises(ErreurCollab):
            self.projet.battement(tid, "alice", pas=1)
        self.projet.reserver(tid, "alice", "gpu")
        with self.assertRaises(ErreurCollab):
            self.projet.battement(tid, "bob", pas=1)
        progression = self.projet.battement(tid, "alice", pas=12, perte=3.1, tok_s=900)
        self.assertEqual(progression["pas"], 12)


class TestTransportFichier(ProjetBase):
    def setUp(self):
        super().setUp()
        self.contributeur = self.tmp / "contributeur"

    def test_kit_etage_import_signe(self):
        tid = self.projet.ajouter_tache("etage_int4", {"etage": 0, "pas": 1, "batch": 1,
                                                       "seed": 1, "corpus_sha256": "a"*64})
        kit = self.projet.exporter_kit(tid)
        lot = importer_kit(kit, self.contributeur)
        self.assertEqual(lot["tache_id"], tid)
        self.assertTrue((self.contributeur / "lots" / tid / "base" / "hierarchie.json").is_file())
        with tarfile.open(kit) as tar:
            membres = {m.name for m in tar.getmembers()}
        self.assertIn("lot/lot.json", membres)
        with tarfile.open(kit, "r:gz") as tar:
            extrait = self.tmp / "corrompu"
            tar.extractall(extrait, filter="data")
            (extrait / "lot" / "lot.json").write_text(json.dumps({"tache_id": "t999"}), encoding="utf-8")
            mauvais = self.tmp / "mauvais.tar.gz"
            with tarfile.open(mauvais, "w:gz") as arch:
                arch.add(extrait / "lot", arcname="lot")
        with self.assertRaises(ErreurCollab):
            importer_kit(mauvais, self.contributeur)

    def test_contribution_etage_valide_et_falsifiable(self):
        tid = self.projet.ajouter_tache("etage_int4", {"etage": 1, "pas": 1, "batch": 1,
                                                       "seed": 1, "corpus_sha256": "a"*64})
        kit = self.projet.exporter_kit(tid)
        lot = importer_kit(kit, self.contributeur)
        run = self.tmp / "run"
        run.mkdir()
        (run / "hierarchie.json").write_text(json.dumps(
            {"generation": 0, "architecture": ARCH, "tokenizer": "tok", "step": 11,
             "branche": {"corpus_sha256": "a"*64, "etage": 1, "base": self.projet.manifeste["empreinte_base"]}}), encoding="utf-8")
        (run / "page-0-token.pt").write_bytes(b"token")
        (run / "page-0-1.pt").write_bytes(b"entraine")
        archive = construire_contribution(lot, run, "alice", self.tmp / "retour" / "c.tar.gz")
        self.assertTrue(self.projet.soumettre(archive).is_file())
        self.assertEqual(self.projet.taches()[0]["statut"], "terminee")

        extrait = self.tmp / "ex"
        with tarfile.open(archive) as tar:
            tar.extractall(extrait, filter="data")
        (extrait / "contribution" / "page-0-1.pt").write_bytes(b"falsifie")
        faux = self.tmp / "faux.tar.gz"
        with tarfile.open(faux, "w:gz") as tar:
            tar.add(extrait / "contribution", arcname="contribution")
        with self.assertRaises(ErreurCollab):
            self.projet.soumettre(faux)

    def test_contribution_fabrique(self):
        fabrique = fabrique_factice(self.tmp / "corpus_synchro")
        original = collaboratif.fabrique_racine
        collaboratif.fabrique_racine = lambda: fabrique
        try:
            tid = self.projet.ajouter_tache("fabrique_corpus", {"projet": "pilote", "recette": "r",
                                                                "plages": {"0": [0, 2]}, "seuil": 30})
            kit = self.projet.exporter_kit(tid)
            lot = importer_kit(kit, self.contributeur)
            squelette = self.contributeur / "lots" / tid / "annotations" / "pilote.sqlite"
            self.assertTrue(squelette.is_file())
            with closing(sqlite3.connect(squelette)) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM docs WHERE notes!='[]'").fetchone()[0], 0)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM docs").fetchone()[0], 2)
            archive = construire_contribution(lot, fabrique / "annotations" / "pilote.sqlite",
                                              "alice", self.tmp / "retour" / "f.tar.gz")
            self.assertTrue(self.projet.soumettre(archive).is_file())
            extrait = self.tmp / "contrib-fabrique"
            with tarfile.open(archive) as tar:
                tar.extractall(extrait, filter="data")
            with closing(sqlite3.connect(extrait / "contribution" / "pilote.sqlite")) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM docs").fetchone()[0], 1)
        finally:
            collaboratif.fabrique_racine = original

    def test_bilans_successifs(self):
        for seed in (1, 2):
            tid = self.projet.ajouter_tache("evaluation", {
                "etape_ou_branche": "E0", "graines": [seed], "profil_audit": "express",
                "checkpoint": str(self.base)})
            lot = importer_kit(self.projet.exporter_kit(tid), self.contributeur)
            rapport = self.tmp / f"rapport-{seed}"
            rapport.mkdir()
            (rapport / "rapport.json").write_text(json.dumps({"profil": "express", "graines": [seed]}))
            self.projet.soumettre(construire_contribution(
                lot, rapport, "alice", self.tmp / "retour" / f"{tid}.tar.gz"))
            self.projet.integrer()
        bilans = json.loads((self.projet.dossier / "bilan_evaluations.json").read_text())
        self.assertEqual([b["graines"] for b in bilans], [[1], [2]])

    def test_contribution_evaluation(self):
        checkpoint = self.tmp / "a-sonder"
        shutil.copytree(self.base, checkpoint)
        tid = self.projet.ajouter_tache("evaluation", {"etape_ou_branche": "E0", "graines": [1],
                                                       "profil_audit": "express",
                                                       "checkpoint": str(checkpoint)})
        kit = self.projet.exporter_kit(tid)
        lot = importer_kit(kit, self.contributeur)
        dossier = self.tmp / "rapport"
        dossier.mkdir()
        (dossier / "rapport.json").write_text(json.dumps({"profil": "express", "score": 1, "graines": [1]}), encoding="utf-8")
        archive = construire_contribution(lot, dossier, "alice", self.tmp / "retour" / "e.tar.gz")
        self.assertTrue(self.projet.soumettre(archive).is_file())
        with tarfile.open(archive) as tar:
            tar.extractall(self.tmp / "ex2", filter="data")
        (self.tmp / "ex2" / "contribution" / "rapport.json").write_text(
            json.dumps({"profil": "rapide"}), encoding="utf-8")
        mauvais = self.tmp / "mauvais.tar.gz"
        with tarfile.open(mauvais, "w:gz") as tar:
            tar.add(self.tmp / "ex2" / "contribution", arcname="contribution")
        with self.assertRaises(ErreurCollab):
            self.projet.soumettre(mauvais)


try:
    import httpx  # noqa: F401
    import torch  # noqa: F401
    HTTP_DISPONIBLE = True
except Exception:
    HTTP_DISPONIBLE = False


@unittest.skipUnless(HTTP_DISPONIBLE, "httpx et torch requis pour le transport HTTP")
class TestTransportHTTP(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from studio import creer_studio
        self.tmp = Path(tempfile.mkdtemp(prefix="collab-http-"))
        self.base = base_factice(self.tmp / "base")
        self.client = TestClient(creer_studio(racine=self.tmp / "essais"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_depart_corpus_et_reservation_personnelle(self):
        from unittest.mock import patch
        api = "/api/collab"
        creation = self.client.post(api+"/projets",json={"nom":"Atlas"}).json()
        projet = api+"/projets/"+creation["projet_id"]
        auth = {"Authorization":"Bearer "+creation["jeton"]}
        self.assertNotIn("jeton", self.client.get(api+"/projets").text)
        self.assertIsNone(self.client.get(api+"/projets").json()[0]["identite"]["empreinte_base"])
        params = dict(projet="test",recette="a/b::text=1",plages={"0":[25,36]},seuil=30)
        with patch("collaboratif.fabrique_racine",return_value=self.tmp/"fabrique"):
            rep = self.client.post(projet+"/taches",json=dict(type="fabrique_corpus",preparer=True,nombre=3,params=params))
            self.assertEqual(rep.status_code,200,rep.text)
            self.assertEqual(len(rep.json()["ids"]),3)
            liste = self.client.get(api+"/projets",headers=auth).json()[0]["taches"]
            self.assertEqual([x["params"]["plages"]["0"] for x in liste],[[25,28],[28,32],[32,36]])
            charge = dict(pseudo="Alice",tache=liste[0]["id"],personnelle=True)
            reservation = self.client.post(projet+"/reserver",headers=auth,json=charge).json()
            tache = api+"/taches/"+charge["tache"]
            self.assertNotIn(reservation["cle"],self.client.get(api+"/projets").text)
            self.assertEqual(self.client.post(projet+"/reserver",headers=auth,json=charge).status_code,409)
            self.assertEqual(self.client.post(tache+"/liberer",headers=auth).status_code,409)
            perso = auth | {"X-Reservation":reservation["cle"]}
            self.assertEqual(self.client.get(tache+"/kit",headers=perso).status_code,200)
            self.assertEqual(self.client.post(tache+"/liberer",headers=perso).status_code,200)
            self.assertEqual(self.client.get(tache+"/kit",headers=perso).status_code,409)
            self.assertEqual(self.client.post(projet+"/reserver",headers=auth,json=charge).status_code,200)
            self.assertEqual(self.client.post(tache+"/liberer",headers=perso).status_code,409)
        etage = dict(type="etage_int4",params=dict(etage=1,batch=1,seed=19,pas=10,corpus_sha256="b"*64))
        self.assertEqual(self.client.post(projet+"/taches",json=etage).status_code,400)
        self.assertEqual(self.client.post(projet+"/gestion",json={"base":str(self.base)}).status_code,200)
        self.assertEqual(self.client.post(projet+"/gestion",json={"base":str(self.base)}).status_code,400)
        lot = self.client.post(projet+"/taches",json=etage)
        self.assertEqual(lot.status_code,200,lot.text)
        self.assertEqual(self.client.post(projet+"/taches",json=etage).status_code,400)
        charge["tache"] = lot.json()["id"]
        self.assertEqual(self.client.post(projet+"/reserver",headers=auth,json=charge).status_code,200)

    def test_relay_local_et_kit(self):
        from fastapi.testclient import TestClient
        from studio import creer_relais_collab
        api = "/api/collab/projets"
        creation = self.client.post(api,json={"nom":"Relais","base":str(self.base)}).json()
        projet = api+"/"+creation["projet_id"]
        url = projet+"/relay"
        auth = {"Authorization":"Bearer "+creation["jeton"]}
        for name in ("train.txt","validation.txt"):
            (self.tmp/name).write_text("Bonjour")
        options = dict(machines="Alice,Bob",batch=1,pas=10,archive=str(self.tmp))
        options["global"] = 2
        plan = self.client.post(url,json=dict(options,action="simuler")).json()
        self.assertEqual(plan["suivant"],["Bob","Alice"])
        self.assertFalse(self.client.get(api).json()[0]["taches"])
        self.assertEqual(self.client.post(url,json=dict(options,action="ouvrir")).status_code,200)
        self.assertEqual(self.client.post(projet+"/integrer",json={}).status_code,400)
        public = TestClient(creer_relais_collab(self.tmp/"essais"))
        self.assertIn(public.post(url,json={"action":"etat"},headers=auth).status_code,(403,404,405))
        self.assertNotIn(str(self.tmp),public.get(api,headers=auth).text)
        self.assertEqual(public.post(projet+"/reserver",headers=auth,
                                     json=dict(tache="t001",pseudo="Bob")).status_code,409)
        rep=public.post(projet+"/reserver",headers=auth,json=dict(tache="t001",pseudo="Alice"))
        self.assertEqual(rep.status_code,200,rep.text)
        self.assertNotIn(str(self.tmp),rep.text)

    def test_invitation_sans_acces_gestion(self):
        api = "/api/collab/projets"
        projet = self.client.post(api,json={"nom":"Atlas"}).json()
        origine = {"Origin":"http://127.0.0.1:7900"}
        auth = origine | {"Authorization":"Bearer "+projet["jeton"]}
        self.assertEqual(self.client.get(api,headers=origine).status_code,403)
        self.assertEqual(self.client.get(api,headers=auth).headers["access-control-allow-origin"],origine["Origin"])
        self.assertEqual(self.client.post(api+"/"+projet["projet_id"]+"/gestion",headers=auth,json={}).status_code,403)

    def test_relais_et_expiration(self):
        from fastapi.testclient import TestClient
        from studio import creer_relais_collab
        api = "/api/collab/projets"
        creation = self.client.post(api,json={"nom":"Relais","base":str(self.base)}).json()
        projet = api+"/"+creation["projet_id"]
        auth = {"Authorization":"Bearer "+creation["jeton"]}
        tache = self.client.post(projet+"/taches",json={"type":"etage_int4","params":{
            "etage":0,"seed":1,"pas":1,"batch":1,"corpus_sha256":"a"*64}}).json()["id"]
        lot = "/api/collab/taches/"+tache
        with TestClient(creer_relais_collab(self.tmp/"essais")) as relais:
            self.assertEqual(relais.get(api).status_code,401)
            self.assertEqual(relais.get(api,headers=auth).status_code,200)
            for path in ("/", "/docs", "/api/modeles", "/assets/studio.js", "/api/telemetrie"):
                self.assertEqual(relais.get(path,headers=auth).status_code,404)
            for path in (projet+"/gestion",projet+"/integrer","/api/collab/local/demarrer"):
                self.assertEqual(relais.post(path,headers=auth,json={}).status_code,404)
            self.assertEqual(relais.post(lot+"/soumettre",headers=auth,content=b"").status_code,403)
            def reserver():
                r=relais.post(projet+"/reserver",headers=auth,json={"pseudo":"Ana","tache":tache})
                return auth | {"X-Reservation":r.json()["cle"]}
            initial=reserver()
            self.assertEqual(relais.get(lot+"/kit",headers=initial).status_code,200)
            with ProjetCollab(creation["dossier"])._conn() as db:
                db.execute("UPDATE taches SET ttl=1")
            nouveau=reserver()
            self.assertNotEqual(initial,nouveau)
            self.assertEqual(relais.post(lot+"/battement",headers=initial,json={"pseudo":"Ana"}).status_code,409)
            self.assertEqual(relais.post(lot+"/liberer",headers=initial).status_code,409)
            self.assertEqual(relais.get(lot+"/kit",headers=nouveau).status_code,200)
            self.assertEqual(relais.post(lot+"/soumettre",headers=nouveau,content=b"invalid").status_code,400)
            self.assertEqual(relais.post(lot+"/liberer",headers=nouveau).status_code,200)

    def test_cycle_complet(self):
        creation = self.client.post("/api/collab/projets", json={
            "nom": "Cycle", "description": "", "base": str(self.base)}).json()
        self.assertIn("jeton", creation)
        enTete = {"Authorization": f"Bearer {creation['jeton']}"}
        sansJeton = self.client.get("/api/collab/projets", headers={"Authorization": "Bearer inconnu"})
        self.assertEqual(sansJeton.status_code, 403)
        # TestClient simule la machine locale (testclient) : l'ajout de lot y est permis.
        lot = self.client.post(f"/api/collab/projets/{creation['projet_id']}/taches",
                               headers={}, json={"type": "etage_int4", "params": {
                                   "etage": 0, "pas": 1, "batch": 1, "seed": 1, "corpus_sha256": "a"*64}})
        self.assertEqual(lot.status_code, 200, lot.text)
        tid = lot.json()["id"]
        reserver = self.client.post(f"/api/collab/projets/{creation['projet_id']}/reserver",
                                    headers=enTete, json={"tache": tid, "pseudo": "alice",
                                                          "materiel": "RTX 3060"})
        self.assertEqual(reserver.status_code, 200)
        self.assertEqual(self.client.get(f"/api/collab/taches/{tid}/kit", headers=enTete).status_code,403)
        enTete = enTete | {"X-Reservation": reserver.json()["cle"]}
        kit = self.client.get(f"/api/collab/taches/{tid}/kit", headers=enTete)
        self.assertEqual(kit.status_code, 200)
        battement = self.client.post(f"/api/collab/taches/{tid}/battement", headers=enTete,
                                     json={"pseudo": "alice", "pas": 5, "tok_s": 100})
        self.assertEqual(battement.status_code, 200)
        run = self.tmp / "run"
        run.mkdir()
        (run / "hierarchie.json").write_text(json.dumps(
            {"generation": 0, "architecture": ARCH, "tokenizer": "tok", "step": 11,
             "branche": {"corpus_sha256": "a"*64, "etage": 0, "base": ProjetCollab(Path(creation['dossier'])).manifeste["empreinte_base"]}}),
            encoding="utf-8")
        (run / "page-0-token.pt").write_bytes(b"token")
        (run / "page-0-0.pt").write_bytes(b"p")
        kit_local = self.tmp / "k.tar.gz"
        kit_local.write_bytes(kit.content)
        lot_importe = importer_kit(kit_local, self.tmp / "contrib-work")
        archive = construire_contribution(lot_importe, run, "alice", self.tmp / "contrib.tar.gz")
        soumission = self.client.post(f"/api/collab/taches/{tid}/soumettre", headers=enTete,
                                      content=archive.read_bytes())
        self.assertEqual(soumission.status_code, 200, soumission.text)
        tableau = self.client.get("/api/collab/projets", headers=enTete).json()[0]
        self.assertEqual(tableau["avancement"]["terminee"], 1)


if __name__ == "__main__":
    unittest.main()