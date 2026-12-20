"""Tests hors réseau des frontières d’un lot et de ses données."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from collaboratif import (ErreurCollab, ProjetCollab, construire_contribution, empreinte_fichier,
                          importer_kit, _verifier_plages)
from execution_collab import corpus_verifie, executer_lot
from fabrique import Projet, construire
from test_collaboratif import base_factice
from test_fabrique import Flux


class TestTravailLocal(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.r = Path(tmp.name)
        self.projet = ProjetCollab.creer(self.r/"projet", "mini", "", base_factice(self.r/"base"))

    def test_archive_et_partitions(self):
        archive = self.r/"jeu.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for nom in ("train.txt", "validation.txt"):
                (self.r/nom).write_text(nom)
                tar.add(self.r/nom, arcname="corpus/"+nom)
        cible = self.r/"extrait"
        with self.assertRaisesRegex(ErreurCollab, "SHA-256"):
            corpus_verifie(archive, "0"*64, cible)
        self.assertFalse(cible.exists())
        self.assertEqual(corpus_verifie(archive, empreinte_fichier(archive), cible), cible/"corpus")

    def test_plages(self):
        params = dict(projet="test", recette="a/b::text=1", seuil=30, plages={"0":[10,20]})
        self.projet.ajouter_tache("fabrique_corpus", params)
        for limites in ([15,21], [0,11], [-1,0], [20,20]):
            with self.assertRaises(ErreurCollab):
                self.projet.ajouter_tache("fabrique_corpus", params | {"plages":{"0":limites}})
        self.projet.ajouter_tache("fabrique_corpus", params | {"plages":{"0":[20,30]}})

    def test_lecture_bornee_et_reprise(self):
        base = self.r/"fabrique"
        recette = "a/b:part:text=1, c/d:part:text=1"
        c = Projet(nom="test", mode="express", recette=recette, seuil=30, filtre=False)
        flux = Flux({"texte": f"Ligne {i} " + "un exemple de phrase. "*15} for i in range(90))
        flux[38] = flux[35]
        flux[39] = {"texte":""}
        params = dict(projet=c.nom, recette=recette, seuil=30, plages={"1":[5,40]})
        with patch("collaboratif.fabrique_racine", return_value=base), patch(
                "donnees.flux_huggingface", return_value=flux) as ouvrir:
            construire(c,lambda:False,lambda etat:None,base,plages={"1":[0,5]})
            tid = self.projet.ajouter_tache("fabrique_corpus", params)
            lot = importer_kit(self.projet.exporter_kit(tid), self.r)
            dossier = self.r/"lots"/tid
            ouvrir.reset_mock()
            for _ in range(2):
                executer_lot(dossier,lot,{"gpu":"cpu"},{},{})
            ouvrir.assert_called_once_with("c/d","part","train","text")
            archive = construire_contribution(lot,dossier,"alice",self.r/"retour.tar.gz")
            self.projet.soumettre(archive)
            self.assertEqual(self.projet.integrer()["fabrique"], [tid])
            with closing(sqlite3.connect(base/"annotations/test.sqlite")) as db:
                self.assertEqual(db.execute("SELECT rang FROM positions WHERE src=1").fetchone(),(40,))
                self.assertEqual(db.execute("SELECT count(*) FROM docs").fetchone(),(38,))
            bilan = json.loads(next((base/"pret/test").glob("*/bilan.json")).read_text())
            self.assertEqual(bilan["parametres"]["seuil"],30)
            with tarfile.open(archive) as tar:
                tar.extractall(self.r/"recue",filter="data")
            with closing(sqlite3.connect(self.r/"recue/contribution/test.sqlite")) as db:
                self.assertEqual(db.execute("SELECT * FROM positions").fetchall(),[(1,40)])
                self.assertEqual(db.execute("SELECT min(rang),max(rang),count(*) FROM docs").fetchone(),(6,38,33))
                db.execute("UPDATE docs SET rang=41")
                with self.assertRaises(ErreurCollab):
                    _verifier_plages(db, params["plages"])

    def test_retour_dans_le_desordre(self):
        from delegation import fusionner_bases
        from test_collaboratif import fabrique_factice
        base = fabrique_factice(self.r/"local")
        for a,b,attendu in ((10,20,2), (2,10,20)):
            retour = fabrique_factice(self.r/str(a))/"annotations/pilote.sqlite"
            with closing(sqlite3.connect(retour)) as db, db:
                db.execute("DELETE FROM docs")
                db.execute("UPDATE positions SET rang=?", (b,))
                db.execute("CREATE TABLE delegation_plage(src INT, debut INT, decalage INT)")
                db.execute("INSERT INTO delegation_plage VALUES(0,?,0)", (a,))
            fusionner_bases("pilote", retour, exporter=False, base=base)
            with closing(sqlite3.connect(base/"annotations/pilote.sqlite")) as db:
                self.assertEqual(db.execute("SELECT max(rang) FROM positions").fetchone()[0], attendu)

    def test_rapport_absent(self):
        with self.assertRaisesRegex(ErreurCollab, "évaluation"):
            construire_contribution({"type":"evaluation"},self.r,"alice",self.r/"incomplet.tar.gz")
