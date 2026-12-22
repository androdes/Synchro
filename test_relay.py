"""Deux participants simulés, kits et moteur réels sur CPU."""
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

from collaboratif import ProjetCollab, importer_kit, construire_contribution, ErreurCollab
from execution_collab import executer_lot
import relay


class Rotation(unittest.TestCase):
    def test_tour(self):
        for precision in ("bf16","int4"):
            with self.subTest(precision=precision), tempfile.TemporaryDirectory() as tmp:
                self.tour(Path(tmp),precision)

    def tour(self,d,precision):
        env = dict(os.environ,OMP_NUM_THREADS="2")
        with tarfile.open(d/"corpus.tar.gz","w:gz") as tar:
            for nom in ("train.txt","validation.txt"):
                (d/nom).write_text("Il était une fois une petite ville au bord de la mer. Bonjour !\n"*500)
                tar.add(d/nom,arcname=nom)
        subprocess.run([sys.executable,"app.py","entrainer","--data",str(d),"--device","cpu",
            "--stockage","ram","--etages","2","--layers","2","--width","64","--experts","4",
            "--batch-size","1","--context","64","--vocab-size","512","--steps","2","--refresh","1",
            "--profondeur","0","--placement-global","pagine","--modes","avec","--train-tokenizer",
            "--precision-experts",precision,"--out",str(d/"base")],check=True,env=env)
        p = ProjetCollab.creer(d/"projet","test","",d/"base")
        r = relay.ouvrir(p,{"machines":"alice,bob","archive":str(d/"corpus.tar.gz"),"pas":2,"batch":1,"global":2})
        self.assertEqual(r["positions"],384)
        self.assertNotIn(str(d),str(p.tableau()))
        with self.assertRaises(ErreurCollab):
            relay.consolider(p,1,"cpu",{},env)
        with self.assertRaises(ErreurCollab):
            p.reserver("t001","bob","cpu")
        relay.remplacer(p,1,"t001","eve")
        for t in p.taches():
            nom,tid = t["params"]["machine"],t["id"]
            p.reserver(tid,nom,"cpu",cle="test")
            with self.assertRaises(ErreurCollab):
                relay.remplacer(p,1,tid,"eve")
            lot = importer_kit(p.exporter_kit(tid),d)
            try:
                resultat = executer_lot(d/"lots"/tid,lot,{}, {},env)
            except Exception:
                print((d/"lots"/tid/"execution.log").read_text()[-1200:])
                raise
            fichier = construire_contribution(lot,resultat["run"],nom,d/f"{tid}.tar.gz")
            p.soumettre(fichier,cle="test")
        try:
            fin = relay.consolider(p,1,"cpu",{},env,d)
        except Exception:
            for f in (d/"projet"/"fusion").rglob("execution.log"):
                print(f.read_text()[-1200:])
            raise
        self.assertEqual(fin["pas"],4)
        self.assertEqual(Path(fin["sortie"]).parent,d)
        self.assertEqual(p.tableau()["identite"]["relay"]["mesures"]["step"],4)
        self.assertEqual(relay.ouvrir(p,{"tour":1})["affectations"],["bob","alice"])
        q = ProjetCollab(d/"projet")
        self.assertEqual(q.manifeste["base"],fin["sortie"])
        self.assertEqual(q.taches()[0]["id"],"t003")
        with self.assertRaises(ErreurCollab):
            relay.ouvrir(q,{"tour":1})
