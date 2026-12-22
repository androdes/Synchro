"""Deux participants simulés, kits et moteur réels sur CPU."""
import os
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
import threading
from unittest.mock import patch

from collaboratif import ProjetCollab, importer_kit, construire_contribution, ErreurCollab
from execution_collab import executer_lot
import relay


class Rotation(unittest.TestCase):
    def test_tour(self):
        for precision in ("bf16","int4"):
            with self.subTest(precision=precision), tempfile.TemporaryDirectory() as tmp:
                self.tour(Path(tmp),precision)

    def test_solo(self):
        for precision in ("int4","bf16"):
            with self.subTest(precision=precision), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                self.tour(d,precision,solo=True)

    def test_plan_multi(self):
        from test_collaboratif import base_factice
        with tempfile.TemporaryDirectory() as tmp, patch("torch.cuda.device_count",return_value=2):
            base=base_factice(Path(tmp)/"base")
            opt=dict(mode="multi",device="cuda:0",cartes=["cuda:0","cuda:1"],batch=1,pas=4,tours=2)
            opt["global"]=1
            r=relay.plan(base,opt)
            self.assertEqual(r["suivant"],relay.plan(base,opt,2)["affectations"])
            self.assertEqual(r["octets_reseau"],0)
            self.assertEqual(r["vagues"],1)
            with self.assertRaises(ErreurCollab):
                relay.plan(base,dict(opt,cartes=["cuda:0","cuda:0"]))

    def test_files_multi(self):
        from test_collaboratif import base_factice
        with tempfile.TemporaryDirectory() as tmp, patch("torch.cuda.device_count",return_value=2):
            d=Path(tmp)
            for name in ("train.txt","validation.txt"):
                (d/name).write_text("Bonjour")
            p=ProjetCollab.creer(d/"projet","test","",base_factice(d/"base"))
            relay.ouvrir(p,dict(mode="multi",device="cuda:0",cartes=["cuda:0","cuda:1"],
                               batch=1,pas=4,tours=2,archive=tmp,**{"global":1}))
            with p._conn() as db:
                r=relay.lire(db)
            barriere=threading.Barrier(2,timeout=10)
            def simuler(cmd,dossier,env,job):
                etage=int(cmd[cmd.index("--branche-int4")+1])
                self.assertEqual(cmd[cmd.index("--device")+1],f"cuda:{etage}")
                barriere.wait()
                sortie=Path(cmd[cmd.index("--out")+1])
                sortie.mkdir()
                (sortie/"hierarchie.json").write_text(json.dumps(dict(generation=0,step=14,branche=dict(etage=etage))))
            with patch("relay._processus",side_effect=simuler) as moteur:
                for _ in range(2):
                    relay.entrainer_locaux(p,r,{"calculs":{}},{},threading.Event())
                self.assertEqual(moteur.call_count,2)
            self.assertTrue(all(t["statut"]=="terminee" for t in p.taches()))

    def tour(self,d,precision,solo=False):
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
        if solo:
            relay.ouvrir(p,{"mode":"solo","tours":2,"archive":str(d),"pas":1,"batch":1,"global":1})
            with self.assertRaises(ErreurCollab):
                p.reserver("t001","cpu","cpu")
            job={}
            fin=relay.piloter(p,job,env,d,threading.Event())
            self.assertEqual(job["phase"],"fin")
            self.assertEqual(relay.manifeste(Path(fin))["step"],4)
            self.assertEqual(p.tableau()["identite"]["relay"]["ordre"],[1,0])
            self.assertFalse(list((d/"projet").rglob("*.tar.gz")))
            return
        r = relay.ouvrir(p,{"auto":True,"tours":2,"machines":"alice,bob","archive":str(d/"corpus.tar.gz"),"pas":2,"batch":1,"global":2})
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
            job={}
            stop=threading.Event()
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=1) as pool:
                travail=pool.submit(relay.piloter,p,job,env,d,stop)
                try:
                    for _ in range(1200):
                        if job.get("phase")=="attente" or travail.done():
                            break
                        stop.wait(.1)
                finally:
                    stop.set()
                travail.result()
            self.assertEqual(job["phase"],"pause")
            self.assertEqual(job["tour"],2)
            with p._conn() as db:
                premier=json.loads(db.execute("SELECT valeur FROM meta WHERE cle='tour_1'").fetchone()[0])
            fin=dict(sortie=premier["sortie"],pas=premier["mesures"]["step"])
        except Exception:
            for f in (d/"projet"/"fusion").rglob("execution.log"):
                print(f.read_text()[-1200:])
            raise
        self.assertEqual(fin["pas"],4)
        self.assertEqual(Path(fin["sortie"]).parent,d)
        self.assertEqual(premier["mesures"]["step"],4)
        self.assertEqual(p.tableau()["identite"]["relay"]["affectations"],["bob","alice"])
        q = ProjetCollab(d/"projet")
        self.assertEqual(q.manifeste["base"],fin["sortie"])
        self.assertEqual(q.taches()[0]["id"],"t003")
        with self.assertRaises(ErreurCollab):
            relay.ouvrir(q,{"tour":1})
