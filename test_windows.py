"""Portable smoke tests, also run on native Windows."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.request import urlopen

from config import memoire_disponible
from controleur_run import enregistrer_token_hf
from sauvegarde import ecrire_atomique, metadata


class Studio(unittest.TestCase):
    def test_files(self):
        self.assertGreater(memoire_disponible()["libre"], 0)
        with tempfile.TemporaryDirectory(prefix="Essai été ") as tmp:
            d = Path(tmp)
            with patch("controleur_run.chemin_token_hf", return_value=d / "token"):
                enregistrer_token_hf("one")
                enregistrer_token_hf("two")
                self.assertEqual((d / "token").read_text(), "two")
            import torch
            ecrire_atomique(d / "avec.pt", {"x": torch.ones(8)})
            first = metadata(d, "avec")
            ecrire_atomique(d / "avec.pt", {"x": torch.zeros(8)})
            self.assertEqual(first["x"].sum().item(), 8)
            self.assertEqual(metadata(d, "avec")["x"].sum().item(), 0)

    def test_stop_resume(self):
        from controleur_run import ControleurRun
        with tempfile.TemporaryDirectory(prefix="Données été ") as tmp:
            d = Path(tmp)
            for name in ("train", "validation"):
                (d / (name + ".txt")).write_text("Bonjour le monde. Le soleil brille sur la rivière. " * 100, encoding="utf-8")
            out = d / "Modèle test"
            out.mkdir()
            cmd = [sys.executable, "app.py", "entrainer", "--device", "cpu",
                   "--data", str(d), "--out", str(out), "--modes", "avec", "--width", "64",
                   "--layers", "2", "--etages", "2", "--experts", "0", "--top-k", "1",
                   "--context", "64", "--batch-size", "2", "--vocab-size", "512", "--refresh", "2"]
            control = ControleurRun()
            control.demarrer(lambda: (cmd + ["--train-tokenizer", "--steps", "10000", "--report", "20"], out))
            child = control._run["process"]
            try:
                for _ in range(600):
                    state = control.etat()
                    self.assertIsNone(state["code"], state["contenu"][-1200:])
                    if state["nb_saves"]:
                        break
                    time.sleep(.1)
                else:
                    self.fail(state["contenu"][-1200:])
                self.assertTrue(control.arreter())
                self.assertEqual(child.wait(timeout=60), 0, control.etat()["contenu"][-1200:])
                self.assertIn("ARRET", control.etat()["contenu"])
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
            first = metadata(out, "avec")["step"]
            self.assertTrue(0 < first < 10000)
            subprocess.run(cmd + ["--resume", str(out), "--steps", "2"], check=True, timeout=90)
            self.assertEqual(metadata(out, "avec")["step"], first + 2)
            self.assertFalse((out / "meilleur.pt").exists())

    def test_studio(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        child = subprocess.Popen([sys.executable, "app.py", "studio", "--port", str(port)],
                                 env=dict(os.environ, PYTHONUTF8="1", CUDA_VISIBLE_DEVICES=""))
        try:
            url = f"http://127.0.0.1:{port}"
            for _ in range(120):
                self.assertIsNone(child.poll())
                try:
                    with urlopen(url, timeout=3) as r:
                        self.assertIn(b"Studio", r.read())
                    break
                except OSError:
                    time.sleep(.25)
            else:
                self.fail("Studio startup timed out")
            with urlopen(url + "/api/presets", timeout=15) as r:
                self.assertIn("sft", json.load(r))
        finally:
            child.terminate()
            child.wait(timeout=15)
