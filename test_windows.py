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
