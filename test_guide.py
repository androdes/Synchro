from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from studio import creer_studio


class Guide(unittest.TestCase):
    def test_sonde_isolee(self):
        with TemporaryDirectory() as dossier, TestClient(creer_studio(Path(dossier))) as client:
            c = dict(
                device="cpu",
                width=32,
                layers=2,
                etages=2,
                experts=2,
                batch=1,
                contexte=64,
                vocab=256,
                attention_config=dict(kv_heads=2, fenetres=[16], distantes=[0, 1], page=8),
            )
            resultat = client.post("/api/guide/sonde", json=c)
            self.assertEqual(resultat.status_code, 200, resultat.text)
            self.assertGreater(resultat.json()["debit"], 0)
            self.assertGreater(resultat.json()["params"], 0)
            self.assertFalse(list(Path(dossier).rglob("*.pt")))

    def test_guide_limites(self):
        with TemporaryDirectory() as dossier, TestClient(creer_studio(Path(dossier))) as client:
            for c in (
                {"contexte": 8192},
                {"mode": "resume"},
                {"compile": True},
                {"workers": "localhost"},
                {"attention_config": {"kv_heads": 3}},
                {"kernels": {"mode": "inconnu"}},
            ):
                response = client.post("/api/guide/sonde", json={"device": "cpu", **c})
                self.assertEqual(response.status_code, 400, response.text)
            self.assertEqual(
                client.post(
                    "/api/guide/sonde?rappel=true", json={"base": "/absent", "device": "cpu"}
                ).status_code,
                404,
            )
