import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from controleur_run import chemin_token_hf, environnement_run
from studio import creer_studio


class TestTokenHF(unittest.TestCase):
    def test_acces(self):
        with TemporaryDirectory() as dossier, patch.dict(os.environ, XDG_CONFIG_HOME=dossier, HF_TOKEN="initial"):
            direct = Path(dossier) / "direct"
            url = "/api/hf/token"
            with TestClient(creer_studio(Path(dossier) / "essais", distant=True)) as client:
                self.assertFalse(client.get(url).json()["enregistre"])
                for token in ("hf_test123456789", "hf_remplacement123"):
                    reponse = client.post(url, json={"token": token})
                    self.assertTrue(reponse.json()["enregistre"])
                    self.assertNotIn(token, reponse.text + client.get(url).text)
                    self.assertEqual(chemin_token_hf().stat().st_mode & 0o777, 0o600)
                    self.assertEqual(environnement_run(direct)["HF_TOKEN"], token)
                    self.assertEqual(os.environ["HF_TOKEN"], "initial")
                erreur = client.post(url, json={"token": "secretincorrect"})
                self.assertEqual(erreur.status_code, 400)
                self.assertNotIn("secretincorrect", erreur.text)
                self.assertEqual(client.post(url, json={"supprimer": True}, headers={"Origin": "https://example.org"}).status_code, 403)
                self.assertTrue(client.get(url).json()["enregistre"])
                self.assertFalse(client.post(url, json={"supprimer": True}).json()["enregistre"])
                self.assertEqual(environnement_run(direct)["HF_TOKEN"], "initial")
