from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import time

from fastapi.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers
from studio import creer_studio

import torch

import controleur_sortie as cs
from modele import Modele
from modeling_syncro import iterer_jetons


class TestControleur(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.model = Modele(vocab=48, contexte=32, width=16, layers=4, etages=4, experts=0).eval()
        self.ids = torch.randint(4, 48, (640,)).tolist()

    def test_apprentissage_et_revision(self):
        ancien = {k: v.clone() for k, v in self.model.state_dict().items()}
        resultat = cs.entrainer(self.model, self.ids)
        bilan = resultat["bilan"]
        self.assertEqual(bilan["validation"], 128)
        self.assertEqual(sum(bilan["sorties"]), 128)
        autre = cs.entrainer(self.model, self.ids[:512] + [4]*128)
        self.assertEqual(resultat["profils"], autre["profils"])
        for k, v in self.model.state_dict().items():
            torch.testing.assert_close(v, ancien[k])
        with TemporaryDirectory() as d:
            ckpt = Path(d) / "modele.pt"
            ckpt.touch()
            revision = ckpt.stat().st_mtime_ns
            cs.enregistrer(ckpt, revision, resultat)
            self.assertIsNone(cs.lire(ckpt, revision + 1))
            lu = cs.lire(ckpt, revision)
            self.assertEqual(lu["profils"], resultat["profils"])
            self.assertEqual(lu["bilan"], bilan)
            ctrl = cs.ControleurSortie(lu["profils"], "cpu")
            stats = {}
            tokens = list(iterer_jetons(self.model, self.ids[:5], 5, 0, 3, controleur=ctrl, stats=stats))
            self.assertEqual(sum(stats["sorties"]), len(tokens))

    def test_decisions(self):
        for biais, attendu in [([9, -9], 1), ([-9, 9], 2), ([-9, -9], 3)]:
            profils = [[[0.]*4, [1.]*4, [0.]*4+[float(b)]] for b in biais]
            stats = {}
            list(iterer_jetons(self.model, self.ids[:4], 1, 0, 3,
                               controleur=cs.ControleurSortie(profils, "cpu"), stats=stats))
            self.assertEqual(stats["sorties"][attendu], 1)

    def test_corpus_court(self):
        with self.assertRaises(ValueError):
            cs.entrainer(self.model, self.ids[:511])

    def test_api(self):
        tokenizer = Tokenizer(models.WordLevel({"test": 4, "texte": 5}, unk_token="test"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        charge = (self.model, tokenizer, torch.device("cpu"))
        with TemporaryDirectory() as d, patch("studio.charger", return_value=charge), \
                patch("evaluation.charger", return_value=charge):
            ckpt = Path(d) / "modele.pt"
            torch.save({}, ckpt)
            with TestClient(creer_studio(Path(d))) as client:
                options = dict(modele=str(ckpt), prompt="test", brut=True, maximum=3, controleur_appris=True)
                self.assertEqual(client.post("/api/generation", json=options).status_code, 400)
                auto = dict(options, controleur_appris=False, sortie_auto=True)
                self.assertIsNone(client.post("/api/generation", json=auto).json()["sorties"])
                job = client.post("/api/controleur", json=dict(modele=str(ckpt), texte="test texte " * 320)).json()
                for _ in range(250):
                    etat = client.get("/api/jobs/" + job["id"]).json()
                    if etat["etat"] in ("Terminé", "Erreur"):
                        break
                    time.sleep(.02)
                self.assertEqual(etat["etat"], "Terminé", etat)
                bilan = client.get("/api/controleur", params={"modele":str(ckpt)}).json()["bilan"]
                self.assertEqual(bilan, etat["resultat"])
                resultat = client.post("/api/generation", json=options)
                self.assertEqual(resultat.status_code, 200, resultat.text)
                self.assertGreater(sum(resultat.json()["sorties"]), 0)
                self.assertGreater(sum(client.post("/api/generation", json=auto).json()["sorties"]), 0)

    def test_sonde_automatique(self):
        x = torch.tensor(self.ids[:64]).view(2, 32)
        y = x.roll(-1, 1)
        y[:, :5] = 0
        lots = [(x, y, None), (x.flip(0), y.flip(0), None)]
        observations = cs.sonder(self.model, lots, torch.device("cpu"), 1)
        resultat = cs.calibrer(observations, 100, 4)
        b = resultat["bilan"]
        self.assertEqual((b["apprentissage"], b["validation"]), (54, 54))
        self.assertEqual(sum(b["sorties"]), 54)
        self.assertTrue(b["automatique"])
        with torch.no_grad():
            logits = self.model(x)
            ref = torch.nn.functional.cross_entropy(logits[y != 0], y[y != 0], reduction="sum")
        self.assertAlmostEqual(b["bpb_complet"], float(ref / torch.log(torch.tensor(2.))) / 100, places=5)
        self.assertAlmostEqual(b["delta_bpb"], b["bpb_adaptatif"] - b["bpb_complet"])
        autre = cs.calibrer([observations[0], list(reversed(observations[1]))], 100, 4)
        self.assertEqual(resultat["profils"], autre["profils"])
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_controleur_integre(self):
        with TemporaryDirectory() as d:
            ckpt = Path(d) / "modele.pt"
            auto = cs.entrainer(self.model, self.ids)
            auto["bilan"]["automatique"] = True
            torch.save({"controleur_sortie": auto}, ckpt)
            with TestClient(creer_studio(Path(d))) as client:
                def bilan():
                    return client.get("/api/controleur", params={"modele":str(ckpt)}).json()["bilan"]
                self.assertEqual(bilan(), auto["bilan"])
                manuel = cs.entrainer(self.model, self.ids[:512])
                cs.enregistrer(ckpt, ckpt.stat().st_mtime_ns, manuel)
                self.assertEqual(bilan(), manuel["bilan"])
                torch.save({"controleur_sortie": auto}, ckpt)
                self.assertEqual(bilan(), auto["bilan"])

    def test_sonde_phase_finale(self):
        self.model.preparer_phase(3)
        self.model.etages[2].float()  # voisin après consolidation
        x = torch.tensor(self.ids[:32]).view(1, 32)
        observations = cs.sonder(self.model, [(x, x, None)]*2, torch.device("cpu"), 1, decharger=True)
        self.assertEqual(cs.calibrer(observations, 80, 4)["bilan"]["validation"], 32)

    def test_sonde_workers(self):
        from types import SimpleNamespace
        from worker import Worker
        from transport_etages import encoder, decoder
        workers = []
        for i in range(1, 4):
            w = Worker(SimpleNamespace(device="cpu", etage=i, suivant=None, adam8bit=False,
                                       gradient_checkpointing=False))
            w.initialiser(dict(etage=i, width=16, experts=0, top_k=1, layers=1, direct=True,
                               suivant=i+1 if i < 3 else None, step=1, run="test"))
            workers.append(w)
        def appeler(numero, action, p):
            return decoder(encoder(workers[numero-1].valider(decoder(encoder(p)))))
        maitre = Modele(vocab=48, contexte=32, width=16, layers=4, etages=4, premier_seul=True)
        x = torch.tensor(self.ids[:32]).view(1, 32)
        with patch("worker.appeler", side_effect=appeler):
            observations = cs.sonder(maitre, [(x, x, None)]*2, torch.device("cpu"), 1, workers[0])
        self.assertTrue(all(w.vocab_validation is None for w in workers))
        self.assertEqual(cs.calibrer(observations, 80, 4)["bilan"]["validation"], 32)
