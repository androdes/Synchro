"""Contrôles CPU du vote, de l'isolation des gradients et du cache causal."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from collectif import (
    Decision,
    ajuster,
    cible,
    enregistrer,
    lire,
    melanger,
    observer,
    revision,
)
from modele import Modele
from modeling_syncro import SortieAdaptative, iterer_jetons


class TestCollectif(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = Modele(40, 64, width=16, layers=3, etages=3).eval()
        self.x = torch.randint(4, 40, (20, 33))
        self.options = dict(mode="vote", memoire=True, k=8, seuil=0)

    def test_vote_et_masse(self):
        ids = torch.tensor([[[4, 5], [5, 4]]])
        v = torch.tensor([[[0.7, 0.1], [0.6, 0.2]]])
        w = torch.tensor([[0.8, 0.2]])
        full = torch.zeros(1, 2, 8)
        full[:, :, 6] = 0.2
        p = melanger(ids, v, w, full)
        self.assertAlmostEqual(p[0, 6].item(), 0.2)
        self.assertEqual(p.argmax().item(), 4)
        torch.testing.assert_close(p.sum(), torch.tensor(1.0))
        for t in (4, 5, 6):
            torch.testing.assert_close(
                (cible(ids, v, torch.tensor([t]), full[:, :, t]) * w).sum(1), p[:, t]
            )

    def test_gagnant_hors_listes(self):
        full = torch.zeros(1, 2, 8)
        full[0, 0, 4:] = torch.tensor([0.45, 0.05, 0.4, 0.1])
        full[0, 1, 4:] = torch.tensor([0.05, 0.45, 0.4, 0.1])
        v, ids = full.topk(1)
        p = melanger(ids, v, torch.tensor([[0.5, 0.5]]), full)
        torch.testing.assert_close(p, full.mean(1))
        self.assertEqual(p.argmax().item(), 6)

    def test_calibration_et_validation(self):
        avant = {k: v.clone() for k, v in self.model.state_dict().items()}
        obs = observer(
            self.model, [(x[:-1], x[1:]) for x in self.x], 8, True, lambda _: None
        )
        a, b, e, y = (torch.cat(t) for t in zip(*obs))
        res = ajuster(a, b, e, y, obs, 512)
        y[512:] = 4
        autre = ajuster(a, b, e, y, obs, 512)
        self.assertEqual(res["params"], autre["params"])
        self.assertEqual(res["gains"], autre["gains"])
        self.assertEqual(res["bilan"]["validation"], 128)
        for k, v in self.model.state_dict().items():
            torch.testing.assert_close(v, avant[k])
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        with TemporaryDirectory() as d:
            f = Path(d) / "avec.pt"
            f.touch()
            enregistrer(f, revision(f), res)
            self.assertTrue(lire(f))
            f.write_bytes(b"nouveau")
            self.assertIsNone(lire(f))

    @torch.inference_mode()
    def test_rattrapage(self):
        donnees = dict(
            etages=3,
            k=8,
            memoire=True,
            params=[[[0.0] * 7], [0.0], [[0.0]], [0.0]],
            gains={"2": [0.0] * 5},
        )
        decision = Decision(self.model, dict(self.options, mode="adaptatif"), donnees)
        moteur = SortieAdaptative(self.model, 0, [0, 1, 2], collectif=decision)
        x = self.x[:1, :8]
        self.assertEqual(moteur.projeter(x[:, :7])[1], 1)
        decision.seuil = -0.1
        scores, i = moteur.projeter(x[:, 7:])
        self.assertEqual(i, 2)
        ref = SortieAdaptative(
            self.model, 0, [0, 1, 2], collectif=Decision(self.model, self.options)
        )
        torch.testing.assert_close(scores, ref.projeter(x)[0], atol=2e-5, rtol=2e-5)

    def test_vote_dernier(self):
        options = dict(self.options, memoire=False, poids=[0, 0, 1])
        d = Decision(self.model, options)
        entree = (self.model, [4, 5], 4, 0, 19)
        attendu = list(iterer_jetons(*entree))
        self.assertEqual(list(iterer_jetons(*entree, collectif=d)), attendu)
        self.assertEqual(len(d.bilan()["trace"]), len(attendu))

    def test_attention_croisee_et_temoin(self):
        from collectif import ajuster_contexte, reclasser

        blocs = [(x[:-1], x[1:]) for x in self.x]
        etats = []
        obs = observer(self.model, blocs, 8, True, lambda _: None, etats)
        ids, v, e, y = (torch.cat(t) for t in zip(*obs))
        data = ajuster(ids, v, e, y, obs, 512)
        data.update(k=8, memoire=True)
        temoin = data["bilan"]["arbitre"]
        table = self.model.token.weight.detach()
        h = torch.cat(etats)
        ajuster_contexte(data, obs, etats, table, 512, 16, lambda _: None)
        self.assertEqual(data["bilan"]["arbitre"], temoin)
        self.assertEqual(data["bilan"]["parametres_attention"], 3 * 16 * 16)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        p = [torch.tensor(t) for t in data["attention"]]
        scores = reclasser(ids, v, h, table, p)
        torch.testing.assert_close(scores.sum(-1), v.sum(-1))
        self.assertTrue(torch.isfinite(scores).all())
        decision = Decision(self.model, dict(self.options, mode="contextuel"), data)
        list(iterer_jetons(self.model, [4, 5], 4, 0, 19, collectif=decision))
        self.assertIn("statistique", decision.bilan()["trace"][0])
        for _, _, _, cible_bloc in obs[16:]:
            cible_bloc.fill_(4)
        copie = dict(data, bilan={})
        ajuster_contexte(copie, obs, [h], table, 512, 16, lambda _: None)
        self.assertEqual(data["attention"], copie["attention"])

    def test_continu_reprise_et_isolation(self):
        from arbitre_continu import Continu

        o = dict(k=8, dimension=16, positions=32, continu=True)
        a = Continu(o, 16, "cpu")

        def pas(j):
            x = self.x[:3, :-1]
            h = ctx = self.model.entree(x)
            for i in range(3):
                h = self.model.executer_etage(i, h, ctx)
                j.prendre(self.model, 0, i, h, self.x[:3, 1:])
            j.apprendre(self.model, 0)

        pas(a)
        etat = a.etat()
        b = Continu(o, 16, "cpu", etat)
        self.assertEqual(b.bilan()["positions"], 32)
        pas(a)
        pas(b)
        for t, u in zip(a.attention + a.params, b.attention + b.params, strict=True):
            torch.testing.assert_close(t, u)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertEqual(b.bilan()["positions"], 64)
        self.assertEqual(b.bilan()["mises_a_jour"], 2)
