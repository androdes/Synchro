"""Tests CPU des portes, de la consolidation et du rattrapage des caches."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from entrainement import entrainer_paquet_phase, plan_consolidation, pic_consolidation
from modele import Modele
from modeling_syncro import SortieAdaptative, construire_modele
from sauvegarde import charger_poids, charger_reprise


class TestSyncro(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.cfg = dict(vocab=48, contexte=32, width=16, layers=6, etages=3,
                        couches_etages=[3, 2, 1], experts=2, top_k=1, contexte_direct=True)
        self.model = Modele(**self.cfg, porte_contexte=True)
        self.x = torch.randint(4, 48, (1, 7))

    def test_migration(self):
        ancien = Modele(**self.cfg)
        charger_poids(self.model, dict(state=ancien.state_dict()))
        torch.testing.assert_close(self.model(self.x), ancien(self.x))
        self.model(self.x).square().mean().backward()
        for e in (1, 2):
            self.assertGreater(self.model.etages[e][0].porte.grad.abs().item(), 0)
        copie = construire_modele(dict(self.cfg, porte_contexte=True))
        copie.load_state_dict(self.model.state_dict(), assign=True)
        torch.testing.assert_close(copie(self.x), self.model(self.x))

    def test_reprise_optimiseur(self):
        ancien = Modele(**self.cfg)
        opt = torch.optim.AdamW(ancien.parameters())
        ancien(self.x).sum().backward()
        opt.step()
        m = self.model
        params = sorted(m.named_parameters(), key=lambda item: item[0].endswith(".porte"))
        nouveau = torch.optim.AdamW(p for _, p in params)
        with TemporaryDirectory() as dossier:
            args = SimpleNamespace(resume=Path(dossier))
            torch.save(dict(state=ancien.state_dict(), opt_state=opt.state_dict()), args.resume / "avec.pt")
            charger_reprise(args, "avec", m, nouveau)
        for nom, p in ancien.named_parameters():
            q = m.get_parameter(nom)
            if p in opt.state:
                torch.testing.assert_close(opt.state[p]["exp_avg"], nouveau.state[q]["exp_avg"])
        m(self.x).sum().backward()
        nouveau.step()

    @torch.inference_mode()
    def test_rattrapage(self):
        self.model.eval()
        sortie = SortieAdaptative(self.model, .001, [0, 1, 2])
        for fin in range(3, 8):
            sortie.seuil = 1. if fin in (5, 7) else .001
            scores, i = sortie.projeter(self.x[:, :3] if fin == 3 else self.x[:, fin-1:fin])
            self.assertEqual(i, 2 if fin in (5, 7) else 1)
            if i == 2:
                ref = self.model(self.x[:, :fin])[0, -1]
                torch.testing.assert_close(scores[3:], ref[3:], atol=1e-6, rtol=1e-5)
                for etage in sortie.caches:
                    for k, v in etage:
                        self.assertEqual(k.size(2), fin)
                        self.assertEqual(v.size(2), fin)

    @torch.inference_mode()
    def test_sortie_multicritere(self):
        self.model.eval()
        def distribution(a, b):
            return torch.tensor([[[0., 0., 0., a, b]]]).log()

        # 0,9 / 0,1 donne environ 0,469 bit. E0 et E1 doivent être d’accord.
        certain = distribution(.9, .1)
        inverse = distribution(.1, .9)
        sortie = SortieAdaptative(self.model, .85, [0, 1, 2], stabilite=True, entropie_max=.5)
        for pos, (premier, second, plafond, attendu) in enumerate([
            (certain, certain, .5, 1),
            (inverse, certain, .5, 2),
            (certain, certain, .4, 2),
            (certain, distribution(.8, .2), 1., 2),
            (inverse, inverse, .5, 1),
        ]):
            sortie.entropie_max = plafond
            with patch.object(self.model, "projeter_vocab", side_effect=[premier, second, certain]):
                _, indice = sortie.projeter(self.x[:, pos:pos+1])
                self.assertEqual(indice, attendu)
        sortie.entropie_max = 0
        scores, indice = sortie.projeter(self.x[:, 5:6])
        self.assertEqual(indice, 2)
        torch.testing.assert_close(scores[3:], self.model(self.x[:, :6])[0, -1, 3:], atol=1e-6, rtol=1e-5)

    @torch.inference_mode()
    def test_stabilite_entre_etages_consecutifs(self):
        modele = Modele(**dict(self.cfg, etages=4, couches_etages=[2, 2, 1, 1])).eval()
        sortie = SortieAdaptative(modele, .9, [0, 1, 2], stabilite=True, entropie_max=1.)
        a = torch.tensor([[[0., 0., 0., 8., 0.]]])
        b = torch.tensor([[[0., 0., 0., 0., 8.]]])
        with patch.object(modele, "projeter_vocab", side_effect=[a, b, b]):
            _, indice = sortie.projeter(self.x[:, :3])
            self.assertEqual(indice, 2)

    def test_budget_consolidation(self):
        args = SimpleNamespace(steps=10000, budget_cycle=10000, consolidation=None)
        cpu = torch.device("cpu")
        self.assertEqual(plan_consolidation(args, self.model, 0, cpu), 0)
        self.assertEqual(plan_consolidation(args, self.model, 1, cpu), 500)
        args.steps = 17
        self.assertEqual(plan_consolidation(args, self.model, 2, cpu), 17)
        args.consolidation = 0
        self.assertEqual(plan_consolidation(args, self.model, 2, cpu), 0)
        args.consolidation = 10001
        with self.assertRaises(ValueError):
            plan_consolidation(args, self.model, 2, cpu)

    @patch("torch.cuda.empty_cache")
    @patch("torch.cuda.mem_get_info")
    def test_marge_consolidation(self, memoire, _):
        args = SimpleNamespace(steps=100, budget_cycle=100, consolidation=None, width=16,
                               context=32, batch_size=4, partage=False, adam8bit=False, gradient_checkpointing=False)
        gpu = torch.device("cuda")
        pic = pic_consolidation(self.model, 1, args)
        memoire.return_value = (pic*2, pic*2)
        self.assertEqual(plan_consolidation(args, self.model, 1, gpu), 5)
        memoire.return_value = (pic, pic*2)
        self.assertEqual(plan_consolidation(args, self.model, 1, gpu), 0)
        args.consolidation = 9
        self.assertEqual(plan_consolidation(args, self.model, 1, gpu), 9)

    def test_consolidation(self):
        m = self.model
        m.preparer_phase(2)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad])
        args = SimpleNamespace(debut_consolidation=2, gradient_checkpointing=True)
        initial = [e[0].qkv.weight.clone().detach() for e in m.etages]
        lot = (self.x[:, :-1], self.x[:, 1:])
        for pas in (1, 2):
            entrainer_paquet_phase(m, [lot], 2, torch.device("cpu"), opt, args, pas, lambda _: .01)
            changements = [not torch.equal(e[0].qkv.weight, w) for e, w in zip(m.etages, initial)]
            self.assertEqual(changements, [False, pas == 2, True])
            self.assertFalse(any(p.requires_grad for p in m.etages[1].parameters()))


if __name__ == "__main__":
    unittest.main()
