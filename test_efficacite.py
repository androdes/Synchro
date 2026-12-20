import unittest
from types import SimpleNamespace

import torch

from atelier_corpus import selection
from config import PAD
from efficacite import Options, Strategie, verifier


class Efficacite(unittest.TestCase):
    def test_selection(self):
        opt = dict(pedagogie="recit", proches=True, seuil=45)
        texte = "Puis elle attend. Alors il arrive. Enfin ils rentrent. " + " ".join(map(str, range(100)))
        motif, score, signature = selection(texte, opt, [])
        self.assertIsNone(motif)
        self.assertGreaterEqual(score, 45)
        self.assertEqual(selection(texte + " Fin.", opt, [(1, signature)])[0], "quasi-doublon")
        self.assertEqual(selection("Très court", opt, [])[0], "score")
        self.assertEqual(selection(texte, {}, [(1, signature)]), (None, None, []))

    def test_plateau_reprise_et_degel(self):
        args = SimpleNamespace(etages=3, efficacite=dict(ciblage="auto", patience=2))
        s = Strategie(args, None)
        s.mesure([3, 2, 1], 1)
        s.mesure([3, 2, 1], 2)
        s = Strategie(args, None, 2, s.bilan())
        s.mesure([3, 2, 1], 2)
        self.assertEqual(s.gel, 0)
        s.mesure([3, 2, 1], 3)
        self.assertEqual(s.gel, 1)
        s.mesure([3, 2, 1.1], 4)
        self.assertEqual(s.gel, 0)

    def test_distillation_positions_utiles(self):
        s = Strategie(SimpleNamespace(etages=1, efficacite=dict(frequence=2)), None)
        s.prof = True
        s.cibles = lambda x, indices: torch.tensor([[2., 0.]])[indices]
        m = SimpleNamespace(nb_etages=1, projeter_vocab=lambda i, h: h)
        h = torch.zeros(1, 2, 2, requires_grad=True)
        args = (h.sum()*0, m, h, None, torch.tensor([[1, PAD]]))
        s.corriger(*args, 1).backward()
        self.assertLess(h.grad[0, 0, 0], 0.)
        self.assertEqual(h.grad[0, 1].abs().sum(), 0.)
        self.assertIs(s.corriger(*args, 2), args[0])
        self.assertEqual(s.positions, 1)

    def test_garde_fous(self):
        for o in (Options(machines=2), Options(ciblage="manuel", gel=2)):
            with self.assertRaises(ValueError):
                verifier(o, batch=3, etages=2, global_actif=True,
                         atelier={"packing": True}, incompatible=False)
