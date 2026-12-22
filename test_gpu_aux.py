"""Routage sans initialisation de CUDA."""
import unittest
from studio import cible_auxiliaire, Entrainement


class TestAuxiliaire(unittest.TestCase):
    def test_isolation(self):
        gpu = [dict(index=0, libre=10<<30), dict(index=1, libre=3<<30)]
        self.assertEqual(cible_auxiliaire(gpu, "cuda:0"), "cuda:1")
        self.assertEqual(cible_auxiliaire(gpu, "cuda:1"), "cuda:0")
        self.assertEqual(cible_auxiliaire(gpu, "cuda", "cuda:0"), "cpu")
        self.assertEqual(cible_auxiliaire(gpu, "cuda:0", "cpu"), "cpu")
        self.assertEqual(cible_auxiliaire(gpu[:1], "cuda:0"), "cpu")
        gpu[1]["utilisation"] = 96
        self.assertEqual(cible_auxiliaire(gpu, "cuda:0"), "cpu")
        self.assertEqual(cible_auxiliaire(gpu, "cuda:0", "cuda:1"), "cuda:1")
        gpu[1]["libre"] = 512<<20
        self.assertEqual(cible_auxiliaire(gpu, "cuda:0"), "cpu")

    def test_perte_auxiliaire_distincte(self):
        c = Entrainement(gpu_aux="cuda:1", auxiliaire=.25)
        self.assertEqual(c.auxiliaire, .25)
        self.assertEqual(c.gpu_aux, "cuda:1")
