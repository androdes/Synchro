import math
import tempfile
import unittest

import torch

from gradients import groupes, objectif
from hierarchie import Atelier
from test_hierarchie import configuration


class TestGradient(unittest.TestCase):
    def test_groupes(self):
        self.assertEqual(groupes(4, 2, True, 1), [(0,), (1, 2), (3,)])
        for n in range(1, 9):
            for d in range(9):
                for i in range(8):
                    g = groupes(n, d, True, i)
                    self.assertEqual(sum(g, ()), tuple(range(n)))
                    self.assertLessEqual(max(map(len, g)), d or n)

    def test_pertes(self):
        x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        for poids in (0.0, 0.5, 1.0):
            p = objectif(list(x), list(torch.zeros(3)), poids)
            torch.testing.assert_close(
                torch.autograd.grad(p, x)[0],
                torch.tensor([poids, poids, 1.0]) / (1 + 2 * poids),
            )

    def test_int4_reprise(self):
        lots = [(torch.arange(4, 20)[None], torch.arange(5, 21)[None])]
        for profondeur in (0, 2):
            c = configuration(layers=4, etages=4, profondeur=profondeur, rotation=True)
            with tempfile.TemporaryDirectory() as d:
                a = Atelier(c, d)
                a.verifier()
                for i in range(2):
                    s = a.paquet(lots)
                    self.assertEqual(
                        s["gradient"]["groupes"], groupes(4, profondeur, True, i)
                    )
                    mesures = {j: v for j, v in enumerate(s["pertes_etages"]) if v is not None}
                    self.assertEqual(list(mesures), [g[-1] for g in s["gradient"]["groupes"]])
                    self.assertTrue(torch.isfinite(torch.tensor(list(mesures.values()))).all())
                    a = Atelier(c, d)
                    self.assertEqual(a.pas, i + 1)

    def test_decision_globale(self):
        from gradient_pagine import choisir
        self.assertEqual(choisir("auto", 9, 9, 8, 8)[0], "resident")
        self.assertEqual(choisir("auto", 10, 9, 8, 8)[0], "pagine")
        self.assertEqual(choisir("auto", 9, 9, 9, 8)[0], "pagine")
        self.assertEqual(choisir("resident", 10, 9, 9, 8)[0], "resident")

    def test_global_pagine(self):
        from pathlib import Path
        from hierarchie import lire
        lots = [(torch.arange(4, 20)[None], torch.arange(5, 21)[None])] * 2
        for stockage, poids in (("ram", 0.), ("disque", .25)):
            with self.subTest(stockage=stockage), tempfile.TemporaryDirectory() as d:
                c = configuration(layers=3, etages=3, stockage=stockage, profondeur=0,
                                  auxiliaire=poids, refresh=2)
                ref = Atelier(dict(c, placement_global="resident"), Path(d)/"ref")
                pages = Atelier(dict(c, placement_global="pagine"), Path(d)/"pages")
                for a in (ref, pages):
                    a.temoin = lots[0]
                    a.octets_temoin = 48
                    s = a.paquet(lots)
                    self.assertEqual(len(s["charge_experts_etages"]),3)
                    for charges in s["charge_experts_etages"]:
                        self.assertAlmostEqual(sum(charges),100)
                    self.assertAlmostEqual(s["validation_bpb"],s["perte_temoin"][-1]*16/(48*math.log(2)))
                    self.assertEqual(s["entrainement_nats"],s["pertes_etages"])
                    a.sauver_ram(final=True)
                self.assertEqual(s["gradient"]["recalculs"], 4)
                self.assertEqual(len(s["perte_temoin"]), 3)
                for i in [0, 1, 2, "token"]:
                    torch.testing.assert_close(lire(pages.chemin(i)), lire(ref.chemin(i)))
                reprise = Atelier(dict(c, placement_global="resident"), pages.dossier)
                self.assertEqual(reprise.pas, 2)
                self.assertEqual(reprise.paquet(lots[:1])["gradient"]["placement"], "resident")

    def test_interruption_retour(self):
        from unittest.mock import patch
        lots = [(torch.arange(4, 20)[None], torch.arange(5, 21)[None])]
        with tempfile.TemporaryDirectory() as d:
            c = configuration(profondeur=0, placement_global="pagine", contexte_direct=False,
                              porte_contexte=False, checkpointing=False)
            a = Atelier(c, d)
            a.paquet(lots)
            source = a.chemin(0)
            avant = source.read_bytes()
            with patch("gradient_pagine.ecrire_atomique", side_effect=OSError("interruption")):
                with self.assertRaises(OSError):
                    a.paquet(lots)
            self.assertEqual(source.read_bytes(), avant)
            self.assertEqual(Atelier(c, d).pas, 1)
