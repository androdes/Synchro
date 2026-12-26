from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import torch

from hierarchie import Atelier,lire
from taux_pages import Calendrier
from test_hierarchie import configuration


class TestTaux(unittest.TestCase):
    def test_groupes(self):
        from types import SimpleNamespace
        import taux_pages
        r = SimpleNamespace(routeur=torch.nn.Linear(2,2), banque=SimpleNamespace())
        params = [r.routeur.weight,torch.nn.Parameter(torch.ones(2)),r.routeur.bias]
        opt = torch.optim.AdamW(params)
        taux_pages.separer(opt,[r])
        cal = Calendrier(dict(lr=.001,lr_lion=2.,lr_routeur=.25),0)
        taux_pages.appliquer(opt,[r],.001,cal)
        self.assertEqual([g["lr"] for g in opt.param_groups],[.001,.00025])
        self.assertEqual(r.banque.lr,.002)
        self.assertIs(opt.param_groups[0]["params"][0],params[1])
        self.assertEqual(taux_pages.etat(opt)["param_groups"][0]["params"],[0,1,2])
        self.assertEqual(len(opt.param_groups),2)

    def test_plateau(self):
        c=dict(lr=.001,lr_plan="auto",budget_phase=100,lr_patience=2,lr_chauffe=5)
        a=Calendrier(c,0)
        self.assertAlmostEqual(a.taux(1),.0002)
        self.assertAlmostEqual(a.taux(5),.001)
        for i in (6,7,8):
            a.observer(i,3.,"ref")
        self.assertEqual(a.baisses,1)
        self.assertLess(a.taux(9),.0005)
        a.bilan(8)
        b=Calendrier(c,8,vars(a))
        self.assertEqual(a.taux(9),b.taux(9))
        b.observer(9,4.,"nouveau")
        self.assertEqual(b.stagnation,0)
        self.assertEqual(b.taux(101),.00025)
        self.assertEqual(Calendrier(c,88).plan,"fixe")
        self.assertEqual(Calendrier(c,88).routeur,1.)
        self.assertEqual(Calendrier(dict(c,nouvelle_phase=True),88).taux(89),a.taux(1))

    def test_taux_par_groupe_et_reprise(self):
        x=torch.arange(4,20)[None]
        lots=[(x,x+1)]*2
        for precision in ("int4","bf16"):
            for placement in ("resident","pagine"):
                with self.subTest(precision=precision,placement=placement),TemporaryDirectory() as d:
                    c=configuration(precision_experts=precision,profondeur=0,placement_global=placement,
                                    lr_plan="cosinus",lr_chauffe=2,lr_lion=.7,lr_routeur=.4,
                                    budget_phase=4,refresh=2)
                    ref=Atelier(dict(c),Path(d)/"ref")
                    essai=Atelier(dict(c),Path(d)/"essai")
                    for a in (ref,essai):
                        a.verifier()
                        a.paquet(lots)
                    suite=Atelier(dict(c,budget_phase=2),essai.dossier)
                    suite.verifier()
                    for a in (ref,suite):
                        t=a.paquet(lots)["taux_pages"]
                        self.assertAlmostEqual(t["commun"],c["lr"]*.25)
                        self.assertAlmostEqual(t["routeur"],t["commun"]*.4)
                        self.assertAlmostEqual(t["lion"],t["commun"]*.7)
                    for i in (0,1,"token"):
                        torch.testing.assert_close(lire(ref.chemin(i)),lire(suite.chemin(i)),rtol=0,atol=0)
