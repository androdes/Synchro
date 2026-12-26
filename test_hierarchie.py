import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from contexte_long import deplier
from experts_pages import Banque, Cache
from hierarchie import Atelier, lire


def configuration(**options):
    return dict(
        dict(
            vocab=128,
            contexte=16,
            width=32,
            layers=2,
            etages=2,
            experts=4,
            top_k=2,
            partage=True,
            porte_contexte=True,
            attention_config={},
            contexte_direct=True,
            tranche=2,
            seed=19,
            batch=1,
            source="synthétique",
            device="cpu",
            lr=0.0002,
            kernels=dict(mode="standard"),
            cache_mio=0,
            anticiper=True,
            stockage="disque",
            checkpointing=True,
            refresh=1,
        ),
        **options,
    )


class TestPages(unittest.TestCase):
    def test_cache_gele(self):
        for precision in ("int4","bf16"):
            with TemporaryDirectory() as d:
                a = Atelier(configuration(actif=1,cache_mio=4,stockage="ram",precision_experts=precision),d)
                x = torch.arange(4,20)[None]
                self.assertGreater(a.paquet([(x,x+1)])["octets_transmis"],0)
                self.assertEqual(a.paquet([(x,x+1)])["octets_transmis"],0)

    def test_gradient(self):
        cache = Cache("cpu", 0, False)
        b = Banque(8, 3, 2, cache, 0.003)
        x = torch.randn(5, 8, requires_grad=True)
        poids = torch.rand(5, 2, requires_grad=True)
        ids = torch.tensor([[0, 2]] * 5)
        ancien = b.etat[0][0].clone()
        a = deplier(b.etat[0][:2], "cpu", torch.float32).view(2, -1)
        z = deplier(b.etat[1][:2], "cpu", torch.float32).view(1, -1)
        attendu = b.calcul(x, a, [5, 0]) * poids[:, :1] + b.calcul(x, z, [5]) * poids[:, 1:]
        gradients = torch.autograd.grad(attendu.sum(), (x, poids))
        y = b(x, ids, poids, None)
        torch.testing.assert_close(y, attendu)
        y.sum().backward()
        torch.testing.assert_close(x.grad, gradients[0])
        torch.testing.assert_close(poids.grad, gradients[1])
        self.assertFalse(torch.equal(ancien, b.etat[0][0]))
        torch.testing.assert_close(ancien.chunk(2)[1], b.etat[0][0].chunk(2)[1])

    def test_reprise_et_interruption(self):
        lots = [(torch.arange(4, 20)[None], torch.arange(5, 21)[None])]
        with TemporaryDirectory() as d:
            a = Atelier(configuration(), d)
            a.paquet(lots)
            source = a.chemin(0)
            repere = source.read_bytes()
            with patch("hierarchie.ecrire_atomique", side_effect=OSError("interruption")):
                with self.assertRaises(OSError):
                    a.paquet(lots)
            self.assertEqual(source.read_bytes(), repere)
            a = Atelier(configuration(), d)
            self.assertEqual(a.pas, 1)
            resultat = a.paquet(lots)
            with self.assertRaises(ValueError):
                Atelier(configuration(seed=123), d)
            with TemporaryDirectory() as autre:
                b = Atelier(configuration(stockage="ram", anticiper=False, cache_mio=1), autre)
                b.paquet(lots)
                reference = b.paquet(lots)
                b.sauver_ram(final=True)
                self.assertEqual(reference["pertes_etages"], resultat["pertes_etages"])
                torch.testing.assert_close(lire(b.chemin(1)), lire(a.chemin(1)))

    def test_croissance_temoin_et_reprise(self):
        x = torch.arange(4,20)[None]
        lot = [(x,x+1)]
        with TemporaryDirectory() as d:
            config = configuration(etages=1,layers=1)
            a = Atelier(config,d)
            a.temoin = lot[0]
            m = a.paquet(lot)["croissance"]
            self.assertEqual(m["routes"],32)
            self.assertEqual(m["etages"],1)
            a.temoin = None
            a.paquet(lot)
            b = Atelier(config,d)
            self.assertEqual(b.croissance,m)
            b.temoin = lot[0]
            b.lus = 250_000_000
            suite = b.paquet(lot)["croissance"]
            self.assertEqual(len(suite["series"]["250"]),2)
            c = Atelier(config,d)
            c.temoin = (x+1,x+2)
            nouveau = c.paquet(lot)["croissance"]
            self.assertNotEqual(nouveau["temoin"],m["temoin"])
            self.assertEqual(len(nouveau["series"]["250"]),1)

    def test_ajout_gel_et_consolidation(self):
        from types import SimpleNamespace
        from construction_int4 import configurer
        lot = [(torch.arange(4,20)[None],torch.arange(5,21)[None])]
        with TemporaryDirectory() as d:
            config = configuration(etages=1,layers=1)
            atelier = Atelier(config,Path(d)/"base")
            atelier.paquet(lot)
            for i in (1,2):
                origine = atelier
                config = config.copy()
                ajout = dict(couches=1,experts=3,top_k=1,specialiste=32,partage=16)
                args = SimpleNamespace(construction_int4=dict(ajout=ajout,actif=i,joint=1))
                configurer(config,args,origine.arch,2)
                atelier = Atelier(config,Path(d)/str(i),depart=origine.dossier)
                self.assertEqual(atelier.taille_paquet(10),1)
                self.assertFalse(atelier.paquet(lot)["consolidation_int4"])
                for j in [*range(i),"token"]:
                    torch.testing.assert_close(lire(origine.chemin(j)),lire(atelier.chemin(j)),rtol=0,atol=0)
                self.assertTrue(atelier.paquet(lot)["consolidation_int4"])
                avant = lire(origine.chemin(i-1))["commun"]
                apres = lire(atelier.chemin(i-1))["commun"]
                self.assertTrue(any(not torch.equal(p,apres[k]) for k,p in avant.items()))
                for j in [*range(i-1),"token"]:
                    torch.testing.assert_close(lire(origine.chemin(j)),lire(atelier.chemin(j)),rtol=0,atol=0)

    def test_disque_insuffisant(self):
        with TemporaryDirectory() as d:
            a = Atelier(configuration(), d)
            with patch("hierarchie.shutil.disk_usage") as espace:
                espace.return_value.free = 10
                with self.assertRaisesRegex(ValueError, "Stockage"):
                    a.verifier()
            self.assertFalse(list(Path(d).iterdir()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA requis")
    def test_flux_unique_et_kernels(self):
        import importlib.util
        if not importlib.util.find_spec("triton"):
            self.skipTest("Triton requis")
        with TemporaryDirectory() as d:
            config = configuration(device="cuda:0", kernels={"mode": "optimise"}, width=256, cache_mio=16)
            a = Atelier(config,d)
            x = torch.arange(4,20)[None]
            flux = a.cache.flux
            for _ in range(2):
                stats = a.paquet([(x,x+1)])
                self.assertIs(flux,a.cache.flux)
                self.assertGreater(stats["cache_hits"],0)
                self.assertEqual(stats["kernels"]["erreurs"],{})
                self.assertEqual(set(stats["kernels"]["appels"]),{"lion4","routage","entropie","rope"})
                self.assertGreaterEqual(stats["reserve_gpu"],stats["pic_gpu"])
