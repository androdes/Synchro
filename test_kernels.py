import importlib.util
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import torch

from contexte_long import compacter, deplier
from modele import Experts, Modele, appliquer_rope
from optimiseurs import LionCompact
from pilotage import installer, verifier_options, ajuster_tampon


class Parametres(unittest.TestCase):
    def test_mesure_kernels(self):
        from pilotage import MesureKernels
        m = MesureKernels("standard")
        for t in (100,1,1,1):
            m.ajouter(10,100,t,"standard")
        for t in (100,.5,.5,.5):
            bilan = m.ajouter(10,100,t,"adaptatif")
        self.assertEqual(bilan["gain"],100)
        self.assertEqual(bilan["secondes_million"],5000)
        self.assertNotIn("gain",m.ajouter(1,100,.5,"adaptatif"))

    def test_pilotage(self):
        from pilotage import CommandeKernels
        with tempfile.TemporaryDirectory() as d:
            suivi = SimpleNamespace(chemin=Path(d)/"direct.json",etat={})
            c = CommandeKernels(suivi,None,{})
            model = torch.nn.Linear(2,2)
            with patch("torch.cuda.synchronize"), patch("pilotage.installer",side_effect=[object(),None]) as install:
                c.fichier.write_text('{"id":"a","mode":"adaptatif"}')
                model.pilote = c.lire(None,model,"cuda")
                self.assertIsNotNone(model.pilote)
                self.assertIs(c.lire(model.pilote,model,"cuda"),model.pilote)
                c.fichier.write_text('{"id":"b","mode":"standard"}')
                self.assertIsNone(c.lire(model.pilote,model,"cuda"))
                self.assertIsNone(model.pilote)
                self.assertEqual(install.call_count,2)

    def test_cpu_et_options(self):
        for config in ({"mode": "abc"}, {"operations": ["x"]}, {"ordonnanceur": 1}):
            with self.assertRaises(ValueError):
                verifier_options(config)
        self.assertIsNone(installer(Modele(64, 32), {"mode": "adaptatif"}, "cpu"))

    def test_tampon(self):
        suivi = SimpleNamespace(file=Queue(3), file_cuda=Queue(2), etat={})
        with (
            patch("config.memoire_disponible", return_value={"libre": 10**10}),
            patch("torch.cuda.mem_get_info", return_value=(10, 12)),
        ):
            ajuster_tampon(suivi, 8, 0.1, 0.2, "cuda")
            self.assertEqual(suivi.file.maxsize, 4)
        with (
            patch("config.memoire_disponible", return_value={"libre": 10**6}),
            patch("torch.cuda.mem_get_info", return_value=(1, 12)),
        ):
            ajuster_tampon(suivi, 8, 0.1, 0.2, "cuda")
            self.assertEqual(suivi.file.maxsize, 2)
            self.assertEqual(suivi.file_cuda.maxsize, 1)


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "Triton CUDA requis")
class Kernels(unittest.TestCase):
    def setUp(self):
        import kernels_cuda

        self.k = kernels_cuda
        torch.manual_seed(123)

    def test_lion_reprise(self):
        p = torch.randn(1027, device="cuda", requires_grad=True)
        q = p.detach().clone().requires_grad_()
        a, b = LionCompact([p], 0.0001, 4), LionCompact([q], 0.0001, 4)
        pilote = installer(Modele(64, 32), {"mode": "adaptatif"}, "cuda", b)
        with tempfile.TemporaryDirectory() as dossier:
            pilote.dossier = Path(dossier)
            for _ in range(4):
                p.grad = q.grad = torch.randn_like(p)
                a.step()
                b.step()
                torch.testing.assert_close(p, q)
                torch.testing.assert_close(a.state[p]["s"], b.state[q]["s"])
                torch.testing.assert_close(a.state[p]["m"], b.state[q]["m"])
            self.assertTrue(list(Path(dossier).glob("*.json")))
            pilote.choix.clear()
            with patch("pilotage.chrono", side_effect=AssertionError):
                b.step()
            self.assertTrue(pilote.choix)

    def test_experts_vides_et_gradients(self):
        for d in (48, 64, 192):
            m = Experts(d, 5, 2).cuda()
            x = torch.randn(97, d, device="cuda", requires_grad=True)
            indices = torch.randint(0, 4, (97, 2), device="cuda")
            w = torch.rand(97, 2, device="cuda", requires_grad=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a = m.distribuer(x, indices, w)
                b = self.k.experts(x, indices, w, m.experts)
            self.assertLess(float((a - b).detach().norm() / a.detach().norm()), 0.005)
            g = torch.randn_like(a)
            params = [x, w, *m.experts.parameters()]
            ga, gb = [torch.autograd.grad(v, params, g) for v in (a, b)]
            for u, v in zip(ga, gb, strict=True):
                # En BF16, comparer l'erreur relative de chaque tenseur, y compris les experts vides.
                self.assertLess(float((u - v).norm() / u.norm().clamp_min(1.0e-6)), 0.005)

    def test_routage(self):
        x = torch.randn(73, 8, device="cuda", requires_grad=True)
        with torch.no_grad():
            x[0].zero_()
        p = x.softmax(-1)
        w, i = p.topk(2, -1)
        w = w / w.sum(-1, True)
        a, b, c = self.k.Routage.apply(x, 2)
        torch.testing.assert_close((p, w, i), (a, b, c))
        g, h = torch.randn_like(p), torch.randn_like(w)
        torch.testing.assert_close(
            torch.autograd.grad((p, w), x, (g, h)), torch.autograd.grad((a, b), x, (g, h))
        )

    def test_projection(self):
        x = torch.randn(71, 521, device="cuda", requires_grad=True)
        y = torch.randint(0, 521, (71,), device="cuda")
        a = torch.nn.functional.cross_entropy(x, y, reduction="none")
        b = self.k.Entropie.apply(x, y)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(torch.autograd.grad(a.mean(), x), torch.autograd.grad(b.mean(), x))

    def test_rotation(self):
        x = torch.randn(2, 27, 128, device="cuda", requires_grad=True)
        q, k, v = [t.view(2, 27, -1, 16).transpose(1, 2) for t in x.split([64, 32, 32], -1)]
        a = torch.cat([t.transpose(1, 2).flatten(2) for t in (*appliquer_rope(q, k, 23, 20000, 2), v)], -1)
        b = self.k.Rotation.apply(x, 4, 2, 16, 23, 20000, 2)
        torch.testing.assert_close(a, b)
        g = torch.randn_like(a)
        torch.testing.assert_close(torch.autograd.grad(a, x, g), torch.autograd.grad(b, x, g))

    def test_pages(self):
        for bits in (4, 8):
            paires = [
                compacter(torch.randn(1, 19, 3, 48, device="cuda").transpose(1, 2), bits) for _ in range(3)
            ]
            ref = torch.cat([deplier(t, "cuda", torch.float32) for t in paires], 2)
            torch.testing.assert_close(ref, self.k.pages(paires, torch.float32, bits))

    def test_qkv(self):
        x = torch.randn(2, 89, 256, device="cuda", requires_grad=True)
        l = torch.nn.Linear(256, 512).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q, k, v = [t.view(2, 89, -1, 64).transpose(1, 2) for t in l(x).split([256, 128, 128], -1)]
            a = torch.cat(
                [t.transpose(1, 2).flatten(2) for t in (*appliquer_rope(q, k, 23, 20000, 2), v)], -1
            )
            b = self.k.ProjectionRoPE.apply(x, l.weight, l.bias, 4, 2, 23, 20000, 2)
        torch.testing.assert_close(a, b, atol=0.008, rtol=0.01)
        g = torch.randn_like(a)
        for u, v in zip(*[torch.autograd.grad(z, [x, *l.parameters()], g) for z in (a, b)]):
            torch.testing.assert_close(u, v, atol=0.008, rtol=0.01)

    @torch.no_grad()
    def test_decodage(self):
        for bits in (4, 8):
            c = dict(kv_heads=2, fenetres=[9], distantes=[2], page=7, bits=bits)
            m = Modele(64, 128, width=64, layers=2, etages=2, attention_config=c).cuda().eval()
            x = torch.randint(0, 64, (1, 55), device="cuda")

            def lire():
                caches = [[None, None] for _ in range(2)]
                return torch.cat([m(t, caches) for t in x.split([48] + [1] * 7, 1)], 1)

            ref = lire()
            pilote = installer(m, {"mode": "optimise", "operations": ["pages"]}, "cuda")
            torch.testing.assert_close(ref, lire(), atol=2e-6, rtol=1.0e-4)
            self.assertFalse(pilote.erreurs)

    def test_transferts_groupes(self):
        from flux_donnees import TransfertLotsCUDA

        lots = [(torch.arange(2 * i).view(2, i), torch.arange(2 * i).view(2, i) + 1, i) for i in [3, 7, 9]]
        for entrees in (True, False):
            with TransfertLotsCUDA(torch.device("cuda"), entrees) as t:
                for source, copie in zip(lots, t.preparer_groupe(lots, None), strict=True):
                    x, y, indice = t.attendre(copie)
                    self.assertEqual(indice, source[-1])
                    self.assertEqual(x.is_cuda, entrees)
                    torch.testing.assert_close(x.cpu(), source[0])
                    torch.testing.assert_close(y.cpu(), source[1])
