"""Non-régression des files, des checkpoints et de la limite mémoire."""
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import torch

from config import memoire_disponible
from donnees import apprendre_bpe
from flux_donnees import capacite_prefetch, ouvrir_lots, preparer_flux
from sauvegarde import Sauvegardes


class TestPerformances(unittest.TestCase):
    def test_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "meminfo").write_text("MemTotal: 400000000 kB\nMemAvailable: 300000000 kB")
            (root / "memory").mkdir()
            for nom, n in {"soft_limit_in_bytes": 48, "limit_in_bytes": 137, "usage_in_bytes": 13}.items():
                (root / "memory" / ("memory."+nom)).write_text(str(n * 10**9))
            self.assertEqual(memoire_disponible(root, root),
                             dict(total=48*10**9, libre=35*10**9, conteneur=True))
            (root / "memory.max").write_text(str(30*10**9))
            (root / "memory.current").write_text(str(29*10**9))
            self.assertEqual(memoire_disponible(root, root)["libre"], 10**9)

    def test_prefetch(self):
        args = SimpleNamespace(batch_size=36, context=1024, refresh=10)
        with patch("flux_donnees.memoire_disponible", return_value={"libre": 32 << 30}):
            self.assertEqual(capacite_prefetch(args), 30)
        with ouvrir_lots(lambda _: iter(range(50)), capacite=30) as lots:
            self.assertEqual(list(lots), list(range(50)))
        def erreur(_):
            yield 1
            raise ValueError("source")
        with ouvrir_lots(erreur) as lots:
            self.assertEqual(next(lots), 1)
            with self.assertRaisesRegex(ValueError, "source"):
                next(lots)

    def test_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(out=Path(tmp), hf_dataset="exemple", hf_config=None,
                                   hf_split="train", text_field="text", hf_rows=0,
                                   context=32, seed=19, batch_size=4)
            bpe = apprendre_bpe(["Une petite phrase."], args.out, 320, octets=True)
            with patch("flux_donnees.fenetres", return_value=["Une petite phrase."]) as lecture:
                for _ in range(2):
                    preparer_flux(args, bpe)
                self.assertEqual(lecture.call_count, 1)
                args.seed += 1
                preparer_flux(args, bpe)
                self.assertEqual(lecture.call_count, 2)

    @patch("sauvegarde.memoire_disponible", return_value={"libre": 8 << 30})
    def test_copie_independante(self, _):
        signal, libre = Event(), Event()
        copie = []
        def disque(dossier, mode, checkpoint, result):
            signal.set()
            libre.wait(5)
            copie.append((checkpoint["poids"].item(), result["history"][:]))
            return .1
        ecrivain = Sauvegardes()
        poids, historique = torch.tensor([1.]), [1]
        with patch("sauvegarde.ecrire_checkpoint", side_effect=disque):
            try:
                ecrivain.lancer(None, "avec", {"poids": poids}, {"history": historique})
                self.assertTrue(signal.wait(2))
                poids.add_(10)
                historique.append(2)
            finally:
                libre.set()
                ecrivain.fermer()
        self.assertEqual(copie, [(1., [1])])

    def test_erreur_disque(self):
        with patch("sauvegarde.memoire_disponible", return_value={"libre": 8 << 30}), \
             patch("sauvegarde.ecrire_checkpoint", side_effect=OSError("disque plein")):
            ecrivain = Sauvegardes()
            ecrivain.lancer(None, "avec", {}, {})
            with self.assertRaisesRegex(OSError, "disque plein"):
                ecrivain.fermer()

    def test_repli(self):
        with patch("sauvegarde.memoire_disponible", return_value={"libre": 1}), \
             patch("sauvegarde.ecrire_checkpoint", return_value=.2) as ecriture:
            ecrivain = Sauvegardes()
            ecrivain.lancer(None, "avec", {}, {})
            self.assertIsNone(ecrivain.future)
            ecriture.assert_called_once()
            ecrivain.fermer()
