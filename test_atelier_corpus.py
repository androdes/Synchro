"""Contrôles CPU sans réseau du mélange, des frontières et de la reprise."""

import json
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from atelier_corpus import Lecture, bilan_segment, lots, specification
from config import BOS, EOS


class TestAtelier(TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            hf_dataset="",
            hf_config=None,
            text_field="text",
            hf_rows=0,
            textes_locaux=("abc\n\nabc\n\ndefghijklmnopqrstuvwxyz", "validation"),
            context=8,
            seed=19,
            batch_size=2,
            etage_actif=1,
            atelier_corpus=dict(
                unite="tokens",
                packing=True,
                dedup=True,
                qualite=False,
                langue="toutes",
                etages={"1": "a/x::text=3,b/y::text=1"},
            ),
        )
        self.bpe = SimpleNamespace(
            encode=lambda texte, **kw: SimpleNamespace(ids=list(texte.encode()))
        )
        self.stop = Event()

    def test_flux_local_frontiere_empreinte_et_reprise(self):
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from atelier_corpus import documents, empreinte_locale
        with TemporaryDirectory() as d:
            chemin = Path(d) / "train.txt"
            contenu = "é" * (256 * 1024 - 1) + "\n\nsuite\n\n\nfin"
            chemin.write_bytes(contenu.replace("\n", "\r\n").encode())
            self.args.textes_locaux = (chemin, "validation")
            with patch.object(Path, "read_text", side_effect=AssertionError):
                self.assertEqual(list(documents(self.args, None, False)), contenu.split("\n\n"))
                self.assertEqual(list(documents(self.args, None, False, 1)), ["suite", "\nfin"])
                self.assertEqual(empreinte_locale(chemin), hashlib.sha256(contenu.encode()).hexdigest())

    def test_frontieres_et_reprise(self):
        flux = lots(self.args, self.bpe, self.stop, 0, None, True)
        x, y, _, n, _, etat = next(flux)
        self.assertEqual(n, 16)
        self.assertEqual(x[0].tolist(), [BOS, 97, 98, 99, EOS, 100, 101, 102])
        self.assertEqual(y[0, -1], x[1, 0])
        self.assertEqual(etat["corpus"]["rejets"], {"doublon": 1})
        suivant = next(flux)
        reprise = next(
            lots(self.args, self.bpe, self.stop, 0, json.loads(json.dumps(etat)), True)
        )
        self.assertTrue(torch.equal(suivant[0], reprise[0]))
        self.assertEqual(suivant[5], reprise[5])
        self.args.atelier_corpus["packing"] = False
        self.assertEqual(
            next(lots(self.args, self.bpe, self.stop, 0, None, True))[3], 12
        )

    def test_etage_et_contexte_segmente(self):
        a = self.args
        a.hf_dataset = "global/text"
        self.assertEqual(specification(a, True), a.hf_dataset)
        a.cycle_memes_lots = True
        self.assertEqual(specification(a), a.hf_dataset)
        a.cycle_memes_lots = False

        def documents(args, src, validation, depart):
            for i in range(depart, 500):
                yield src[0] * 100 + str(i)

        with patch("atelier_corpus.documents", documents):
            lecture = Lecture(a, self.bpe, self.stop)
            lignes = [lecture.ligne(64) for _ in range(80)]
            bilan = bilan_segment(lecture, lignes, 17, 64)["corpus"]
            self.assertEqual(sum(bilan["tokens"]), 80 * 17)
            self.assertEqual(bilan["places"], 80 * 17)
            self.assertAlmostEqual(lecture.stats["tokens"][0] / 5120, 0.75, delta=0.03)

    def test_relecture_independante_et_reprise(self):
        a = self.args
        a.hf_dataset = "global/text"

        def documents(args, src, validation, depart):
            yield from (["petit"] if src[0] == "a/x" else ["long" * 2000])[depart:]

        with patch("atelier_corpus.documents", documents):
            lecteur = Lecture(a, self.bpe, self.stop)
            for _ in range(50):
                lecteur.ligne(32)
            self.assertAlmostEqual(lecteur.stats["tokens"][0] / 1600, 0.75, delta=0.02)
            self.assertGreater(lecteur.relectures[0], 10)
            self.assertEqual(lecteur.relectures[1], 0)
            reprise = Lecture(
                a, self.bpe, self.stop, json.loads(json.dumps(lecteur.etat()))
            )
            self.assertEqual(lecteur.ligne(64), reprise.ligne(64))
            self.assertEqual(lecteur.etat(), reprise.etat())
            a.atelier_corpus["recycler"] = False
            groupe = Lecture(a, self.bpe, self.stop)
            groupe.ligne(128)
            groupe.ligne(128)
            self.assertEqual(groupe.stats["tokens"][0], 6)
            self.assertEqual(groupe.fin, {0})
            ancien = groupe.etat()
            ancien["corpus"].pop("relectures")
            a.atelier_corpus["recycler"] = True
            recup = Lecture(a, self.bpe, self.stop, ancien)
            self.assertEqual(recup.base, [6, 250])
            self.assertEqual(recup.offset[1], groupe.offset[1])
            recup.ligne(128)
            self.assertGreater(recup.stats["tokens"][0], 6)

    def test_validation_ne_recycle_pas(self):
        lecture = Lecture(self.args, self.bpe, self.stop, validation=True)
        self.assertIsNotNone(lecture.ligne(256))
        self.assertIsNone(lecture.ligne(256))
        self.assertEqual(lecture.relectures, [0])
