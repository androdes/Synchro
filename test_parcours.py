"""Contrôles du corpus local et des chiffres affichés avant le SFT."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from corpus_sft import couples_prepares, preparer_raisonnement, preparer_corpus_mixte, publier_corpus
from donnees import apprendre_bpe, encoder_sft, exemples_sft, mesurer_corpus_sft
from config import PAD


class TestParcours(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dossier = Path(tmp.name) / "corpus"
        preparer_raisonnement(cls.dossier)
        cls.texte = (cls.dossier / "train.txt").read_text(encoding="utf-8")
        cls.bpe = apprendre_bpe([cls.texte], Path(tmp.name), 512, octets=True)

    def mesure(self, contexte, dossier=None):
        return mesurer_corpus_sft(dossier or self.dossier, None, None, "text", contexte, {"json": self.bpe.to_str()})

    def test_splits(self):
        train, val = ({q for q, _ in couples_prepares(self.dossier / fichier)}
                      for fichier in ("train.txt", "validation.txt"))
        self.assertEqual((len(train), len(val)), (1500, 150))
        self.assertTrue(train.isdisjoint(val))

    def test_objectifs_combines(self):
        with TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "base", Path(tmp) / "mixte"
            exemple = ("Return a cube", "```python\ndef cube(x): return x**3\n```")
            publier_corpus(source, [("Décris la mer.", "La mer est bleue."), exemple],
                           [("Décris la neige.", "La neige est blanche.")], {})
            bilan = preparer_corpus_mixte(source, out, python=True)
            self.assertEqual(bilan["profil"], "fr-code-raisonnement")
            self.assertEqual(bilan["composition"]["train · Python complémentaire"], 1)
            train, val = (dict(couples_prepares(out / f"{s}.txt")) for s in ("train", "validation"))
            self.assertFalse(train.keys() & val.keys())
            self.assertIn(exemple[0], train)
            self.assertGreater(bilan["composition"]["train · raisonnement"], 0)

    def test_cibles(self):
        mesure = self.mesure(256)
        (table, tailles, _), bilan = encoder_sft(exemples_sft(self.texte), self.bpe, 256)
        self.assertEqual(mesure["tokens_supervises"], int(table.cibles.ne(PAD).sum()))
        self.assertEqual(mesure["tokens"], int(tailles.sum()))
        self.assertEqual(mesure["exemples"], bilan["exemples"])
        self.assertEqual(mesure["profil"], "fr-raisonnement")
        self.assertGreater(self.mesure(48)["tronques"], 0)

    def test_contexte_insuffisant(self):
        with self.assertRaisesRegex(ValueError, "Aucune fenêtre"):
            self.mesure(8)

    def test_texte_brut(self):
        with TemporaryDirectory() as tmp:
            for nom in ("train", "validation"):
                (Path(tmp) / (nom + ".txt")).write_text("Bonjour le monde. " * 100, encoding="utf-8")
            self.assertNotIn("tokens_supervises", self.mesure(64, Path(tmp)))


if __name__ == "__main__":
    unittest.main()
