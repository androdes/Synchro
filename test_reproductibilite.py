import unittest
from unittest.mock import patch

import torch
from datasets import IterableDataset, Features, Value

from donnees import construire_flux_huggingface
from flux_donnees import apercu_hf, empreinte_lot, ouvrir_lots


def petits_textes(source, *_):
    return IterableDataset.from_generator(
        lambda: ({"texte": f"{source} ligne {i}"} for i in range(40)),
        features=Features({"texte": Value("string")}))


class TestReproductibilite(unittest.TestCase):
    @patch("donnees.flux_huggingface", side_effect=petits_textes)
    def test_apercu(self, _):
        options = dict(hf_dataset="exemple/a=0.5,exemple/b=0.5", hf_config="", hf_split="train",
                       text_field="text", seed=19, streaming=True, hf_rows=0)
        apercu = apercu_hf(options)["extraits"]
        flux = construire_flux_huggingface(options["hf_dataset"], None, "train", "text", 19, False)
        self.assertEqual([e["texte"] for e in apercu], [r["texte"] for r in flux.take(5)])
        for e in apercu:
            self.assertTrue(e["texte"].startswith(e["source"].split()[0]))
            self.assertNotEqual(int(e["texte"].split()[-1]) % 10, 0)
        self.assertEqual(apercu, apercu_hf(options)["extraits"])
        self.assertNotEqual(apercu, apercu_hf(dict(options, seed=20))["extraits"])

    def test_lots(self):
        x = torch.arange(20).reshape(4,5)
        y = x + 1
        h = empreinte_lot(x, y)
        self.assertNotEqual(h, empreinte_lot(x.flip(0), y.flip(0)))
        self.assertNotEqual(h, empreinte_lot(x, y + 1))
        with ouvrir_lots(lambda _: iter([(x,y,1,2,None,{"position":1})]), signer=True) as lots:
            lot = next(lots)
            self.assertEqual(lot[5], {"position":1})
            self.assertEqual(lot[6], h)
