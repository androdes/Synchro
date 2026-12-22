import tempfile
import unittest
from pathlib import Path
import torch
from donnees import apprendre_bpe
from hierarchie import Atelier,lire
from inference_pages import charger_pages
from test_hierarchie import configuration


class PrecisionPages(unittest.TestCase):
    def test_segments(self):
        for precision,bits in (("bf16",0),("int4",4)):
            with self.subTest(precision=precision), tempfile.TemporaryDirectory() as d:
                racine=Path(d)
                tok=apprendre_bpe(["Une petite histoire de test."],racine,480,octets=True)
                c=configuration(vocab=tok.get_vocab_size(),tokenizer={"json":tok.to_str()},
                    contexte=1048576,segment=16,deport=True,profondeur=0,precision_experts=precision,
                    attention_config=dict(fenetres=[8],page=4,distantes=[2],bits=bits,cpu=True))
                for mode in ("resident","auto"):
                    a=Atelier(dict(c,placement_global=mode),racine/mode)
                    a.caches=[[[None]] for _ in range(2)]
                    for i in range(3):
                        x=torch.arange(4+i,20+i)[None]
                        a.progression=dict(position=16*(i+1),palier=1048576)
                        stats=a.paquet([(x,x+1)])
                        self.assertEqual([niveau[0][0].position for niveau in a.caches],[16*(i+1)]*2)
                    if mode=="resident":
                        ref=a
                self.assertEqual(stats["gradient"]["placement"],"pagine")
                for i in [0,1,"token"]:
                    torch.testing.assert_close(lire(a.chemin(i)),lire(ref.chemin(i)))
                (m,_,_),cache,_=charger_pages(a.dossier,"cpu",0,2,False)
                self.assertEqual(cache.precision,precision)
                self.assertTrue(torch.isfinite(m(x)).all())
                self.assertEqual(Atelier(c,a.dossier).pas,3)
                with self.assertRaises(ValueError):
                    Atelier(dict(c,precision_experts="int4" if precision=="bf16" else "bf16"),a.dossier)
