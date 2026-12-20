import tempfile
import unittest
from pathlib import Path

import torch

from atelier_corpus import evaluer
from donnees import apprendre_bpe
from hierarchie import Atelier
from inference_pages import charger_pages
from modele import Modele
from sondes_progressives import questions
from test_hierarchie import configuration


class Progression(unittest.TestCase):
    def test_paires(self):
        items=list(questions())
        self.assertEqual(len(set(x[0] for x in items)),30)
        for a,b in zip(items[::2],items[1::2]):
            self.assertNotEqual(a[1],b[1])
            self.assertEqual(a[2:],b[2:][::-1])

    def test_dense_et_int4(self):
        with tempfile.TemporaryDirectory() as dossier:
            d=Path(dossier)
            tok=apprendre_bpe([q[1] for q in questions()],d,480,octets=True)
            v=tok.get_vocab_size()
            m=Modele(v,128,width=32,layers=2,etages=2,experts=0)
            jury=dict(k=3,params=[torch.zeros(*shape).tolist() for shape in [(2,7),(2,),(1,2),(1,)]],
                      attention=[torch.zeros(4,32).tolist() for _ in range(3)])
            a=Atelier(configuration(vocab=v,contexte=128,tokenizer={"json":tok.to_str()}),d)
            a.paquet([(torch.arange(4,20)[None],torch.arange(5,21)[None])])
            (p,t,_),_,_=charger_pages(d,"cpu",0,1,False)
            for model,tokenizer in ((m,tok),(p,t)):
                rows=evaluer(model,tokenizer,{},jury,parcours=True)
                self.assertEqual(len(rows),30)
                self.assertEqual(rows[0]["labels"],["E0","E1","Statistique","Contextuel"])
                for r in rows:
                    self.assertAlmostEqual(r["marges"][-1],r["marges"][-2],places=4)
