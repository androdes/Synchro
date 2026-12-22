import unittest
import torch
from modele import Modele
from modeling_syncro import iterer_jetons
from experts_pages import Cache


class TestMemoire(unittest.TestCase):
    def test_verification(self):
        for experts in (0,4):
            torch.manual_seed(19)
            m = Modele(128,64,width=64,layers=3,etages=3,experts=experts).eval()
            def suite(perf):
                return list(iterer_jetons(m,[1,7,9],20,0,19,repetition_penalty=1.15,
                                          stats={"performance":perf}))
            ref = suite({})
            for k in (0,1,4):
                perf = dict(kv=True,speculation=k)
                self.assertEqual(ref,suite(perf))
                self.assertGreater(perf["kv_octets"],0)
                if k:
                    self.assertLessEqual(perf["acceptes"],perf["proposes"])

    def test_eviction(self):
        c = Cache("cpu",1,False)
        c.predictif = True
        c.max = 8
        data = (torch.ones(1),)
        for i in [1,1,2,3]:
            c.memoriser(i,c.lire(i,data))
        self.assertEqual(set(c.valeurs),{1,3})

    def test_checkpoint_int4(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from donnees import apprendre_bpe
        from test_hierarchie import configuration, Atelier
        from inference_pages import charger_pages
        with TemporaryDirectory() as dossier:
            d = Path(dossier)
            tok = apprendre_bpe(["Une petite phrase pour le test."],d,480,octets=True)
            a = Atelier(configuration(vocab=tok.get_vocab_size(),contexte=64,
                        tokenizer={"json":tok.to_str()},cache_predictif=True,cache_mio=1),d)
            a.paquet([(torch.arange(4,20)[None],torch.arange(5,21)[None])])
            (m,_,_),_,_ = charger_pages(d,"cpu",0,2,False)
            stats = {"performance":dict(kv=True,speculation=3)}
            args = (m,[1,7,9],20,0,19)
            self.assertEqual(list(iterer_jetons(*args)),list(iterer_jetons(*args,stats=stats)))
            self.assertGreater(stats["performance"]["proposes"],0)
