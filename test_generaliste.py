import tempfile
import unittest
from pathlib import Path

from atelier_corpus import selection, type_source
from donnees import apprendre_bpe, texte_huggingface
from modele import Modele
from sondes_domaines import contrastes, mesurer


class Generaliste(unittest.TestCase):
    def test_domaines(self):
        opt = dict(pedagogie="domaine", seuil=40)
        rust = ("bigcode/the-stack-smol-xl","rust","content")
        self.assertEqual(type_source(rust), "code")
        self.assertIsNone(selection("fn carre(x: i32) -> i32 { x*x }",opt,[],rust)[0])
        self.assertEqual(selection("�"*120,opt,[],rust)[0],"score")
        self.assertIsNone(selection("箱の中には本があります。今日は雨なので家で物語を読みます。明日は図書館へ行きます。",opt,[],("web","jpn_Jpan","text"))[0])

    def test_fichiers(self):
        exemple=texte_huggingface(dict(old_contents="x=1",new_contents="x=2",subject="Fix"),"correction")
        self.assertLess(exemple.index("x=1"),exemple.index("x=2"))
        self.assertIn("assert",texte_huggingface(dict(text="test",code="x=1",test_list=["assert x"]),"code+tests"))

    def test_sondes(self):
        with tempfile.TemporaryDirectory() as d:
            tok=apprendre_bpe([q[1] for q in contrastes()],Path(d),420,octets=True)
            for experts in (0,4):
                m=Modele(tok.get_vocab_size(),128,width=32,layers=2,etages=2,experts=experts,top_k=2)
                lignes=mesurer(m,tok,{},"Rust")
                self.assertEqual(len(lignes),2)
                for ligne in lignes:
                    self.assertEqual(len(ligne["marges"]),2)
                    for charges in ligne["charges"]:
                        self.assertEqual(len(charges),experts)
                        if experts:
                            self.assertEqual(sum(charges),2*len(tok.encode(ligne["amorce"]).ids))
                self.assertTrue(all(not r.observe for r in m.routeurs()))
