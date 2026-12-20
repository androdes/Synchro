"""Petits contrôles locaux sans données distantes ni GPU."""
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import torch

from fusion_int4 import fusionner,signature
from hierarchie import Atelier,lire
from test_hierarchie import configuration


class TestCouture(unittest.TestCase):
    def test_cache_et_assemblage(self):
        lots=[(torch.arange(4,20)[None],torch.arange(5,21)[None])]
        with TemporaryDirectory() as dossier:
            d=Path(dossier)
            a=Atelier(configuration(),d/"source")
            a.paquet(lots)
            cle=signature(a.dossier)
            branches=[]
            for i in (0,1):
                sorties=[]
                for conserver in (True,False):
                    cfg=configuration(actif=i,cache_mio=4,cache_persistant=conserver,branche=dict(etage=i,base=cle))
                    b=Atelier(cfg,d/f"e{i}-{conserver}",depart=a.dossier)
                    b.paquet(lots)
                    stats=b.paquet(lots)
                    sorties.append((stats["octets_transmis"],lire(b.chemin(i))))
                    torch.testing.assert_close(lire(b.chemin("token"))["poids"],lire(a.chemin("token"))["poids"],rtol=0,atol=0)
                    if conserver:branches.append(b)
                self.assertLess(sorties[0][0],sorties[1][0])
                torch.testing.assert_close(sorties[0][1],sorties[1][1],rtol=0,atol=0)
            with self.assertRaises(ValueError):
                fusionner(a.dossier,[branches[0].dossier]*2,d/"doublon")
            fusionner(a.dossier,[b.dossier for b in branches],d/"fusion")
            for i,b in enumerate(branches):
                self.assertEqual((d/"fusion"/f"page-0-{i}.pt").read_bytes(),b.chemin(i).read_bytes())
            self.assertEqual(cle,signature(a.dossier))

    def test_sft(self):
        from donnees import apprendre_bpe,encoder_sft,construire_lot
        from config import PAD,EOS
        from generer_sft_bonjour import formater_exemple,separer_questions
        e=formater_exemple("Bonjour","Une salutation.","Salut !")
        autres=[formater_exemple(str(i),"Calcul","Réponse") for i in range(50)]
        train,val=separer_questions([e],autres+[e],4,random.Random(42))
        self.assertTrue(val and e not in val and not set(train).intersection(val))
        with TemporaryDirectory() as d:
            tok=apprendre_bpe([e],Path(d),300,octets=True)
            (t,_,_),_=encoder_sft([e.removesuffix("[EOS]").strip()],tok,128)
            x,y=construire_lot(t,[0],128)
            self.assertEqual(int(y[0,-1]),EOS)
            texte=tok.decode(y[y!=PAD].tolist())
            self.assertIn("Salut",texte)
            self.assertNotIn("Bonjour",texte)
            self.assertNotIn("Assistant:",texte)
