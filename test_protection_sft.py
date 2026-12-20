import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
from entrainement import protection_sft, suivre_sft
from sauvegarde import ecrire_checkpoint


class Protection(unittest.TestCase):
    def test_isolation(self):
        for opts in ({}, dict(sft_masque=True), dict(finetune='base'), dict(resume='base')):
            self.assertFalse(protection_sft(SimpleNamespace(**opts), -1))
        for opts in (dict(finetune='base'), dict(resume_sft=True)):
            args = SimpleNamespace(sft_masque=True, **opts)
            self.assertTrue(protection_sft(args, -1))
            self.assertFalse(protection_sft(args, 0))

    @patch('suivi_collectif.publier_checkpoint')
    def test_validation(self, publier):
        with TemporaryDirectory() as dossier:
            d = Path(dossier)
            prec = {}
            for i, score in enumerate([.995,1.018,1.083,1.133],1):
                row = dict(step=i*50, validation_bpb=score, empreintes=dict(validation='a'))
                row['suivi_sft'] = suivre_sft(row, prec)
                self.assertEqual(row['suivi_sft']['arret'], i==4)
                ckpt=dict(step=i*50,history=[row],opt_state={},sft_masque=True,state={'x':torch.tensor(i)})
                ecrire_checkpoint(d,'avec',ckpt,{})
                prec = row
            self.assertEqual(torch.load(d/'avec.pt',weights_only=True)['step'],200)
            best = torch.load(d/'meilleur.pt',weights_only=True)
            self.assertEqual(best['step'],50)
            self.assertNotIn('opt_state',best)
            self.assertFalse(suivre_sft(dict(row,empreintes=dict(validation='b')),prec)['arret'])
            ckpt['sft_masque']=False
            ecrire_checkpoint(d/'pre','avec',ckpt,{})
            self.assertFalse((d/'pre'/'meilleur.pt').exists())
