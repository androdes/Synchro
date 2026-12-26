import sys
import unittest
from unittest.mock import patch

from app import cli
from entrainement import _lr, _lr_reprise
from optimiseurs import recommander_lr


class TauxModes(unittest.TestCase):
    def test_couture_cli(self):
        for mode in ("standard","int4","bf16"):
            options = (["--resume","base","--couture"] if mode=="standard" else
                       ["--base-construction","base","--couture-int4","--stockage","ram","--precision-experts",mode])
            for args,taux in (([],2e-5),(["--lr","0"],2e-5),(["--lr","0.001","--lr-auto"],2e-5),
                              (["--lr","0.000007"],7e-6)):
                with self.subTest(mode=mode,args=args), patch.object(sys,"argv",["app.py","entrainer",*options,*args]), \
                     patch("fusion_int4.preparer"),patch("app.preparer_et_entrainer") as lancer:
                    cli()
                    c=lancer.call_args.args[0]
                    self.assertEqual(c.lr,taux)
                    self.assertFalse(c.lr_auto)

    def test_standard(self):
        r=recommander_lr(2048,32)["lr"]
        self.assertAlmostEqual(r,.00018371173)
        self.assertLess(recommander_lr(2048,32,"finetune")["lr"],r)
        self.assertEqual(_lr(1000,1000,r),.25*r)
        self.assertLessEqual(_lr_reprise(1,1000,1e-5,r),1e-5)
