import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from pertinence import PAIRES, preparer
from donnees import apprendre_bpe


class Dialogue(unittest.TestCase):
    def test_contextes(self):
        with tempfile.TemporaryDirectory() as d:
            tok = apprendre_bpe(["Une petite question en français."], Path(d), 400, octets=True)
            self.assertEqual(preparer(tok, 2), [])
            self.assertEqual(len(preparer(tok, 512)), sum(map(len, PAIRES.values())))

    def test_sft_local(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ('train','validation'):
                (root/(name+'.txt')).write_text("Human: Salut le monde. Assistant: Salut le monde. Je lis un petit livre. Bonjour ! Tu es là ? Quel est ton nom ? " * 120, encoding="utf-8")
            apprendre_bpe(['Salut le monde.'],root,512,octets=True)
            cmd = [sys.executable,'app.py','entrainer','--data',d,'--modes','avec','--device','cpu',
                   '--width','32','--context','128','--layers','2','--etages','2','--experts','0',
                   '--top-k','1','--vocab-size','512','--report','1','--refresh','1','--steps','2','--batch-size','1']
            def run(name, *args):
                out=root/name
                result=subprocess.run(cmd+['--out',str(out),*args],capture_output=True,timeout=100,
                    env=dict(os.environ,OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONUTF8='1'))
                self.assertEqual(result.returncode,0,result.stderr.decode(errors='replace')[-1200:])
                return json.loads((out/'avec.json').read_text(encoding='utf-8'))['history']
            self.assertTrue(all('pertinence' not in r for r in run('base','--tokenizer',str(root/'tokenizer_bpe.json'))))
            for f in ('train','validation'):
                (root/(f+'.txt')).write_text("\n\nHuman: Salut\n\nAssistant: Salut le monde.[EOS]"*50,encoding='utf-8')
            history=run('adapt','--finetune',str(root/'base'))
            self.assertEqual([x['step'] for x in history],[0,1,2])
            for row in history:
                self.assertEqual(row['pertinence']['total'],12)
                self.assertEqual(len(row['pertinence']['exemples']),4)
