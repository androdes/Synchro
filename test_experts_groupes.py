import unittest
from importlib.util import find_spec
from unittest.mock import patch
import torch
from experts_pages import Cache,Banque


class ExpertsGroupes(unittest.TestCase):
    def test_residence(self):
        c=Cache('cpu',8,False)
        b=Banque(64,2,2,c,.001,largeur=64)
        b.identifiant=(1,0)
        b.gele=True
        c.reserver(2**20)
        a=c.poids_prets(b,0,b.etat[0])
        self.assertIs(a,c.poids_prets(b,0,b.etat[0]))
        torch.testing.assert_close(a,c.ouvrir(b.etat[0],'cpu').bfloat16())
        b.gele=False
        self.assertIsNone(c.poids_prets(b,0,b.etat[0]))
        c.reserver(0)
        self.assertFalse(c.chaud)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0]>=8 and find_spec("triton"),"Ampere et Triton requis")
    def test_gpu(self):
        for precision in ('int4','bf16'):
            torch.manual_seed(19)
            c=Cache('cuda:0',0,False)
            c.precision=precision
            b=Banque(128,4,4,c,.001,largeur=64)
            x=torch.randn(79,128,device=c.device,requires_grad=True)
            p=torch.rand(79,2,device=c.device,requires_grad=True)
            ids=torch.randint(0,3,p.shape,device=c.device)
            with patch.object(b,'maj') as maj:
                def run():
                    y=b(x,ids,p,None)
                    gx,gp=torch.autograd.grad(y.sum(),(x,p))
                    return y,gx,gp,maj.call_args.args[2]
                ref=run()
                c.mode_experts="groupe"
                for a,z in zip(ref,run()):
                    self.assertLess(float(((a-z).norm()/a.norm()).detach()),.01)
                self.assertEqual(c.groupes,1)
                # Force single-expert subdivisions for the explicit derivative.
                def blocs(ns):
                    start=0
                    for j,n in enumerate(ns):
                        if n:
                            yield slice(j,j+1),slice(start,start+n),[n]
                        start+=n
                b.decouper=blocs
                c.mode_experts="standard"
                ref=run()
                c.retour_direct=True
                for a,z in zip(ref,run()):
                    torch.testing.assert_close(a,z,rtol=.008,atol=.001)
                self.assertGreater(c.retours,0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0]>=8 and find_spec("triton"),"Ampere et Triton requis")
    def test_atelier(self):
        from tempfile import TemporaryDirectory
        from hierarchie import Atelier
        from test_hierarchie import configuration
        for precision in ("int4","bf16"):
            with TemporaryDirectory() as d:
                c=configuration(actif=1,cache_mio=16,stockage="ram",device="cuda:0",
                                precision_experts=precision,width=128,mode_experts="groupe")
                a=Atelier(c,d)
                x=torch.arange(4,20)[None]
                a.paquet([(x,x+1)])
                bilan=a.paquet([(x,x+1)])["acceleration"]
                self.assertGreater(bilan["groupes"],0)
                self.assertFalse(bilan["repli_groupe"])
                self.assertEqual(bilan["bf16_hits"]>0,precision=="int4")
                self.assertLessEqual(a.cache.taille+bilan["bf16_octets"],a.cache.max)
