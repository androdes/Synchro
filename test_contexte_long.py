import copy
import unittest
from types import SimpleNamespace
import torch

from modele import Modele, Bloc
from optimiseurs import optimiser
from contexte_long import compacter, deplier


class Contexte(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def test_pages(self):
        for bits in (0,4,8):
            c=dict(kv_heads=2,fenetres=[5],distantes=[2],page=4,bits=bits,cpu=True,
                   bases=[20000],facteur=2,groupe=True)
            m=Modele(37,64,width=32,layers=2,etages=2,experts=3,attention_config=c)
            x=torch.randint(37,(2,35))
            m(x).square().mean().backward()
            self.assertTrue(torch.isfinite(m.token.weight.grad).all())
            m.eval()
            with torch.no_grad():
                a=m(x,[[None,None] for _ in range(2)])
                caches=[[None,None] for _ in range(2)]
                b=torch.cat([m(t,caches) for t in x.split([3,5,11,7,9],1)],1)
                torch.testing.assert_close(a,b,atol=2e-6,rtol=1e-4)
                self.assertEqual(caches[0][0].position,35)
                z=x.clone()
                z[:,19:]=0
                torch.testing.assert_close(a[:,:19],m(z,[[None,None] for _ in range(2)])[:,:19])

    def test_equivalence(self):
        m=Bloc(32,3,2)
        n=Bloc(32,3,2,config=dict(fenetres=[64],page=4,groupe=True))
        n.load_state_dict(m.state_dict())
        x=torch.randn(2,17,32)
        torch.testing.assert_close(m(x),n(x))
        cache=[None,None]
        torch.testing.assert_close(m(x),torch.cat([m(t,cache) for t in x.split(3,1)],1))

    def test_quantification(self):
        x=torch.randn(12,128)
        for bits in (4,8):
            z,s=compacter(x,bits)
            self.assertLessEqual((deplier((z,s),"cpu",x.dtype)-x).abs().max(),s.max()*.501)

    def test_reprise(self):
        for moteur in ("lion4","lion8","hybride8","hybride4","hybride-adafactor"):
            args=SimpleNamespace(moteur=moteur,liberer=True,adam8bit=False,lr=.0001)
            m=Modele(37,64,width=32,layers=2,etages=2,experts=3)
            def creer(m):
                return optimiser(m,m.parameters(),torch.device("cpu"),args,False)
            x=torch.randint(37,(2,9))
            o=creer(m)
            m(x).sum().backward()
            o.step()
            self.assertTrue(all(p.grad is None for p in m.parameters()))
            n=Modele(37,64,width=32,layers=2,etages=2,experts=3)
            n.load_state_dict(m.state_dict())
            oo=creer(n)
            oo.load_state_dict(copy.deepcopy(o.state_dict()))
            for model,opt in ((m,o),(n,oo)):
                model(x).sum().backward()
                opt.step()
            torch.testing.assert_close(m(x),n(x))

    def test_prefixe(self):
        m=Modele(37,64,width=32,layers=4,etages=2,experts=3)
        m.preparer_phase(1)
        m.prefixe_bits=4
        x=torch.randint(37,(2,9))
        r=m.prefixe_phase([x],1,torch.device("cpu"))[0][1]
        self.assertTrue(r.isfinite().all())

    def test_controleur_distance(self):
        import controleur_sortie as cs
        from modeling_syncro import iterer_jetons
        m=Modele(37,64,width=32,layers=3,etages=3,attention_config=dict(fenetres=[8],page=4)).eval()
        x=torch.randint(4,37,(2,16))
        observations=cs.sonder(m,[(x,x,None)]*2,torch.device("cpu"),0)
        profil=cs.calibrer(observations,32,3)
        self.assertEqual(len(profil["profils"][0][0]),5)
        self.assertLessEqual(profil["bilan"]["sorties"][1],16)
        stats={}
        list(iterer_jetons(m,x[0].tolist(),1,0.,123,stats=stats,
                           controleur=cs.ControleurSortie(profil["profils"],"cpu")))
        self.assertEqual(stats["sorties"],[0,0,1])

    def test_migration_moments(self):
        from optimiseurs import migrer_modules
        m=Modele(37,32,width=32,layers=2,etages=2,experts=3)
        args=SimpleNamespace(moteur="hybride8",adam8bit=False,lr=.0001)
        device=torch.device("cpu")
        opt=optimiser(m,m.parameters(),device,args,False)
        m(torch.randint(4,37,(2,8))).sum().backward()
        opt.step()
        migrer_modules([m],device,opt)
        self.assertEqual(len(opt.state_dict()["parts"]),3)
