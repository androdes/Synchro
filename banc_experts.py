"""Microbanc sans checkpoint. Une tranche avec le routage synthétique indiqué."""
from statistics import median
import torch
from experts_pages import Banque,Cache

def mesurer(fn):
    fn()
    temps=[]
    for _ in range(7):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        temps.append(a.elapsed_time(b))
    return round(median(temps),3)

def banc():
    from experts_groupes import projeter
    torch.manual_seed(19)
    print(torch.cuda.get_device_name(0))
    ns=[0,256,512,768,1024,1280,1792,2560]
    x=torch.randn(sum(ns),2048,device='cuda:0')
    for precision in ('int4','bf16'):
        c=Cache('cuda:0',0,False)
        c.precision=precision
        b=Banque(2048,8,8,c,0.001,largeur=256)
        data=c.lire((b,0),b.etat[0])
        def reference():
            w=c.ouvrir(data,x.device).view(8,-1)
            return torch.cat([b.calcul(x[r],w[j],n) for j,r,n in b.decouper(ns)])
        w=c.ouvrir(data,x.device).view(8,-1).bfloat16()
        def chaud():
            return torch.cat([b.calcul(x[r],w[j],n) for j,r,n in b.decouper(ns)])
        y=reference()
        for nom,fn in [('standard',reference),('bf16',chaud),('grouped',lambda:projeter(x,data,ns,b.h,b.pas)),('grouped-bf16',lambda:projeter(x,(w,w),ns,b.h,b.pas))]:
            z=fn()
            err=((z-y).norm()/y.norm()).item()
            assert err<.01,err
            print(precision,nom,mesurer(fn),'ms',err,flush=True)



def entrainement():
    """Mesure le routage, la projection et le retour, sans modifier les poids."""
    from unittest.mock import patch
    torch.manual_seed(19)
    for precision in ("int4","bf16"):
        c=Cache("cuda:0",128,False)
        c.precision=precision
        b=Banque(2048,8,8,c,.001,largeur=256)
        b.identifiant=(0,0)
        c.reserver(64*2**20)
        x=torch.randn(8192,2048,device=c.device,requires_grad=True)
        ids=torch.randint(8,(len(x),1),device=c.device)
        p=torch.rand(ids.shape,device=c.device,requires_grad=True)
        for gele in (True,False):
            b.gele=gele
            def passe():
                if gele:
                    with torch.no_grad():
                        return b(x,ids,p,None)
                y=b(x,ids,p,None)
                return torch.autograd.grad(y.sum(),(x,p))
            with patch.object(b,"maj",new=lambda *args:None):
                modes=[("standard",False),("cache",False),("auto",False)]
                if not gele:
                    modes.append(("auto",True))
                timings={key:[] for key in modes}
                for tour in range(22):
                    for mode,direct in (modes if tour%2 else reversed(modes)):
                        c.mode_experts,c.retour_direct=mode,direct
                        a,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        a.record()
                        passe()
                        e.record()
                        e.synchronize()
                        if tour:
                            timings[mode,direct].append(a.elapsed_time(e))
                for (mode,direct),temps in timings.items():
                    print(precision,"frozen" if gele else "train",mode,direct,round(median(temps),3),"ms",
                          "gain %",round(100*(median(timings["standard",False])/median(temps)-1),1),flush=True)

if __name__=="__main__":
    banc()
    entrainement()
