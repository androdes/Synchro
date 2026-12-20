"""Lion avec un moment signé INT8 par bloc de 128 paramètres."""
import triton
import triton.language as tl


@triton.jit
def lion8(P, G, M, S, N, lr, B: tl.constexpr):
    bloc = tl.program_id(0)
    i = bloc*B + tl.arange(0,B)
    ok = i < N
    p = tl.load(P+i,ok,0.).to(tl.float32)
    g = tl.load(G+i,ok,0.).to(tl.float32)
    m = tl.load(M+i,ok,0).to(tl.float32)*tl.load(S+bloc)
    direction = .9*m + .1*g
    p = p*(1.-lr*.01)-lr*tl.where(direction>0.,1.,tl.where(direction<0.,-1.,0.))
    m = .99*m + .01*g
    s = tl.maximum(tl.max(tl.abs(m),0)/127.,1.e-12)
    tl.store(P+i,p,ok)
    tl.store(M+i,(m/s+tl.where(m>=0.,.5,-.5)).to(tl.int8),ok)
    tl.store(S+bloc,s)
