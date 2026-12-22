"""Kernels optionnels. Importés uniquement à la demande sur CUDA."""
from functools import wraps
import torch
import triton
import triton.language as tl


@triton.jit
def _lire(Z, S, i):
    z = tl.load(Z + i // 2).to(tl.int32)
    return (((z >> ((i % 2)*4)) & 15) - 7).to(tl.float32) * tl.load(S + i // 128)


@triton.jit
def _ouvrir(Z, S, W):
    i = tl.program_id(0)*128 + tl.arange(0,128)
    tl.store(W+i, _lire(Z,S,i))


def repli_compilation(fn):
    @wraps(fn)
    def executer(*args):
        try:
            return fn(*args)
        except triton.errors.TritonError as exc:
            raise RuntimeError("Kernel Triton indisponible") from exc
    return executer


@repli_compilation
def ouvrir(z,s):
    z,s = z.contiguous(),s.contiguous()
    w = torch.empty((z.numel()//64,128), device=z.device, dtype=torch.float32)
    with torch.cuda.device(z.device):
        _ouvrir[(w.shape[0],)](z,s,w)
    return w


@triton.jit
def _mv(Z,S,X,Y,N:tl.constexpr,M:tl.constexpr,P:tl.constexpr,A:tl.constexpr,B:tl.constexpr,
        SECOND:tl.constexpr,BF:tl.constexpr):
    j = tl.program_id(1)
    r = tl.program_id(0)*8 + tl.arange(0,8)
    acc = tl.zeros((8,128),tl.float32)
    for k in range(tl.cdiv(N,128)):
        c = k*128 + tl.arange(0,128)
        x = tl.load(X + (j*N if SECOND else 0) + c, c<N, 0)
        i = j*P + A + r[:,None]*N + (c[None,:] % N)
        w = _lire(Z,S,i)
        if BF:
            w = w.to(tl.bfloat16).to(tl.float32)
        acc += w*x[None,:].to(tl.float32)
    bias = _lire(Z,S,j*P+B+r)
    if BF:
        bias = bias.to(tl.bfloat16).to(tl.float32)
    tl.store(Y+j*M+r,tl.sum(acc,1)+bias)


@repli_compilation
def projeter(paire,x,h,pas):
    z,s = (t.contiguous() for t in paire)
    d = x.shape[1]
    assert d%8 == h%8 == 0 and x.shape[0]==1
    n = z.numel()*2//pas
    a = x.new_empty(n,h)
    b = x.new_empty(n,d)
    bf = x.dtype==torch.bfloat16
    with torch.cuda.device(x.device):
        _mv[(h//8,n)](z,s,x.contiguous(),a,d,h,pas,0,2*d*h,False,bf)
        _mv[(d//8,n)](z,s,torch.nn.functional.gelu(a),b,h,d,pas,d*h,2*d*h+h,True,bf)
    return b
