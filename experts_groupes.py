"""Projections groupées des tranches paginées, BF16 ou INT4 par blocs de 128."""
import torch
import triton
import triton.language as tl
from projection_int4 import _lire, repli_compilation


@triton.jit
def _proj(X,Z,S,Y,OFF, N:tl.constexpr,K:tl.constexpr,P:tl.constexpr,
          W:tl.constexpr,B:tl.constexpr,PACK:tl.constexpr,GELU:tl.constexpr,
          BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    e = tl.program_id(2)
    start = tl.load(OFF+e)
    end = tl.load(OFF+e+1)
    first = start + tl.program_id(0)*BM
    if first >= end:
        return
    m = first + tl.arange(0,BM)
    n = tl.program_id(1)*BN + tl.arange(0,BN)
    acc = tl.zeros((BM,BN),tl.float32)
    for j in range(K//BK):
        k = j*BK + tl.arange(0,BK)
        x = tl.load(X+m[:,None]*K+k[None,:],m[:,None]<end,0).to(tl.bfloat16)
        idx = e*P+W+n[:,None]*K+k[None,:]
        if PACK:
            w = _lire(Z,S,idx)
        else:
            w = tl.load(Z+idx)
        acc += tl.dot(x,tl.trans(w.to(tl.bfloat16)))
    if PACK:
        bias = _lire(Z,S,e*P+B+n)
    else:
        bias = tl.load(Z+e*P+B+n)
    a = (acc.to(tl.bfloat16)+bias[None,:].to(tl.bfloat16)).to(tl.bfloat16)
    if GELU:
        f = a.to(tl.float32)
        a = (0.5*f*(1.0+tl.erf(f*0.7071067811865476))).to(tl.bfloat16)
    tl.store(Y+m[:,None]*N+n[None,:],a,m[:,None]<end)


@repli_compilation
def projeter(x,data,tailles,h,pas):
    d = x.shape[1]
    z,s = data[:2]
    packed = z.dtype == torch.uint8
    assert d%64==h%64==0 and pas >= 2*d*h+h+d
    assert sum(tailles)==len(x) and min(tailles)>=0 and x.is_cuda
    assert z.numel()*(2 if packed else 1)==len(tailles)*pas
    assert not packed or s.numel()*128==len(tailles)*pas
    assert z.is_contiguous() and s.is_contiguous() and z.device==s.device==x.device
    with torch.cuda.device(x.device):
        from itertools import accumulate
        off = torch.tensor(list(accumulate(tailles,initial=0)),dtype=torch.int32,device=x.device)
        y = x.contiguous()
        for k,n,w,b,gelu in ((d,h,0,2*d*h,True),(h,d,d*h,2*d*h+h,False)):
            out = x.new_empty(len(x),n)
            grid = (triton.cdiv(max(tailles),64),n//64,len(tailles))
            _proj[grid](y,z,s,out,off,n,k,pas,w,b,packed,gelu,64,64,32,num_stages=2)
            y = out
        return y
