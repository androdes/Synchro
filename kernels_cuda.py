"""Kernels CUDA optionnels. Importés uniquement si Triton est disponible."""

import torch
import triton
import triton.language as tl


@triton.jit
def _lion4(P, G, M, S, N, lr, R: tl.constexpr):
    lignes = tl.program_id(0) * R + tl.arange(0, R)
    i = lignes[:, None] * 64 + tl.arange(0, 64)[None, :]
    j = 2 * i
    ok = j < N
    z = tl.load(M + i, ok, 119).to(tl.int32)
    s = tl.load(S + lignes, lignes * 128 < N, 0.0)[:, None]
    m0 = ((z & 15) - 7) * s
    m1 = ((z >> 4) - 7) * s
    g0 = tl.load(G + j, ok, 0.0).to(tl.float32)
    g1 = tl.load(G + j + 1, j + 1 < N, 0.0).to(tl.float32)
    p0 = tl.load(P + j, ok, 0.0).to(tl.float32)
    p1 = tl.load(P + j + 1, j + 1 < N, 0.0).to(tl.float32)
    u = m0 + 0.1 * (g0 - m0)
    v = m1 + 0.1 * (g1 - m1)
    tl.store(P + j, p0 * (1.0 - lr * 0.01) - lr * tl.where(u > 0, 1.0, tl.where(u < 0, -1.0, 0.0)), ok)
    tl.store(
        P + j + 1, p1 * (1.0 - lr * 0.01) - lr * tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0)), j + 1 < N
    )
    a = m0 + 0.01 * (g0 - m0)
    b = m1 + 0.01 * (g1 - m1)
    scale = tl.maximum(tl.max(tl.maximum(tl.abs(a), tl.abs(b)), 1) / 7.0, 1.0e-12)
    lo = tl.extra.cuda.libdevice.rint(a / scale[:, None]).to(tl.int32) + 7
    hi = tl.extra.cuda.libdevice.rint(b / scale[:, None]).to(tl.int32) + 7
    tl.store(M + i, lo | (hi << 4), lignes[:, None] * 128 < N)
    tl.store(S + lignes, scale, lignes * 128 < N)


def lion4(p, g, m, s, lr, r=4):
    _lion4[(triton.cdiv(p.numel(), 128 * r),)](
        p, g, m, s, p.numel(), lr, r, num_warps=4, enable_fp_fusion=False
    )


@triton.jit
def _entropie(X, Y, L, LOGZ, DY, DX, V: tl.constexpr, B: tl.constexpr, ARRIERE: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, B)
    x = tl.load(X + i * V + j, j < V, -float("inf")).to(tl.float32)
    y = tl.load(Y + i)
    if ARRIERE:
        p = tl.exp(x - tl.load(LOGZ + i))
        tl.store(DX + i * V + j, (p - (j == y).to(tl.float32)) * tl.load(DY + i), j < V)
    else:
        mx = tl.max(x, 0)
        z = mx + tl.log(tl.sum(tl.exp(x - mx), 0))
        tl.store(LOGZ + i, z)
        tl.store(L + i, z - tl.load(X + i * V + y, (y >= 0) & (y < V), float("nan")).to(tl.float32))


class Entropie(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        n, v = x.shape
        loss = torch.empty(n, device=x.device, dtype=torch.float32)
        z = torch.empty_like(loss)
        y = y.contiguous()
        _entropie[(n,)](x, y, loss, z, None, None, v, triton.next_power_of_2(v), False, num_warps=8)
        ctx.save_for_backward(x, y, z)
        return loss

    @staticmethod
    def backward(ctx, dy):
        x, y, z = ctx.saved_tensors
        n, v = x.shape
        dx = torch.empty_like(x)
        _entropie[(n,)](x, y, None, z, dy.contiguous(), dx, v, triton.next_power_of_2(v), True, num_warps=8)
        return dx, None


@triton.jit
def _rope(
    X,
    Y,
    OFFSET,
    BASE,
    FACTEUR,
    T,
    H: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    INVERSE: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.arange(0, B)
    f = j % (D // 2)
    debut = i * ((H + 2 * KV) * D) + (j // (D // 2)) * D + f
    mask = j < (H + KV) * (D // 2)
    pos = (i % T + OFFSET).to(tl.float32) / FACTEUR
    angle = pos * tl.exp(-tl.log(BASE) * f.to(tl.float32) / (D // 2))
    c = tl.cos(angle).to(X.dtype.element_ty)
    s = tl.sin(angle).to(X.dtype.element_ty)
    if INVERSE:
        s = -s
    a = tl.load(X + debut, mask, 0.0)
    b = tl.load(X + debut + D // 2, mask, 0.0)
    tl.store(Y + debut, a * c - b * s, mask)
    tl.store(Y + debut + D // 2, a * s + b * c, mask)
    v = i * ((H + 2 * KV) * D) + (H + KV) * D + j
    tl.store(Y + v, tl.load(X + v, j < KV * D, 0.0), j < KV * D)


class Rotation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, h, kv, d, offset, base, facteur):
        ctx.args = (
            offset,
            float(base),
            float(facteur),
            x.size(1),
            h,
            kv,
            d,
            triton.next_power_of_2((h + kv) * d // 2),
        )
        y = torch.empty_like(x)
        _rope[(x.size(0) * x.size(1),)](x, y, *ctx.args, False, enable_fp_fusion=False)
        return y

    @staticmethod
    def backward(ctx, dy):
        dx = torch.empty_like(dy, memory_format=torch.contiguous_format)
        _rope[(dy.size(0) * dy.size(1),)](dy.contiguous(), dx, *ctx.args, True, enable_fp_fusion=False)
        return dx, None, None, None, None, None, None


@triton.jit
def _routage(X, P, W, I, E: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, B)
    x = tl.load(X + i * E + j, j < E, -float("inf")).to(tl.float32)
    exp = tl.exp(x - tl.max(x, 0))
    p = exp / tl.sum(exp, 0)
    tl.store(P + i * E + j, p, j < E)
    reste = p
    somme = 0.0
    for k in tl.static_range(K):
        indice = tl.argmax(reste, 0)
        val = tl.max(reste, 0)
        tl.store(I + i * K + k, indice)
        somme += val
        reste = tl.where(j == indice, -1.0, reste)
    for k in tl.static_range(K):
        indice = tl.argmax(p, 0)
        tl.store(W + i * K + k, tl.max(p, 0) / somme)
        p = tl.where(j == indice, -1.0, p)


class Routage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, k):
        n, e = x.shape
        p = torch.empty_like(x, dtype=torch.float32)
        w = p.new_empty((n, k))
        i = torch.empty_like(w, dtype=torch.long)
        _routage[(n,)](x, p, w, i, e, k, triton.next_power_of_2(e), num_warps=1)
        # Les égalités BF16 sont fréquentes. Respecter le départage de topk CUDA.
        i = p.topk(k, dim=-1).indices
        ctx.save_for_backward(p, w, i)
        ctx.mark_non_differentiable(i)
        return p, w, i

    @staticmethod
    def backward(ctx, dp, dw, _):
        p, w, i = ctx.saved_tensors
        dx = p * (dp - (dp * p).sum(-1, keepdim=True))
        dx.scatter_add_(1, i, w * (dw - (dw * w).sum(-1, keepdim=True)))
        return dx, None


@triton.jit
def _gemm(
    X,
    PTR,
    FIN,
    Y,
    E: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    FP: tl.constexpr,
    TRANS: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
):
    # Chaque expert démarre à ceil(offset/M)+expert. Les tuiles vides sortent aussitôt.
    tuile = tl.program_id(0)
    e = 0
    debut = 0
    fin = tl.load(FIN)
    while (e < E - 1) & (tuile >= tl.cdiv(fin, M) + e + 1):
        debut = fin
        e += 1
        fin = tl.load(FIN + e)
    i = debut + (tuile - tl.cdiv(debut, M) - e) * M + tl.arange(0, M)
    if debut + (tuile - tl.cdiv(debut, M) - e) * M >= fin:
        return
    j = tl.program_id(1) * B + tl.arange(0, B)
    if FP:
        w = tl.load(PTR + 2 * e).to(tl.pointer_type(tl.float32))
    else:
        w = tl.load(PTR + 2 * e).to(tl.pointer_type(tl.bfloat16))
    acc = tl.zeros((M, B), tl.float32)
    for k in range(0, tl.cdiv(K, 32)):
        r = k * 32 + tl.arange(0, 32)
        a = tl.load(X + i[:, None] * K + r[None, :], (i[:, None] < fin) & (r[None, :] < K), 0.0)
        if TRANS:
            index = r[:, None] * N + j[None, :]
        else:
            index = j[None, :] * K + r[:, None]
        b = tl.load(w + index, (j[None, :] < N) & (r[:, None] < K), 0.0)
        acc = tl.dot(a, b.to(tl.bfloat16), acc)
    if not TRANS:
        if FP:
            bias = tl.load(PTR + 2 * e + 1).to(tl.pointer_type(tl.float32))
        else:
            bias = tl.load(PTR + 2 * e + 1).to(tl.pointer_type(tl.bfloat16))
        acc += tl.load(bias + j, j < N, 0.0).to(tl.bfloat16)[None, :]
    tl.store(Y + i[:, None] * N + j[None, :], acc, (i[:, None] < fin) & (j[None, :] < N))


@triton.jit
def _poids(X, DY, FIN, DW, DB, K: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    e = tl.program_id(2)
    debut = tl.load(FIN + e - 1, e > 0, 0)
    fin = tl.load(FIN + e)
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.zeros((B, B), tl.float32)
    bias = tl.zeros((B,), tl.float32)
    for k in range(debut, fin, 32):
        r = k + tl.arange(0, 32)
        g = tl.load(DY + i[:, None] + r[None, :] * N, (i[:, None] < N) & (r[None, :] < fin), 0.0)
        a = tl.load(X + r[:, None] * K + j[None, :], (j[None, :] < K) & (r[:, None] < fin), 0.0)
        acc = tl.dot(g, a, acc)
        bias += tl.sum(g.to(tl.float32), 1)
    if tl.program_id(1) == 0:
        tl.store(DB + e * N + i, bias.to(tl.bfloat16), i < N)
    tl.store(
        DW + (e * N + i[:, None]) * K + j[None, :], acc.to(tl.bfloat16), (i[:, None] < N) & (j[None, :] < K)
    )


class Lineaires(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, fin, *params):
        e = fin.numel()
        n, k = params[0].shape
        if k != x.shape[-1] or len(params) != 2*e or any(
            t.shape != ((n,) if i%2 else (n,k)) or not t.is_contiguous() or t.dtype != params[0].dtype
            for i,t in enumerate(params)
        ):
            raise ValueError("Dimensions incompatibles dans le groupe d’experts.")
        ptr = torch.tensor([p.data_ptr() for p in params], device=x.device, dtype=torch.long)
        y = x.new_empty((len(x), n))
        fp = params[0].dtype == torch.float32
        _gemm[(triton.cdiv(len(x), 32) + e, triton.cdiv(n, 64))](x, ptr, fin, y, e, k, n, fp, False, 32, 64)
        ctx.save_for_backward(x, fin, ptr, *params)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, fin, ptr, *params = ctx.saved_tensors
        dy = dy.contiguous()
        e = fin.numel()
        n, k = params[0].shape
        dx = torch.empty_like(x)
        dw = params[0].new_empty((e, n, k))
        db = params[0].new_empty((e, n))
        _gemm[(triton.cdiv(len(x), 32) + e, triton.cdiv(k, 64))](
            dy, ptr, fin, dx, e, n, k, dw.dtype == torch.float32, True, 32, 64
        )
        _poids[(triton.cdiv(n, 32), triton.cdiv(k, 32), e)](x, dy, fin, dw, db, k, n, 32)
        return dx, None, *(p for paire in zip(dw.unbind(), db.unbind()) for p in paire)


def experts(tokens, indices, poids, modules):
    ids, ordre = indices.flatten().sort()
    lignes = ordre // indices.size(-1)
    fin = torch.searchsorted(ids, torch.arange(1, len(modules) + 1, device=ids.device), out_int32=True)
    h = tokens[lignes].bfloat16()
    for i in (0, 2):
        params = [p for m in modules for p in (m[i].weight, m[i].bias)]
        h = Lineaires.apply(h, fin, *params)
        if i == 0:
            h = torch.nn.functional.gelu(h)
    out = torch.zeros_like(tokens)
    return out.index_add_(0, lignes, h.to(tokens.dtype) * poids.flatten()[ordre, None].to(tokens.dtype))


@triton.jit
def _pages(
    PTR,
    Y,
    D: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    NB: tl.constexpr,
    BITS: tl.constexpr,
    B: tl.constexpr,
):
    page = tl.program_id(1)
    i = tl.program_id(0) * B + tl.arange(0, B)
    ok = i < H * T * D
    scales = tl.load(PTR + 2 * page + 1).to(tl.pointer_type(tl.float32))
    if BITS == 4:
        data = tl.load(PTR + 2 * page).to(tl.pointer_type(tl.uint8))
        z = tl.load(data + i // 2, ok, 0).to(tl.int32)
        x = ((z >> ((i % 2) * 4)) & 15) - 7
    else:
        data = tl.load(PTR + 2 * page).to(tl.pointer_type(tl.int8))
        x = tl.load(data + i, ok, 0)
    s = tl.load(scales + i // D, ok, 0.0)
    j = (i // (T * D) * NB + page) * T * D + i % (T * D)
    tl.store(Y + j, x.to(tl.float32) * s, ok)


def pages(paires, dtype, bits):
    paires = [(z.contiguous(), s.contiguous()) for z, s in paires]
    x = paires[0][0]
    _, h, t, _ = x.shape
    d = paires[0][0].size(-1) * (2 if bits == 4 else 1)
    nb = len(paires)
    ptr = torch.tensor([v.data_ptr() for paire in paires for v in paire], device=x.device, dtype=torch.long)
    y = torch.empty((1, h, nb * t, d), device=x.device, dtype=dtype)
    _pages[(triton.cdiv(h * t * d, 256), nb)](ptr, y, d, t, h, nb, bits, 256)
    return y


@triton.jit
def _decoder(
    Q,
    K,
    V,
    PTR,
    Y,
    L,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    NB: tl.constexpr,
    BITS: tl.constexpr,
    B: tl.constexpr,
):
    # Softmax en ligne sur les pages sélectionnées et la fenêtre locale.
    h = tl.program_id(0)
    kv = h // GROUP
    d = tl.arange(0, B)
    q = tl.load(Q + h * D + d, d < D, 0.0).to(tl.float32)
    maxi = -float("inf")
    den = 0.0
    acc = tl.zeros((B,), tl.float32)
    for p in range(0, NB + 1):
        nb = tl.where(p < NB, PAGE, L)
        for t in range(0, nb, 32):
            i = t + tl.arange(0, 32)
            index = (kv * nb + i[:, None]) * D + d[None, :]
            mask = (i[:, None] < nb) & (d[None, :] < D)
            if p == NB:
                k = tl.load(K + index, mask, 0.0).to(tl.float32)
                v = tl.load(V + index, mask, 0.0).to(tl.float32)
            else:
                sk = tl.load(PTR + p * 4 + 1).to(tl.pointer_type(tl.float32))
                sv = tl.load(PTR + p * 4 + 3).to(tl.pointer_type(tl.float32))
                if BITS == 4:
                    pk = tl.load(PTR + p * 4).to(tl.pointer_type(tl.uint8))
                    pv = tl.load(PTR + p * 4 + 2).to(tl.pointer_type(tl.uint8))
                    shift = (d % 2) * 4
                    zk = ((tl.load(pk + index // 2, mask, 0).to(tl.int32) >> shift[None, :]) & 15) - 7
                    zv = ((tl.load(pv + index // 2, mask, 0).to(tl.int32) >> shift[None, :]) & 15) - 7
                else:
                    pk = tl.load(PTR + p * 4).to(tl.pointer_type(tl.int8))
                    pv = tl.load(PTR + p * 4 + 2).to(tl.pointer_type(tl.int8))
                    zk = tl.load(pk + index, mask, 0)
                    zv = tl.load(pv + index, mask, 0)
                k = (
                    (zk.to(tl.float32) * tl.load(sk + kv * PAGE + i, i < PAGE, 0.0)[:, None])
                    .to(Q.dtype.element_ty)
                    .to(tl.float32)
                )
                v = (
                    (zv.to(tl.float32) * tl.load(sv + kv * PAGE + i, i < PAGE, 0.0)[:, None])
                    .to(Q.dtype.element_ty)
                    .to(tl.float32)
                )
            score = tl.where(i < nb, tl.sum(q[None, :] * k, 1) * (1.0 / tl.sqrt(float(D))), -float("inf"))
            nouveau = tl.maximum(maxi, tl.max(score, 0))
            ancien = tl.exp(maxi - nouveau)
            poids = tl.exp(score - nouveau)
            acc = acc * ancien + tl.sum(poids[:, None] * v, 0)
            den = den * ancien + tl.sum(poids, 0)
            maxi = nouveau
    tl.store(Y + h * D + d, acc / den, d < D)


def decoder(q, k, v, anciennes, bits):
    _, h, _, d = q.shape
    taille = anciennes[0][0][0].size(2)
    ptr = torch.tensor(
        [t.data_ptr() for page in anciennes for paire in page for t in paire],
        device=q.device,
        dtype=torch.long,
    )
    y = torch.empty_like(q, memory_format=torch.contiguous_format)
    _decoder[(h,)](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        ptr,
        y,
        k.size(2),
        h // k.size(1),
        d,
        taille,
        len(anciennes),
        bits,
        triton.next_power_of_2(d),
    )
    return y


@triton.jit
def _proj_rope(X, W, BIAS, Y, COS, SIN, N, T, H: tl.constexpr, KV: tl.constexpr):
    # Une tuile calcule les deux demi-têtes avant d’écrire Q/K déjà tournés.
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    h = tl.program_id(1)
    j = tl.arange(0, 32)
    a = tl.zeros((32, 32), tl.float32)
    b = tl.zeros((32, 32), tl.float32)
    for k in range(0, H * 2):
        r = k * 32 + tl.arange(0, 32)
        x = tl.load(X + i[:, None] * H * 64 + r[None, :], i[:, None] < N, 0.0).to(tl.bfloat16)
        p = W + (h * 64 + j[None, :]) * H * 64 + r[:, None]
        a = tl.dot(x, tl.load(p).to(tl.bfloat16), a)
        b = tl.dot(x, tl.load(p + 32 * H * 64).to(tl.bfloat16), b)
    u = (a + tl.load(BIAS + h * 64 + j).to(tl.bfloat16)[None, :]).to(tl.bfloat16)
    v = (b + tl.load(BIAS + h * 64 + j + 32).to(tl.bfloat16)[None, :]).to(tl.bfloat16)
    if h < H + KV:
        idx = (i[:, None] % T) * 32 + j[None, :]
        c = tl.load(COS + idx)
        s = tl.load(SIN + idx)
        m = u * c - v * s
        n = u * s + v * c
    else:
        m = u
        n = v
    out = Y + i[:, None] * (H + 2 * KV) * 64 + h * 64 + j[None, :]
    tl.store(out, m, i[:, None] < N)
    tl.store(out + 32, n, i[:, None] < N)


class ProjectionRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, h, kv, offset, base, facteur):
        n = x.size(0) * x.size(1)
        t = x.size(1)
        freq = 1.0 / (base ** (torch.arange(32, device=x.device, dtype=torch.float32) / 32))
        angles = torch.outer(
            torch.arange(offset, offset + t, device=x.device, dtype=torch.float32) / facteur, freq
        )
        c, s = angles.cos().bfloat16(), angles.sin().bfloat16()
        y = x.new_empty((*x.shape[:2], w.size(0)), dtype=torch.bfloat16)
        _proj_rope[(triton.cdiv(n, 32), h + 2 * kv)](x, w, b, y, c, s, n, t, h, kv, enable_fp_fusion=False)
        ctx.save_for_backward(x, w, c, s)
        ctx.h = h + kv
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, c, s = ctx.saved_tensors
        g = dy[:, :, : ctx.h * 64].reshape(*dy.shape[:2], ctx.h, 64)
        u, v = g.chunk(2, -1)
        c, s = c[None, :, None, :], s[None, :, None, :]
        qk = torch.cat((u * c + v * s, v * c - u * s), -1)
        grad = torch.cat((qk.flatten(2), dy[:, :, ctx.h * 64 :]), -1).flatten(0, 1)
        dx = (grad @ w.bfloat16()).view_as(x)
        dw = grad.T @ x.flatten(0, 1).bfloat16()
        return dx, dw, grad.sum(0), None, None, None, None, None
