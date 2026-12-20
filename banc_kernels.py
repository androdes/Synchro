"""Comparaison reproductible sur lots synthétiques. Aucun checkpoint modifié."""

import argparse
import gc
import json
import time
from types import SimpleNamespace
import torch

from modele import Modele, entrainer_etage
from optimiseurs import optimiser
from pilotage import installer, OPTIONS
from validation import entropie_supervisee


def mesurer(moteur, mode, ops, pas, seed=123):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    device = torch.device("cuda")
    m = Modele(
        8192, 256, width=192, layers=8, etages=4, experts=8, top_k=2, attention_config={"groupe": True}
    ).to(device)
    args = SimpleNamespace(moteur=moteur, adam8bit=False, liberer=True, lr=1e-4)
    opt = optimiser(m, m.parameters(), device, args, False)
    pilote = installer(m, dict(mode=mode, operations=list(ops)), device, opt)
    lots = torch.randint(4, 8192, (pas + 5, 4, 257), device=device)
    depart = time.perf_counter()
    for j, lot in enumerate(lots):
        if j == 5:
            torch.cuda.synchronize()
            t = time.perf_counter()
        x, y = lot[:, :-1], lot[:, 1:].flatten()
        for i, etage in enumerate(m.etages):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if not i:
                    ctx = h = m.entree(x)
                h = m.entree_etage(i, h, ctx)
                h, aux = entrainer_etage(etage, h, False)
                loss = entropie_supervisee(h, (slice(None), y), m.normes_sortie[i], m.token.weight)
            (loss + 0.01 * aux).backward()
            opt.step()
            h = h.detach()
    torch.cuda.synchronize()
    duree = time.perf_counter() - t
    return dict(
        moteur=moteur,
        mode=mode,
        operations=list(ops),
        pas=pas,
        seed=seed,
        debit=round(pas * 1024 / duree),
        pic_mio=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        perte=round(loss.item(), 6),
        amorcage_s=round(t - depart, 3),
        details=pilote.bilan() if pilote else {},
    )


@torch.no_grad()
def inference():
    from contexte_long import compacter, deplier
    from pilotage import chrono
    from kernels_cuda import decoder
    from statistics import median

    torch.manual_seed(19)
    for bits in (4, 8):

        def rand(h, t):
            return torch.randn(1, h, t, 64, device="cuda", dtype=torch.bfloat16)

        q, k, v = rand(16, 1), rand(2, 2048), rand(2, 2048)
        pages = [tuple(compacter(rand(2, 256), bits) for _ in range(2)) for p in range(4)]
        f = lambda j, z: torch.cat([deplier(page[j], "cuda", q.dtype) for page in pages] + [z], 2)
        ref = lambda: torch.nn.functional.scaled_dot_product_attention(q, f(0, k), f(1, v), enable_gqa=True)
        direct = lambda: decoder(q, k, v, pages, bits)
        torch.testing.assert_close(ref(), direct(), rtol=0.01, atol=0.002)
        print(
            json.dumps(
                dict(cache_bits=bits, ms=[median(chrono(fn) for _ in range(5)) for fn in (ref, direct)])
            )
        )
    m = Modele(64, 512, width=256, layers=1, etages=1, attention_config={"kv_heads": 2}).cuda().bfloat16()
    x = rand(4, 256).reshape(1, 256, 256)
    f = lambda: m.etages[0][0].attention(x)
    f()
    reference = median(chrono(f) for _ in range(5))
    pilote = installer(m, {"mode": "optimise"}, "cuda")
    f()
    print(
        json.dumps(
            dict(attention_ms=[reference, median(chrono(f) for _ in range(5))], erreurs=pilote.erreurs)
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pas", type=int, default=20)
    cli.add_argument("--repetitions", type=int, default=1)
    cli.add_argument("--detail", action="store_true")
    cli.add_argument(
        "--inference", action="store_true", help="Chronométrer les pages KV et la projection QKV"
    )
    args = cli.parse_args()
    if args.inference:
        inference()
        raise SystemExit
    if min(args.pas, args.repetitions) < 1:
        cli.error("Nombre de pas et répétitions strictement positifs.")
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__)), flush=True)
    variantes = [("standard", ()), ("optimise", OPTIONS), ("adaptatif", OPTIONS)]
    for i in range(args.repetitions):
        for moteur in ("lion4", "adamw", "hybride8"):
            for mode, ops in variantes if i % 2 == 0 else variantes[::-1]:
                print(json.dumps(mesurer(moteur, mode, ops, args.pas)), flush=True)
    if args.detail:
        for op in OPTIONS:
            if op != "pages":
                print(
                    json.dumps(mesurer("lion4" if op == "lion4" else "adamw", "optimise", [op], args.pas)),
                    flush=True,
                )
