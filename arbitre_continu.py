"""Apprentissage détaché sur les sorties du paquet courant, sans rejouer les étages."""

import torch
from torch import nn
from torch.nn import functional as F
from collectif import EXCLUS, cible, reclasser, signaux, tete


def actif(options):
    return bool(options and options.get("continu"))


def reserve(options, largeur, vocab, etages, paquet):
    if not actif(options):
        return 0
    d, k, b = options.get("dimension", 32), options["k"], options.get("positions", 128)
    micro = min(b, max(1, 2**21 // (etages * k * largeur)))
    return (
        20 * (3 * largeur * d + 109)
        + paquet * b * etages * 2 * largeur
        + micro * (16 * vocab + etages * k * (12 * largeur + 24 * d + 8 * etages))
        + b * etages * (8 * k + 4)
    )


class Continu:
    def __init__(self, options, largeur, device, etat=None):
        self.o = options
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.dim = options.get("dimension", 32)
        self.b = options.get("positions", 128)
        self.k = options["k"]
        self.pas = self.positions = self.tirages = 0
        self.lots = {}
        self.normes = {}
        self.totaux = torch.zeros(3, device=device, dtype=torch.float64)
        rng = torch.Generator().manual_seed(19)
        self.params = [
            nn.Parameter((torch.randn(shape, generator=rng) * 0.15).to(device))
            for shape in ((12, 7), (12,), (1, 12), (1,))
        ]
        self.attention = [
            nn.Parameter(
                (
                    torch.randn(self.dim, largeur, generator=rng) * (0.3 / largeur**0.5)
                ).to(device)
            )
            for _ in range(3)
        ]
        self.opt = torch.optim.AdamW(
            [
                dict(params=self.params, lr=0.002),
                dict(params=self.attention, lr=0.0003),
            ],
            foreach=False,
        )
        self.repris = False
        if etat:
            if etat["dimension"] != self.dim:
                raise ValueError(
                    f"Pour reprendre l’arbitre, utilise la dimension {etat['dimension']}."
                )
            with torch.no_grad():
                for p, t in zip(
                    self.params + self.attention,
                    etat["params"] + etat["attention"],
                    strict=True,
                ):
                    p.copy_(t)
            self.opt.load_state_dict(etat["opt"])
            self.pas, self.positions = etat["pas"], etat["positions"]
            self.tirages = etat.get("tirages", self.pas)
            self.repris = True
        print(
            f"Arbitres en continu sur {device} · {self.pas} mises à jour restaurées",
            flush=True,
        )

    def bilan(self):
        nb, stat, ctx = self.totaux.tolist()
        return dict(
            mises_a_jour=self.pas,
            positions=self.positions + int(nb),
            appareil=str(self.device),
            repris=self.repris,
            dimension=self.dim,
            echantillon=self.b,
            bits_statistique=stat / nb if nb else None,
            bits_contextuel=ctx / nb if nb else None,
        )

    def etat(self):
        def copie(groupe):
            return [p.detach().cpu().clone() for p in groupe]

        from copy import deepcopy

        bilan = self.bilan()
        return dict(
            params=copie(self.params),
            attention=copie(self.attention),
            dimension=self.dim,
            opt=deepcopy(self.opt.state_dict()),
            tirages=self.tirages,
            pas=self.pas,
            positions=bilan["positions"],
            bilan=bilan,
        )

    @torch.no_grad()
    def prendre(self, m, k, i, h, y):
        if i == 0:
            # Tirage sans remise indépendant des graines du modèle et du routage.
            rng = torch.Generator(device=y.device).manual_seed(1973 + self.tirages)
            self.tirages += 1
            # Un indice par strate pour borner le coût, même à un million de tokens.
            b = min(y.numel(), self.b)
            bornes = torch.arange(b + 1, device=y.device) * y.numel() // b
            idx = (
                bornes[:-1]
                + (torch.rand(b, device=y.device, generator=rng) * bornes.diff()).long()
            )
            self.lots[k] = (idx, y.flatten()[idx].to(self.device), [])
        idx, _, liste = self.lots[k]
        liste.append(
            h.detach()
            .flatten(0, 1)
            .index_select(0, idx.to(h.device))
            .to(self.device, dtype=torch.bfloat16)
        )
        norme = m.normes_sortie[i]
        self.normes[i] = (
            norme.weight.detach().to(self.device, dtype=torch.float32, copy=True),
            norme.bias.detach().to(self.device, dtype=torch.float32, copy=True),
            norme.eps,
        )

    @torch.no_grad()
    def predire(self, h, table, t):
        sorties = []
        for i, z in enumerate(h.unbind(1)):
            a, b, eps = self.normes[i]
            z = F.layer_norm(z.float(), (z.size(-1),), a, b, eps)
            scores = F.linear(z.to(table.dtype), table).float()
            scores[:, list(EXCLUS)] = -torch.inf
            p = scores.softmax(-1)
            v, ids = p.topk(min(self.k, p.size(1) - len(EXCLUS)), dim=-1)
            sorties.append(
                (
                    ids.int(),
                    v,
                    torch.special.entr(p).sum(-1),
                    p.gather(1, t[:, None]).squeeze(1),
                )
            )
        return [torch.stack(t, 1) for t in zip(*sorties)]

    def apprendre(self, m, k):
        _, y, liste = self.lots.pop(k)
        if len(liste) < 2:
            return
        table = m.token.weight.detach()
        if table.device != self.device:
            raise RuntimeError("La table doit rester sur le périphérique de l’arbitre.")
        h = torch.stack(liste, 1)
        n = h.size(1)
        micro = max(1, 2**21 // (n * self.k * h.size(-1)))
        self.opt.zero_grad(set_to_none=True)
        valide = ~torch.isin(y, y.new_tensor(EXCLUS))
        nb = valide.sum()
        denom = nb.clamp_min(1)
        pertes = []
        with torch.enable_grad(), torch.autocast(self.device.type, enabled=False):
            for x, t, ok in zip(h.split(micro), y.split(micro), valide.split(micro)):
                ids, v, e, original = self.predire(x, table, t)
                w = tete(signaux(ids, v, e, m.nb_etages), self.params).softmax(-1)
                v2 = reclasser(ids, v, x, table, self.attention)

                def bits(probas, poids):
                    p = (poids * cible(ids, probas, t, original)).sum(-1)
                    return -(p.clamp_min(1e-12).log2() * ok).sum()

                ref = bits(v, w)
                ctx = bits(v2, w.detach())
                (
                    (ref + ctx + 0.01 * (w.square().sum(-1) * ok).sum()) / denom
                ).backward()
                pertes.append(torch.stack([ref.detach(), ctx.detach()]))
            # Éviter la décroissance des poids sur un lot entièrement masqué.
            if not nb.item():
                return
            nn.utils.clip_grad_norm_(
                self.params + self.attention, 1.0, error_if_nonfinite=True
            )
            self.opt.step()
        self.pas += 1
        self.totaux[0] += nb
        self.totaux[1:] += torch.stack(pertes).sum(0)


def validation(args, val, plans):
    from donnees import construire_lot
    from collectif import capturer

    if actif(getattr(args, "collectif", None)):
        args.blocs_collectifs.clear()
        capturer(
            args,
            (construire_lot(val, idx, largeur) for idx, largeur in plans),
            validation=True,
        )
