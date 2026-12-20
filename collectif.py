"""Décision collective facultative. Seule la tête d'arbitrage est ajustée."""

import json
import math
from uuid import uuid4

import os
import torch
from torch import nn
from torch.nn import functional as F

from config import BOS, PAD, UNK

EXCLUS = (PAD, BOS, UNK)
VERSION = 1


def revision(f):
    st = f.stat()
    return [st.st_mtime_ns, st.st_size, st.st_ino]


def fichier(f):
    return f.with_name(f.name + ".collectif.json")


def lire(f, rev=None):
    try:
        data = json.loads(fichier(f).read_text())
        if data.get("version") == VERSION and data.get("revision") == (
            rev or revision(f)
        ):
            return data
    except (OSError, ValueError, AttributeError):
        pass
    return None


def enregistrer(f, rev, data):
    dest = fichier(f)
    tmp = dest.with_name(dest.name + uuid4().hex)
    try:
        tmp.write_text(
            json.dumps(dict(data, revision=rev, version=VERSION), allow_nan=False)
        )
        if revision(f) != rev:
            raise ValueError(
                "Le checkpoint a changé pendant la calibration. Recommence sur le nouveau pas."
            )
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def conclusion(model, i, h, k, complet=False):
    logits = model.projeter_vocab(i, h).float()
    logits[..., list(EXCLUS)] = -torch.inf
    p = logits.softmax(-1)
    v, ids = p.topk(min(k, p.size(-1) - len(EXCLUS)), -1)
    avis = ids.int(), v, torch.special.entr(p).sum(-1)
    return (*avis, p) if complet else avis


def transmettre(model, h, historique):
    """Résumé causal des distributions précédentes à la même position."""
    somme = 0
    for ids, v, *_ in historique:
        w = v / v.sum(-1, keepdim=True).clamp_min(1e-12)
        # Embedding bag évite un temporaire [temps, candidats, largeur].
        somme = somme + F.embedding_bag(
            ids.flatten(0, -2).long(),
            model.token.weight,
            per_sample_weights=w.flatten(0, -2).to(h.dtype),
            mode="sum",
        ).view_as(h)
    retour = F.normalize(somme.float(), dim=-1) * h.float().norm(dim=-1, keepdim=True)
    return h + 0.05 * retour.to(h.dtype)


def signaux(ids, v, entropie, n):
    # [positions, étages, candidats]. Aucune information d'un étage futur.
    gagnants = ids[..., 0]
    accord = (gagnants[:, :, None] == gagnants[:, None, :]).float().mean(-1)
    rang = torch.arange(ids.size(1), device=v.device).expand_as(accord) / max(1, n - 1)
    return torch.stack(
        (
            v[..., 0],
            v[..., 0] - v[..., min(1, v.size(-1) - 1)],
            v.sum(-1),
            entropie / 10,
            accord,
            rang,
            torch.full_like(rang, ids.size(1) / n),
        ),
        dim=-1,
    )


def tete(x, p):
    return F.linear(torch.tanh(F.linear(x, p[0], p[1])), p[2], p[3]).squeeze(-1)


def melanger(ids, v, w, complet):
    # Le reclassement conserve la masse des candidats. Tout le reste est intact.
    p = complet.scatter(-1, ids.long(), v)
    return torch.bmm(w.unsqueeze(1), p).squeeze(1)


def cible(ids, v, y, original):
    hit = ids == y[:, None, None]
    return torch.where(hit.any(-1), (hit * v).sum(-1), original)


def indicateurs(ids, v, w):
    top = ids[..., 0]
    consensus = (top == top[:, :1]).float().mean(1)
    return torch.stack(
        (
            torch.ones_like(consensus),
            consensus,
            v[..., 0].amax(1),
            (v[..., 0] * w).sum(1),
            w.amax(1),
        ),
        1,
    )


class Observations(list):
    """Reprojeter par tranches évite de stocker positions × étages × vocabulaire."""

    def decisions(self, ids, v, w, lignes=slice(None)):
        n = ids.size(1)
        lot = max(1, min(128, 2**22 // (n * len(self.table))))
        choix = []
        z = self.z[lignes, :n]
        for x, a, b, c in zip(
            z.split(lot), ids.split(lot), v.split(lot), w.split(lot), strict=True
        ):
            logits = F.linear(x, self.table).float()
            logits[..., list(EXCLUS)] = -torch.inf
            choix.append(melanger(a, b, c, logits.softmax(-1)).argmax(-1))
        return torch.cat(choix)


def ajuster(ids, v, e, y, obs, coupure, etat=None):
    """Apprentissage sur le début uniquement. Le dernier bloc reste hors ajustement."""
    n = ids.size(1)
    if etat:
        params = etat["params"]
    else:
        vrai = obs.vrai
        # Initialisation locale, sans perturber le générateur du Studio.
        rng = torch.Generator().manual_seed(19)
        params = [
            nn.Parameter(torch.randn(shape, generator=rng).to(ids.device) * 0.15)
            for shape in ((12, 7), (12,), (1, 12), (1,))
        ]
        opt = torch.optim.AdamW(params, lr=0.025)
        exemples = []
        for j in range(2, n + 1):
            a, b = ids[:coupure, :j], v[:coupure, :j]
            exemples.append((signaux(a, b, e[:coupure, :j], n), vrai[:coupure, :j]))
        for pas in range(100):
            x, t = exemples[-1 if pas % 2 else (pas // 2) % len(exemples)]
            poids = tete(x, params).softmax(-1)
            perte = (
                -(poids * t).sum(-1).clamp_min(1e-12).log().mean()
                + 0.01 * poids.square().sum(-1).mean()
            )
            opt.zero_grad()
            perte.backward()
            opt.step()
        params = [p.detach() for p in params]
    complet = tete(signaux(ids, v, e, n), params).softmax(-1)
    choix = obs.decisions(ids, v, complet)
    # Estimer le gain de précision en poursuivant le calcul, par préfixe.
    gains = {}
    s = slice(coupure, None)
    adaptatif = choix[s].clone()
    sortis = torch.zeros_like(adaptatif, dtype=torch.bool)
    sorties = [0] * n
    for j in range(2, n):
        a, b = ids[:coupure, :j], v[:coupure, :j]
        w = tete(signaux(a, b, e[:coupure, :j], n), params).softmax(-1)
        design = indicateurs(a, b, w).double()
        delta = (choix[:coupure] == y[:coupure]).double() - (
            obs.decisions(a, b, w, slice(coupure)) == y[:coupure]
        ).double()
        coef = torch.linalg.solve(
            design.T @ design + torch.eye(5, device=design.device) * 0.25,
            design.T @ delta,
        )
        gains[str(j)] = coef.tolist()
        a, b = ids[s, :j], v[s, :j]
        w = tete(signaux(a, b, e[s, :j], n), params).softmax(-1)
        sortir = ~sortis & ((indicateurs(a, b, w) @ coef.float()) <= 0)
        if sortir.any():
            adaptatif[sortir] = obs.decisions(
                a[sortir],
                b[sortir],
                w[sortir],
                torch.arange(coupure, len(y), device=y.device)[sortir],
            )
            sorties[j - 1] = int(sortir.sum())
            sortis |= sortir
    bons = ids[s, :, 0] == y[s, None]
    final = bons[:, -1]
    arbitre = choix[s] == y[s]
    vote = obs.decisions(ids[s], v[s], torch.full_like(complet[s], 1 / n), s) == y[s]

    def taux(a):
        return float(a.float().mean())

    bilan = dict(
        apprentissage=coupure,
        validation=len(y) - coupure,
        dernier=taux(final),
        vote=taux(vote),
        arbitre=taux(arbitre),
        recuperes=int((arbitre & ~final).sum()),
        perdus=int((~arbitre & final).sum()),
        oracle=taux(bons.any(1)),
        etages=[
            dict(
                precision=taux(bons[:, i]),
                poids=taux(complet[s, i]),
                corrige=int((bons[:, i] & ~bons[:, max(0, i - 1)]).sum()),
                degrade=int((~bons[:, i] & bons[:, max(0, i - 1)]).sum()),
            )
            for i in range(n)
        ],
    )
    if n > 2:
        sorties[-1] = int((~sortis).sum())
        bilan.update(
            adaptatif=taux(adaptatif == y[s]),
            anticipations=int(sortis.sum()),
            sorties=sorties,
            taux_sortie=taux(sortis),
        )
    return dict(params=[p.tolist() for p in params], gains=gains, bilan=bilan, etages=n)


def reclasser(ids, v, analyses, table, params):
    """Chaque candidat interroge les analyses causales des étages à cette position."""
    q, k, val = params
    taille = q.size(0)
    h = F.layer_norm(analyses.float(), (table.size(1),))
    mots = F.embedding(ids.flatten(1).long(), table).float()
    requetes = F.linear(F.layer_norm(mots, (table.size(1),)), q)
    cles, valeurs = F.linear(h, k), F.linear(h, val)
    attention = (requetes @ cles.transpose(1, 2) / taille**0.5).softmax(-1)
    contexte = attention @ valeurs
    correction = (requetes * contexte).sum(-1).view_as(v) / taille**0.5
    # Préserver la masse hors Top-K et borner l'effet du petit calibrage.
    scores = v * torch.exp(torch.tanh(correction))
    return scores * (
        v.sum(-1, keepdim=True) / scores.sum(-1, keepdim=True).clamp_min(1e-20)
    )


def ajuster_contexte(
    data, observations, analyses, table, coupure, taille, progression, etat=None
):
    if taille not in (16, 32, 64):
        raise ValueError("Dimension d’attention attendue entre 16, 32 et 64.")
    ids, v, e, y = (torch.cat(t) for t in zip(*observations))
    h = torch.cat(analyses)
    analyses.clear()
    poids = tete(
        signaux(ids, v, e, ids.size(1)),
        [torch.tensor(p, device=ids.device) for p in data["params"]],
    ).softmax(-1)
    rng = torch.Generator().manual_seed(19)
    d = table.size(1)
    params = [
        nn.Parameter(
            torch.randn(taille, d, generator=rng).to(ids.device) * (0.3 / d**0.5)
        )
        for _ in range(3)
    ]
    opt = torch.optim.AdamW(params, lr=0.002)
    # Borner les embeddings temporaires, même pour les modèles INT4 larges.
    lot = max(1, min(32, 2**21 // (ids.size(1) * ids.size(2) * d)))
    if etat:
        params = etat["attention"]
    for i in range(0 if etat else 120):
        if i % 30 == 0:
            progression(f"Attention croisée sur {ids.device} · mise à jour {i + 1}/120")
        idx = torch.randint(coupure, (lot,), generator=rng).to(ids.device)
        v2 = reclasser(ids[idx], v[idx], h[idx], table, params)
        proba = (poids[idx] * cible(ids[idx], v2, y[idx], observations.vrai[idx])).sum(
            -1
        )
        perte = -proba.clamp_min(1e-12).log().mean()
        opt.zero_grad()
        perte.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    with torch.no_grad():
        s = slice(coupure, None)
        scores = torch.cat(
            [
                reclasser(
                    ids[b : b + lot], v[b : b + lot], h[b : b + lot], table, params
                )
                for b in range(coupure, len(y), lot)
            ]
        )

        def evaluer(probas):
            justes = observations.decisions(ids[s], probas, poids[s], s) == y[s]
            p = (poids[s] * cible(ids[s], probas, y[s], observations.vrai[s])).sum(-1)
            return justes, float(-p.clamp_min(1e-12).log2().mean())

        avant, bits = evaluer(v[s])
        apres, bits_ctx = evaluer(scores)
        data["attention"] = [p.tolist() for p in params]
        data["bilan"].update(
            contextuel=float(apres.float().mean()),
            dimension=taille,
            parametres_attention=3 * d * taille,
            bits_statistique=bits,
            bits_contextuel=bits_ctx,
            recuperes_contexte=int((apres & ~avant).sum()),
            perdus_contexte=int((avant & ~apres).sum()),
        )


@torch.no_grad()
def observer(model, blocs, k, memoire, progression, analyses=None):
    observations = Observations()
    observations.table = model.token.weight.detach()
    zs, vrais = [], []
    for b, (x, y) in enumerate(blocs):
        progression(f"Lecture du bloc {b + 1} / {len(blocs)}")
        x, y = x.to(model.token.weight.device), y.to(model.token.weight.device)
        h = ctx = model.entree(x[None])
        hist = []
        etats = []
        projections, cibles = [], []
        for i in range(model.nb_etages):
            if i and memoire:
                h = transmettre(model, h, hist)
            h = model.executer_etage(i, h, ctx)
            *avis, p = conclusion(model, i, h, k, True)
            hist.append(tuple(avis))
            projections.append(model.normes_sortie[i](h)[0].detach())
            cibles.append(p[0].gather(1, y[:, None]).squeeze(1).detach())
            del p
            if analyses is not None:
                etats.append(h[0].detach().to(torch.bfloat16))
        valides = (y != PAD) & (y != BOS) & (y != UNK)
        if valides.any():
            zs.append(torch.stack(projections, 1)[valides])
            vrais.append(torch.stack(cibles, 1)[valides])
            if analyses is not None:
                analyses.append(torch.stack(etats, 1)[valides])
            observations.append(
                (*[torch.stack(z, 2)[0, valides] for z in zip(*hist)], y[valides])
            )
    if observations:
        observations.z, observations.vrai = torch.cat(zs), torch.cat(vrais)
    return observations


def calibrer(f, mode, options, texte=None, blocs=None, progression=lambda msg: None):
    rev = revision(f)
    appareil = options.get("appareil_calibration", "cpu")
    etat = None
    if options.get("continu") and texte is None:
        fichier = (
            f
            if mode != "int4"
            else f.parent / f"page-{json.loads(f.read_text())['generation']}-token.pt"
        )
        etat = torch.load(fichier, map_location="cpu", weights_only=True, mmap=os.name != "nt")[
            "jury_continu"
        ]
    cache = None
    try:
        if mode == "int4":
            from inference_pages import charger_pages

            (m, tok, _), cache, _ = charger_pages(f.parent, appareil, 0, 1, False)
        else:
            from evaluation import charger_inference

            m, tok, _ = charger_inference(f, mode, appareil)
        if m.nb_etages < 2 or m.vision:
            raise ValueError("Il faut un modèle texte à deux étages ou plus.")
        k = options["k"]
        if k not in (8, 16, 32, 64):
            raise ValueError("Choisis 8, 16, 32 ou 64 candidats.")
        if texte is not None:
            ids = torch.tensor(
                tok.encode(texte, add_special_tokens=False).ids[:8193], dtype=torch.long
            )
            taille = min(m.contexte, 128)
            blocs = [
                (ids[i : i + taille], ids[i + 1 : i + taille + 1])
                for i in range(0, len(ids) - taille, taille)
            ]
        blocs = [
            (x, y) for x, y in blocs if ((y != PAD) & (y != BOS) & (y != UNK)).any()
        ]
        if (
            len(blocs) < 4
            or sum(int(((y != PAD) & (y != BOS) & (y != UNK)).sum()) for x, y in blocs)
            < 512
        ):
            raise ValueError(
                "Il faut 512 cibles utilisables sur quatre blocs. Essaie un texte plus long."
            )
        analyses = [] if options.get("contextuel") else None
        table = m.token.weight.detach() if analyses is not None else None
        obs = observer(m, blocs, k, options["memoire"], progression, analyses)
        reference = None
        if options["memoire"]:
            reserve = blocs[len(blocs) * 4 // 5 :]
            temoin = observer(
                m, reserve, k, False, lambda msg: progression("Sans mémoire · " + msg)
            )
            reference = (
                torch.cat([a[:, -1, 0] == y for a, _, _, y in temoin])
                .float()
                .mean()
                .item()
            )
            del temoin
        del m
    finally:
        if cache is not None:
            cache.valeurs.clear()
    coupure = sum(len(o[-1]) for o in obs[: len(obs) * 4 // 5])
    progression("Ajustement de l’arbitre et comparaison sur les blocs réservés")
    data = ajuster(*(torch.cat(t) for t in zip(*obs)), obs, coupure, etat)
    if analyses is not None:
        ajuster_contexte(
            data,
            obs,
            analyses,
            table,
            coupure,
            options.get("dimension", 32),
            progression,
            etat,
        )
    if etat:
        data["bilan"].update(
            continu=etat["bilan"],
            apprentissage=etat["positions"],
            validation_controleur=coupure,
        )
    data["bilan"]["distribution_complete"] = True
    data["bilan"]["appareil_calibration"] = appareil
    if reference is not None:
        data["bilan"]["sans_memoire"] = reference
    data.update(k=k, memoire=options["memoire"], automatique=texte is None)
    progression("Sauvegarde de la calibration")
    enregistrer(f, rev, data)
    return data["bilan"]


class Decision:
    def __init__(self, model, options, data=None):
        self.model = model
        self.mode = options["mode"]
        self.n = model.nb_etages
        if model.vision or self.n < 2:
            raise ValueError(
                "La décision collective nécessite au moins deux étages texte."
            )
        device = model.token.weight.device
        self.k = options["k"]
        self.memoire = options["memoire"]
        self.seuil = options["seuil"]
        self.gains = {}
        self.params = None
        self.attention = None
        if self.mode == "adaptatif" and self.n < 3:
            raise ValueError("Il faut au moins trois étages pour anticiper la sortie.")
        if self.mode == "vote":
            poids = options.get("poids") or [1] * self.n
            if (
                len(poids) != self.n
                or any(not math.isfinite(x) or x < 0 for x in poids)
                or not math.isfinite(sum(poids))
                or sum(poids) <= 0
            ):
                raise ValueError(
                    "Donne un poids positif ou nul par étage, avec au moins un poids positif."
                )
            self.fixe = torch.tensor(poids, device=device, dtype=torch.float64)
            self.fixe = (self.fixe / self.fixe.sum()).float()[None]
        else:
            if not data or data["etages"] != self.n:
                raise ValueError("Calibre l’arbitre sur cette version du modèle.")
            self.k, self.memoire = data["k"], data["memoire"]
            self.params = [torch.tensor(p, device=device) for p in data["params"]]
            if self.mode == "contextuel":
                if not data.get("attention"):
                    raise ValueError(
                        "Active l’attention croisée dans la calibration puis calibre les deux arbitres."
                    )
                self.attention = [
                    torch.tensor(p, device=device, dtype=torch.float32)
                    for p in data["attention"]
                ]
            self.gains = {
                int(j): torch.tensor(g, device=device, dtype=torch.float32)
                for j, g in data["gains"].items()
            }
        self.poids = torch.zeros(self.n, device=device)
        self.nb = 0
        self.trace = []
        self.temoins = []

    def decider(self, hist, autoriser, distributions):
        j = len(hist)
        dernier = j == self.n
        if not dernier and not (
            self.mode == "adaptatif" and autoriser and j in self.gains
        ):
            return None
        a, b, e, *etats = [torch.stack([t[:, -1] for t in z], 1) for z in zip(*hist)]
        w = (
            self.fixe
            if self.params is None
            else tete(signaux(a, b, e, self.n), self.params).softmax(-1)
        )
        gain = None if dernier else (indicateurs(a, b, w) @ self.gains[j]).item()
        if gain is not None and gain > self.seuil:
            return None
        complet = torch.stack(distributions, 1)
        if self.attention is not None:
            temoin = melanger(a, b, w, complet)[0]
            self.temoins.append(torch.stack([temoin.argmax().float(), temoin.amax()]))
            del temoin
            b = reclasser(a, b, etats[0], self.model.token.weight, self.attention)
            ordre = b.argsort(-1, descending=True)
            a, b = a.gather(-1, ordre), b.gather(-1, ordre)
        p = melanger(a, b, w, complet)[0]
        self.poids[:j] += w[0]
        self.nb += 1
        # Garder les premiers choix sur le périphérique, une copie groupée en fin de réponse.
        meilleur = p.argmax()
        ligne = torch.stack([a[0, :, 0].float(), b[0, :, 0], w[0]], dim=1)
        self.trace.append(
            (
                torch.cat(
                    (
                        ligne,
                        torch.stack(
                            (
                                meilleur.float(),
                                p.gather(0, meilleur.view(1))[0],
                                p.new_zeros(()),
                            )
                        )[None],
                    )
                ),
                gain,
            )
        )
        return p.log()

    def echantillon(self, token):
        self.trace[-1][0][-1, 2] = token

    def bilan(self, tokenizer=None):
        def nom(token):
            if tokenizer is None:
                return str(token)
            return tokenizer.decode([token], skip_special_tokens=False) or f"#{token}"

        trace = []
        changements = 0
        if self.trace:
            lignes = iter(torch.cat([t for t, _ in self.trace]).tolist())
            for tenseur, gain in self.trace:
                avis = [next(lignes) for _ in range(len(tenseur) - 1)]
                choix, score, tire = next(lignes)
                changements += int(choix != avis[-1][0])
                trace.append(
                    dict(
                        choix=nom(int(choix)),
                        score=score,
                        tire=nom(int(tire)),
                        gain=gain,
                        avis=[[nom(int(t)), p, w] for t, p, w in avis],
                    )
                )
        if self.temoins:
            for t, (token, score) in zip(
                trace, torch.stack(self.temoins).tolist(), strict=True
            ):
                t.update(statistique=nom(int(token)), score_statistique=score)
        return dict(
            mode=self.mode,
            poids=(self.poids / max(1, self.nb)).tolist(),
            trace=trace,
            changements=changements,
            decisions=self.nb,
            k=self.k,
            memoire=self.memoire,
        )


def capturer(args, lots, validation=False):
    if (getattr(args, "collectif", None) or {}).get("continu") and not validation:
        return
    if not getattr(args, "collectif", None):
        return
    blocs = args.blocs_collectifs
    if len(blocs) >= 64:
        return
    for x, y, *_ in lots:
        if len(blocs) >= 64:
            return
        for a, b in zip(x[:64], y[:64]):
            for i in range(0, a.numel(), 128):
                if len(blocs) >= 64:
                    return
                z = b[i : i + 128].detach().cpu().clone()
                if z.ne(PAD).any():
                    blocs.append((a[i : i + 128].detach().cpu().clone(), z))


def finaliser(args, arret):
    if not getattr(args, "collectif", None):
        return
    from sauvegarde import chemin_checkpoint
    from suivi_collectif import publier_checkpoint, terminer

    pagine = getattr(args, "stockage", "standard") != "standard"
    try:
        for mode in args.modes:
            if arret.is_set():
                break
            try:
                f = (
                    args.out / "hierarchie.json"
                    if pagine
                    else chemin_checkpoint(args.out or args.resume, mode)
                )
                meta = json.loads((f if pagine else f.with_suffix(".json")).read_text())
                pas = meta["step"]
                publier_checkpoint(f, "int4" if pagine else mode, pas, final=True)
            except (OSError, ValueError, KeyError, IndexError) as exc:
                print("Arbitre non calibré ·", exc, flush=True)
            if pagine:
                break
    finally:
        terminer()
