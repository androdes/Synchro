"""Fonctions de perte, métriques et évaluation sur N étages."""
from contextlib import contextmanager
from itertools import islice
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from config import PAD
from donnees import construire_lot, images_lot
from optimiseurs import modules_residents

def entropie(logits, y, reduction="mean"):
    logits, y = logits.flatten(0, -2), y.flatten()
    chunk_size = 512
    if y.numel() <= chunk_size:
        return F.cross_entropy(logits.float(), y, ignore_index=PAD, reduction=reduction)
    if reduction not in ("sum", "mean", "none"):
        raise ValueError(f"Réduction de l’entropie inconnue : {reduction}")

    reduction_tranche = "none" if reduction == "none" else "sum"
    pertes = [
        F.cross_entropy(tranche.float(), cibles, ignore_index=PAD, reduction=reduction_tranche)
        for tranche, cibles in zip(logits.split(chunk_size), y.split(chunk_size), strict=True)
    ]
    if reduction == "none":
        return torch.cat(pertes)
    total = torch.stack(pertes).sum()
    return total / (y != PAD).sum() if reduction == "mean" else total


def supervision(y, device):
    cibles = y.flatten()
    positions = (cibles != PAD).nonzero(as_tuple=True)[0]
    if positions.numel() == cibles.numel():
        return slice(None), cibles.to(device)
    return positions.to(device), cibles[positions].to(device)


def entropie_supervisee(h, selection, norme, vocab, reduction="mean"):
    positions, cibles = selection
    if not cibles.numel():
        vide = h.reshape(-1)[:0]
        return vide if reduction == "none" else vide.sum()
    h = norme(h.flatten(0, 1)[positions])

    def perte_projection(entree, poids, y, operation):
        logits = F.linear(entree, poids)
        pilote=getattr(norme,"pilote",None)
        if pilote and pilote.actif("entropie",logits) and logits.size(1)<=32768 and logits.is_contiguous():
            pertes=pilote.executer("entropie",(norme.numero,*logits.shape,str(logits.dtype)),
                lambda: F.cross_entropy(logits.float(),y,reduction="none"),
                lambda: pilote.cuda.Entropie.apply(logits,y))
            return pertes.mean() if operation=="mean" else pertes.sum() if operation=="sum" else pertes
        return F.cross_entropy(logits.float(), y, ignore_index=PAD, reduction=operation)

    # La projection et le calcul FP32 doivent tenir dans la même micro-tranche.
    # Sur CUDA, limiter chaque matrice de logits FP32 à 128 Mio pour les
    # vocabulaires usuels. Garder la taille historique sur CPU.
    taille = max(256, min(1024, (128 * 1024**2) // (4 * vocab.size(0)))) if h.is_cuda else 256
    if cibles.numel() <= taille:
        return perte_projection(h, vocab, cibles, reduction)
    if reduction not in ("sum", "mean", "none"):
        raise ValueError(f"Réduction de l’entropie inconnue : {reduction}")
    operation = "none" if reduction == "none" else "sum"
    gradients = torch.is_grad_enabled() and (h.requires_grad or vocab.requires_grad)
    pertes = []
    for entree, y in zip(h.split(taille), cibles.split(taille), strict=True):
        if gradients:
            # Au backward, recalcule la tranche au lieu de conserver ses log-probabilités.
            perte = checkpoint(perte_projection, entree, vocab, y, operation,
                                use_reentrant=False, preserve_rng_state=False)
        else:
            perte = perte_projection(entree, vocab, y, operation)
        pertes.append(perte)
    if reduction == "none":
        return torch.cat(pertes)
    total = torch.stack(pertes).sum()
    return total / (cibles != PAD).sum() if reduction == "mean" else total


def synchroniser(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

@contextmanager
def observer_charge(routeurs, device):
    charges = []
    for routeur in routeurs:
        if routeur is None:
            charges.append(None)
        else:
            routeur.observe = True
            charges.append(torch.zeros(len(routeur.experts), dtype=torch.long, device=device))
    try:
        yield charges
    finally:
        for routeur in routeurs:
            if routeur is not None:
                routeur.observe = False
                routeur.routes = None


def compter_routes(routeur, compte, y):
    if compte is not None:
        valides = (y != PAD).unsqueeze(-1).expand_as(routeur.routes)
        compte.scatter_add_(0, routeur.routes.reshape(-1), valides.reshape(-1).long())


def pourcentages_charges(bilan, charges):
    pourcentages = []
    for compte in charges:
        if compte is None:
            pourcentages.append(None)
        else:
            total = max(1, sum(compte))
            pourcentages.append([100 * n / total for n in compte])
    bilan["charge_experts_etages"] = pourcentages
    derniere = next((charge for charge in reversed(pourcentages) if charge is not None), None)
    if derniere is not None:
        bilan["charge_experts"] = derniere
    return bilan


@torch.no_grad()
def valider(model, table, lots, nb_octets, device, offload=False, etage_actif=-1, opt=None, taille_paquet=1):
    if etage_actif >= 0:
        return valider_phase(model, table, lots, nb_octets, device, etage_actif, opt, taille_paquet)
    n_etages = model.nb_etages
    pertes = torch.zeros(n_etages, device=device)
    derniers = [next(iter(reversed(model.routeurs(i))), None) for i in range(n_etages)]
    asymetrique = any(len(set(profil)) > 1 for profil in
                      (model.experts_etages, model.couches_etages, model.top_k_etages))
    if not asymetrique:
        dernier = max((i for i, r in enumerate(derniers) if r is not None), default=-1)
        derniers = [r if i == dernier else None for i, r in enumerate(derniers)]

    if offload:
        model.cpu()
        model.token.to(device)
        model.normes_sortie.to(device)
        if model.vision:
            model.projecteur_vision.to(device)

    with observer_charge(derniers, device) as charges:
        for indices, largeur in lots:
            x, y = construire_lot(table, indices, largeur)
            selection = supervision(y, device)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                contexte = model.entree(x, images_lot(table, indices))
                h = contexte
                for e in range(n_etages):
                    if offload:
                        model.etages[e].to(device)
                    h = model.executer_etage(e, h, contexte)
                    pertes[e] += entropie_supervisee(h, selection, model.normes_sortie[e], model.token.weight, "sum")
                    compter_routes(derniers[e], charges[e], y)
                    if offload:
                        model.etages[e].cpu()

    if offload:
        torch.cuda.empty_cache()
    else:
        model.to(device)

    return bilan_validation(pertes.tolist(), nb_octets, charges=[
        c.tolist() if c is not None else None for c in charges])


@torch.no_grad()
def valider_phase(model, table, lots, nb_octets, device, etage, opt, taille_paquet):
    bloc, norme = model.etages[etage], model.normes_sortie[etage]
    modules = (model.token, bloc, norme)
    modes = [module.training for module in modules]
    routeurs = model.routeurs(etage)
    routeur = routeurs[-1] if routeurs else None
    charge = torch.zeros(len(routeur.experts), device=device) if routeur else None
    perte = torch.zeros((), device=device)
    for module in modules:
        module.eval()
    if routeur is not None:
        routeur.observe = True
    try:
        lots = iter(lots)
        while paquet := [construire_lot(table, ind, larg) for ind, larg in islice(lots, taille_paquet)]:
            prefixe = model.prefixe_phase([x for x, _ in paquet], etage, device)
            with modules_residents(modules, device, opt, moments=False):
                for i, (x, y) in enumerate(paquet):
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        h = model.entree_phase(x.to(device), etage, *prefixe[i])
                        prefixe[i] = None
                        h = bloc(h)
                        perte += entropie_supervisee(h, supervision(y, device), norme, model.token.weight, "sum")
                        if charge is not None:
                            choix = routeur.routes[y.to(device) != PAD]
                            charge += F.one_hot(choix, len(charge)).sum(dim=(0, 1))
    finally:
        for module, mode in zip(modules, modes, strict=True):
            module.train(mode)
        if routeur is not None:
            routeur.observe = False
            routeur.routes = None
    bpb = perte.item() / (nb_octets * math.log(2))
    pertes = [None] * model.nb_etages
    pertes[etage] = bpb
    bilan = dict(validation_bpb=bpb, bloc_a_bpb=pertes[0], pertes_etages=pertes, etage_actif=etage)
    charges = [None] * model.nb_etages
    if charge is not None:
        charges[etage] = charge.tolist()
    return pourcentages_charges(bilan, charges)


def bilan_validation(pertes, nb_octets, charge=None, *, charges=None):
    bpb_etages = [p / (nb_octets * math.log(2)) for p in pertes]
    bilan = dict(validation_bpb=bpb_etages[-1], bloc_a_bpb=bpb_etages[0], pertes_etages=bpb_etages)
    if charges is None:
        if charge is None:
            return bilan
        charges = [None] * (len(pertes) - 1) + [charge]
    return pourcentages_charges(bilan, charges)


@torch.inference_mode()
def valider_distant(model, pipeline, table, lots, nb_octets, device, step):
    pipeline.synchroniser()
    pertes = [0.0] * model.nb_etages
    charges = [None] * model.nb_etages
    routeur = next(iter(reversed(model.routeurs(0))), None)
    with observer_charge([routeur], device) as compte_maitre:
        for i, (indices, largeur) in enumerate(lots):
            x, y = construire_lot(table, indices, largeur)
            selection = supervision(y, device)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                ctx = model.entree(x, images_lot(table, indices))
                h = model.executer_etage(0, ctx, ctx)
                compter_routes(routeur, compte_maitre[0], y)
                pertes[0] += entropie_supervisee(h, selection, model.normes_sortie[0], model.token.weight, "sum").item()
            charge_reseau = dict(step=step, h=h.to(device="cpu", dtype=torch.bfloat16),
                                 contexte=ctx.to(device="cpu", dtype=torch.bfloat16), y=y.cpu(),
                                 fin=i + 1 == len(lots))
            if i == 0:
                charge_reseau["vocab"] = model.token.weight.to(device="cpu", dtype=torch.bfloat16)
            retour = pipeline.valider(charge_reseau)
            for e, perte in enumerate(retour["pertes"], 1):
                pertes[e] += perte
            deltas = retour.get("charges_etages", [None] * (model.nb_etages - 2) + [retour.get("charge")])
            for e, delta in enumerate(deltas, 1):
                if delta is not None:
                    precedent = charges[e] or [0] * len(delta)
                    charges[e] = [a + b for a, b in zip(precedent, delta, strict=True)]
    if compte_maitre[0] is not None:
        charges[0] = compte_maitre[0].tolist()
    return bilan_validation(pertes, nb_octets, charges=charges)
