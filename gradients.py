"""Frontières communes au moteur résident et aux experts paginés."""

import torch


def groupes(n, profondeur=1, rotation=False, paquet=0):
    if profondeur < 0 or n < 1:
        raise ValueError("Profondeur de gradient invalide.")
    d = min(n, profondeur or n)
    debut = paquet % d if rotation and d < n else 0
    return ([tuple(range(debut))] if debut else []) + [
        tuple(range(i, min(i + d, n))) for i in range(debut, n, d)
    ]


def objectif(pertes, routes, poids):
    # La régularisation des routeurs reste active même sans tête auxiliaire.
    if len(pertes) == 1:
        return pertes[0] + 0.01 * routes[0]
    return (pertes[-1] + poids * sum(pertes[:-1])) / (
        1 + poids * (len(pertes) - 1)
    ) + 0.01 * torch.stack(routes).mean()


def bilan(groupes, poids):
    return dict(groupes=groupes, auxiliaire=poids, profondeur=max(map(len, groupes)))


def verifier(args):
    local_requis = (
        args.worker
        or args.offload
        or args.etage_actif != -1
        or args.cycle_etages
        or args.cycle_sft is not None
        or args.vision
        or args.geler_llm
        or getattr(args, "construction_int4", None)
        or getattr(args, "base_longue", None)
        or args.greffer_etage0
        or args.ajouter_etage
    )
    if args.profondeur is None:
        args.profondeur = 1 if local_requis else 0
    if not 0 <= args.auxiliaire <= 1 or args.profondeur < 0:
        raise ValueError(
            "Profondeur positive ou zéro pour global. Poids intermédiaire entre 0 et 1."
        )
    if getattr(args, "placement_global", "auto") != "auto" and (
        args.stockage == "standard" or args.etages < 2 or 0 < args.profondeur < args.etages
    ):
        raise ValueError("Choisis un stockage INT4 et une rétropropagation globale pour régler son placement.")
    if args.profondeur != 1 and local_requis:
        raise ValueError(
            "Gradient partagé · choisis tous les étages simultanés, texte local, sans offload classique, croissance ni parcours segmenté."
        )
