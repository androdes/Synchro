"""Contrastes hors des canevas de fabrication du corpus."""

SCENES = [
    (
        "But",
        "Le jardinier veut {} ses tomates.",
        "Il choisit donc de",
        "arroser",
        "abriter",
        "remplir son arrosoir",
        "installer une bâche",
    ),
    (
        "But",
        "Lucile veut {} le cheval qui dort.",
        "Elle décide de",
        "réveiller",
        "laisser tranquille",
        "faire sonner une cloche",
        "passer sur la pointe des pieds",
    ),
    (
        "Cause",
        "La nuit, la température est restée à {} degrés.",
        "Au matin, l’eau du bol laissé dehors est",
        "moins vingt",
        "plus vingt",
        "gelée",
        "liquide",
    ),
    (
        "Cause",
        "Le grand verre est tombé sur {}.",
        "Après le choc, il est probablement",
        "un sol en béton",
        "un édredon moelleux",
        "cassé",
        "intact",
    ),
    (
        "Identité",
        "Le match a opposé Iris et Félix. {} a remporté le tournoi.",
        "La personne qui a perdu est",
        "Iris",
        "Félix",
        "Félix",
        "Iris",
    ),
    (
        "Identité",
        "Dans le duo, {} joue du violon.",
        "C’est la personne au piano qui commence, donc",
        "Rose joue du piano et Yan",
        "Yan joue du piano et Rose",
        "Rose",
        "Yan",
    ),
    (
        "Position",
        "Le collier était dans le buffet. On vient de le déplacer {}.",
        "Il faut maintenant chercher le collier",
        "sous le tapis",
        "dans la poche",
        "sous le tapis",
        "dans la poche",
    ),
    (
        "Position",
        "Un colis a été déposé {} et personne ne l’a repris.",
        "Le colis attend encore",
        "devant la grille",
        "derrière le portail",
        "devant la grille",
        "derrière le portail",
    ),
    (
        "Engagement",
        "Karim a juré de {} la vérité à son ami.",
        "Pour tenir parole, il décide de",
        "dire",
        "cacher",
        "tout avouer",
        "garder le silence",
    ),
    (
        "Engagement",
        "Mona a promis de {} au spectacle.",
        "Fidèle à sa promesse, elle",
        "venir",
        "ne pas venir",
        "prend place dans la salle",
        "reste chez elle",
    ),
    (
        "État",
        "Au départ le pont était levé. Le gardien vient de {}.",
        "La route sur le pont est désormais",
        "le baisser",
        "le laisser levé",
        "ouverte",
        "coupée",
    ),
    (
        "État",
        "La salle était vide. Trois enfants y entrent puis {}.",
        "Il reste dans la salle",
        "deux ressortent",
        "un seul ressort",
        "un enfant",
        "deux enfants",
    ),
]
DISTANCES = {
    "court": " ",
    "long": " La matinée avait été calme. Dehors, les nuages passaient lentement au-dessus des toits. Au loin, une cloche sonnait et le vent agitait les branches des arbres. ",
}


def questions():
    for i, (theme, debut, fin, a, b, x, y) in enumerate(SCENES, 1):
        for dist, incise in DISTANCES.items():
            for cote, indice, oui, non in [("A", a, x, y), ("B", b, y, x)]:
                yield (
                    f"{theme} {i + 12} · {dist} {cote}",
                    debut.format(indice) + incise + fin,
                    " " + oui + ".",
                    " " + non + ".",
                )


def mesurer(model, tok):
    import torch
    from config import BOS, PAD, UNK

    # Une seule propagation par variante et suite, uniquement les positions utiles.
    scores = {}
    device = model.token.weight.device
    avant = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for nom, amorce, oui, non in questions():
                pref = [BOS] + tok.encode(amorce, add_special_tokens=False).ids
                valeurs = []
                for suite in (oui, non):
                    cible = tok.encode(suite, add_special_tokens=False).ids
                    ids = pref + cible
                    if not cible or UNK in ids or len(ids) - 1 > model.contexte:
                        break
                    x = torch.tensor([ids], device=device)
                    ctx = h = model.entree(x[:, :-1])
                    for i in range(model.nb_etages):
                        h = model.executer_etage(i, h, ctx)
                    logits = model.projeter_vocab(i, h[:, -len(cible) :])[0].float()
                    logits[:, [PAD, BOS, UNK]] = -torch.inf
                    valeurs.append(
                        torch.nn.functional.cross_entropy(
                            logits, x[0, -len(cible) :], reduction="sum"
                        )
                    )
                if len(valeurs) == 2:
                    scores[nom] = valeurs[1] - valeurs[0]
    finally:
        model.train(avant)
    marges = (
        dict(zip(scores, torch.stack(list(scores.values())).tolist())) if scores else {}
    )
    bilan = {}
    for nom in marges:
        if nom.endswith(" A") and nom[:-1] + "B" in marges:
            ok = min(marges[nom], marges[nom[:-1] + "B"]) > 0
            for k in ("total", nom.split()[0], nom.split()[-2]):
                paire = bilan.setdefault(k, [0, 0])
                paire[0] += int(ok)
                paire[1] += 1
    return bilan
