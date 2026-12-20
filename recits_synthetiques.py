"""Des scènes contrastées. Les deux versions sont séparées avant le mélange."""

import random

NOMS = "Adèle Aïcha Albert Alice Ambre Anaïs Antoine Arthur Aya Basile Bilal Camille Clara Colette Colin Diane Édouard Élie Emma Enzo Fatou Farid Flora Gabriel Hugo Idris Inès Jacques Jade Jean Karim Léa Léo Léon Lilou Louise Lucie Lila Manon Marie Maya Mehdi Mila Noé Nina Oscar Paul Pierre Quentin Rachid Rose Salomé Samir Sarah Simon Sofia Théo Victor Yasmine".split()
OBJETS = "la boussole|la montre|la bille|la bague|le carnet|le foulard|la lettre|la photo|le médaillon|la carte|la figurine|le bracelet|le coquillage|la médaille|le stylo|la plume".split(
    "|"
)
LIEUX = "le coffre|la valise|le sac bleu|la boîte en fer|la malle|le tiroir du bureau|la commode|le cartable|la corbeille|le panier en osier".split(
    "|"
)
INCISES = [
    "Un peu plus tard,",
    "Après quelques minutes,",
    "À ce moment-là,",
    "Une fois le calme revenu,",
    "Enfin,",
    "Pendant ce temps,",
    "Tout à coup,",
    "Quelques instants plus tard,",
]
DEBUT = [
    "Ce matin-là,",
    "Un dimanche,",
    "À la fin des vacances,",
    "Un jour de pluie,",
    "Un soir de printemps,",
    "La veille de la fête,",
    "Mercredi dernier,",
    "Après le déjeuner,",
    "Un samedi de juin,",
    "Ce jour-là,",
    "Au début du mois de mai,",
    "Le lendemain,",
]
PAUSES = [
    "",
    "Le temps passait.",
    "On entendait le bruit du vent.",
    "Le téléphone sonna deux fois, puis se tut.",
    "Une odeur de pain chaud flottait dans l’air.",
    "Un chat passa devant la fenêtre.",
    "Dehors, la pluie avait cessé. Des gouttes tombaient encore des arbres.",
    "On entendit des pas dans le couloir, puis plus rien.",
    "Le soleil se cachait derrière les nuages.",
    "Une musique lointaine se fit entendre.",
    "La lumière avait changé. Une ombre couvrait une partie du mur.",
    "Une hirondelle passa au ras des toits.",
    "Une minute passa sans que personne ne parle.",
]
SCRIPTS = [
    # intention, cause, promesse, changement
    (
        "voulait que les voisins {} la musique",
        "entendent|n’entendent pas",
        "monta le volume de la radio|mit un casque et coupa les haut-parleurs",
        "La mélodie traversa la cour.|La cour resta silencieuse.",
    ),
    (
        "souhaitait {} le papillon",
        "libérer|observer de près",
        "ouvrit la main|approcha la loupe",
        "Le papillon s’envola.|On distinguait les nervures de ses ailes.",
    ),
    (
        "cherchait à {} la soupe",
        "réchauffer|refroidir",
        "remit la casserole sur le feu|plongea le fond de la casserole dans de l’eau froide",
        "La soupe se mit à fumer.|La soupe devint tiède.",
    ),
    (
        "avait laissé la glace {}",
        "au soleil|au congélateur",
        "trouva une flaque sucrée|sortit une glace encore dure",
        "Il fallut tout nettoyer.|Il fallut patienter avant de la servir.",
    ),
    (
        "avait garé son vélo {}",
        "sous la pluie|à l’abri de la pluie",
        "essuya la selle trempée|trouva la selle sèche",
        "La serviette était bonne à tordre.|Aucune goutte à essuyer !",
    ),
    (
        "avait {} le bouchon de la baignoire pleine",
        "retiré|laissé en place",
        "vit que le niveau de l’eau avait baissé|retrouva la baignoire pleine",
        "L’eau s’écoulait par le fond.|Le bouchon retenait toute l’eau.",
    ),
    (
        "avait donné sa parole de {} la surprise",
        "garder secrète|révéler",
        "refusa de raconter ce qui se préparait|annonça à tout le monde la visite du magicien",
        "Le mystère restait entier.|Tout le monde connaissait le programme.",
    ),
    (
        "avait promis de {} les oiseaux pendant le spectacle",
        "ne pas effrayer|faire fuir",
        "rangea le tambour et marcha à pas feutrés|frappa de toutes ses forces sur le tambour",
        "Les oiseaux restèrent sur leurs branches.|Les oiseaux s’envolèrent au premier coup.",
    ),
    (
        "avait promis de {} le dernier gâteau",
        "laisser à son frère|partager avec sa sœur",
        "mit de côté le gâteau entier pour son frère|coupa le gâteau en deux parts égales",
        "Son frère le trouva intact.|Sa sœur reçut sa moitié.",
    ),
    (
        "avait {} la porte avant de partir",
        "verrouillé|déverrouillé",
        "dut tourner la clé pour entrer|entra sans utiliser la clé",
        "La serrure résistait un peu.|Il suffisait de pousser.",
    ),
    (
        "venait de {} la seule bougie de la cave sans fenêtre",
        "souffler|allumer",
        "avança à tâtons dans le noir|put distinguer les marches",
        "La flamme avait disparu.|La petite flamme éclairait les pierres.",
    ),
    (
        "avait {} les piles de la lampe",
        "enlevé|changé",
        "appuya en vain sur le bouton|obtint un faisceau lumineux",
        "Sans piles, impossible de s’en servir.|La lampe fonctionnait à nouveau.",
    ),
]


def scenes(seed=716):
    r = random.Random(seed)
    vus = set()
    for i in range(10**7):
        a, b = r.sample(NOMS, 2)
        x, y = r.sample(LIEUX, 2)
        obj = r.choice(OBJETS)
        debut, pause, temps = map(r.choice, (DEBUT, PAUSES, INCISES))
        genre = i % 6
        paire = []
        for j in (0, 1):
            if genre == 0:
                lieu = (x, y)[j]
                s = (
                    f"{debut} {a} a rangé {obj} dans {x}. Puis {a} a "
                    + (
                        f"déplacé {obj} dans {y}."
                        if j
                        else f"décidé de laisser {obj} à sa place, sans rien mettre dans {y}."
                    )
                    + f" {pause} {temps} {b} a demandé où était {obj}. « Dans {lieu} », a répondu {a}."
                )
            elif genre == 1:
                qui, autre = ((a, b), (b, a))[j]
                s = f"{debut} {a} et {b} ont préparé une exposition. {qui} a apporté {obj} et {autre} a préparé les étiquettes. {pause} {temps} on a voulu rendre {obj} à la personne qui avait apporté cet objet. C’est donc {qui} qui a récupéré {obj}."
            else:
                if not j:
                    script = SCRIPTS[3 * (genre - 2) + r.randrange(3)]
                phrase, indice, action, fin = script
                s = f"{debut} {a} {phrase.format(indice.split('|')[j])}. {pause} {temps} {a} {action.split('|')[j]}. {fin.split('|')[j]}"
            paire.append(s.replace("  ", " "))
        if paire[0] in vus or paire[1] in vus:
            continue
        vus.update(paire)
        yield from paire


def construire():
    from corpus_recits import OUT, base, N
    from sauvegarde import metadata
    from tokenizers import Tokenizer
    from itertools import islice
    from config import EOS, UNK
    import numpy as np

    tok = Tokenizer.from_str(metadata(base(), "avec")["tokenizer"]["json"])
    rng = random.Random(67)
    it = scenes()
    total = 0
    with (OUT / "source4.tmp").open("wb") as f:
        while total < N * 1024 * 0.05 + 2048:
            lot = list(islice(it, 4000))
            rng.shuffle(lot)
            for enc in tok.encode_batch(lot, add_special_tokens=False):
                assert UNK not in enc.ids
                f.write(np.asarray(enc.ids + [EOS], dtype="<u2").tobytes())
                total += len(enc.ids) + 1
    (OUT / "source4.tmp").replace(OUT / "source4.bin")


if __name__ == "__main__":
    construire()
