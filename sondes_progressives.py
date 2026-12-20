"""Parcours français v1. Un succès exige les deux variantes de chaque paire."""
VERSION = "fr-1"
# Chaque ligne contient deux situations et les deux fins qui s'inversent.
NIVEAUX = (
    (
        ("Le carton contient un livre. On y trouve donc", "Le carton contient une lampe. On y trouve donc", " un livre", " une lampe"),
        ("La porte est bleue. Sa couleur est", "La porte est rouge. Sa couleur est", " le bleu", " le rouge"),
        ("Le chat de Zoé se nomme Milo. Il s'appelle", "Le chat de Zoé se nomme Léo. Il s'appelle", " Milo", " Léo"),
    ),
    (
        ("Mila porte le sac et Tom tient la clé. La clé est dans les mains de", "Tom porte le sac et Mila tient la clé. La clé est dans les mains de", " Tom", " Mila"),
        ("Le bus va à Lyon. Le train va à Paris. Le bus arrive à", "Le bus va à Paris. Le train va à Lyon. Le bus arrive à", " Lyon", " Paris"),
        ("Sur la table, un livre. Sur le lit, une veste. Sur la table se trouve", "Sur le lit, un livre. Sur la table, une veste. Sur la table se trouve", " un livre", " une veste"),
    ),
    (
        ("Paul retire le livre du carton et le remplace par une lampe. Marie referme le carton. En l’ouvrant, Thomas découvre", "Paul retire la lampe du carton et la remplace par un livre. Marie referme le carton. En l’ouvrant, Thomas découvre", " une lampe", " un livre"),
        ("La porte est ouverte. Eva la ferme, puis lit le journal. La porte est maintenant", "La porte est fermée. Eva l’ouvre, puis lit le journal. La porte est maintenant", " fermée", " ouverte"),
        ("Noé donne sa bille à Léa. Elle la garde. La bille appartient à", "Noé donne sa bille à Léa. Elle la lui rend. La bille appartient à", " Léa", " Noé"),
    ),
    (
        ("Lina a promis de ne pas réveiller son frère. Pour tenir sa promesse, elle parle", "Lina a promis de se faire entendre au fond de la salle. Pour tenir sa promesse, elle parle", " tout bas", " très fort"),
        ("Le verre est vide. On le remplit entièrement. Il est donc", "Le verre est plein. On le vide entièrement. Il est donc", " plein", " vide"),
        ("Une lampe ne brille que si le courant passe. Le courant est coupé. Peut-elle briller ?", "Une lampe brille dès que le courant passe. Le courant passe. Brille-t-elle ?", " Non", " Oui"),
    ),
    (
        ("Ana dépasse Bob en taille. Bob dépasse Luc. Entre Ana et Luc, la personne la plus grande est", "Ana est plus petite que Bob. Bob est plus petit que Luc. Entre Ana et Luc, la personne la plus grande est", " Ana", " Luc"),
        ("La clé est dans la boîte. La boîte est dans le sac. Le manteau est sur le lit. La clé se trouve dans", "La clé est dans la boîte. La boîte est dans le manteau. Le sac est sur le lit. La clé se trouve dans", " le sac", " le manteau"),
        ("J’ai trois billes. J’en gagne deux puis j’en donne une. Il me reste", "J’ai trois billes. J’en donne deux puis j’en gagne une. Il me reste", " quatre billes", " deux billes"),
    ),
)


def questions():
    for niveau, groupe in enumerate(NIVEAUX, 1):
        for numero, (a, b, x, y) in enumerate(groupe, 1):
            for variante, amorce, oui, non in ((1,a,x,y),(2,b,y,x)):
                yield f"{niveau}.{numero}.{variante}", amorce, oui, non
