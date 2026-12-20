"""Prépare le corpus local du profil SFT conversationnel FR et code."""

import ast
from itertools import islice
import json
import re
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unicodedata

from donnees import ROLE_SFT, exemples_sft, texte_conversation

FR = "legmlai/openhermes-fr"
FR_SECOURS = "FreedomIntelligence/alpaca-gpt4-french"
CODE = "ise-uiuc/Magicoder-OSS-Instruct-75K"
BANNIS = (
    "modèle de langue", "en tant qu'ia", "en tant que modèle",
    "intelligence artificielle développée", "as an ai", "language model",
)

SOCLE = [('Bonjour', "Bonjour ! Comment puis-je t'aider aujourd'hui ?"),
 ('Salut', 'Salut ! Sur quel sujet ou quel code travailles-tu ?'),
 ('Bonjour, ça va ?', 'Bonjour ! Très bien, merci. Que puis-je faire pour toi ?'),
 ('Qui es-tu ?',
  'Je suis Syncro, un assistant pour t’aider à rédiger, à comprendre des sujets techniques et à '
  'programmer.'),
 ('Que sais-tu faire ?',
  "Je peux t'aider à rédiger en français, expliquer des concepts techniques et écrire des fonctions "
  'Python simples.'),
 ('Merci', "Avec plaisir ! N'hésite pas si tu as besoin d'autre chose."),
 ('Merci pour ton aide', 'De rien ! Bonne continuation dans ton projet.'),
 ("Peux-tu m'aider en Python ?",
  'Bien sûr. Décris la fonction ou le comportement que tu souhaites obtenir.'),
 ('Quelle est la capitale de la France ?', 'La capitale de la France est Paris.'),
 ("Écris une fonction Python qui calcule la moyenne d'une liste.",
  "Voici une fonction Python simple et sûre pour calculer la moyenne d'une liste de nombres :\n"
  '\n'
  '```python\n'
  'def calculer_moyenne(nombres: list[float]) -> float:\n'
  '    if not nombres:\n'
  '        return 0.0\n'
  '    return sum(nombres) / len(nombres)\n'
  '```\n'
  '\n'
  "Elle vérifie d'abord que la liste n'est pas vide afin d'éviter une division par zéro."),
 ('Écris une fonction Python qui inverse une chaîne de caractères.',
  'Voici comment inverser une chaîne de caractères en Python :\n'
  '\n'
  '```python\n'
  'def inverser_chaine(texte: str) -> str:\n'
  '    return texte[::-1]\n'
  '```'),
 ('Écris une fonction Python qui vérifie si un nombre est premier.',
  'Voici une fonction Python qui teste si un entier est un nombre premier :\n'
  '\n'
  '```python\n'
  'def est_premier(n: int) -> bool:\n'
  '    if n < 2:\n'
  '        return False\n'
  '    for i in range(2, int(n ** 0.5) + 1):\n'
  '        if n % i == 0:\n'
  '            return False\n'
  '    return True\n'
  '```'),
 ('Écris une fonction Python qui compte les voyelles dans un texte.',
  'Voici une fonction qui compte le nombre de voyelles dans une chaîne :\n'
  '\n'
  '```python\n'
  'def compter_voyelles(texte: str) -> int:\n'
  '    voyelles = "aeiouyàâäéèêëîïôöùûüÿ"\n'
  '    return sum(1 for c in texte.lower() if c in voyelles)\n'
  '```'),
 ("Écris une fonction Python qui filtre les nombres pairs d'une liste.",
  'Tu peux utiliser une compréhension de liste en Python :\n'
  '\n'
  '```python\n'
  'def filtrer_pairs(nombres: list[int]) -> list[int]:\n'
  '    return [n for n in nombres if n % 2 == 0]\n'
  '```'),
 ('Explique la différence entre une liste et un tuple en Python.',
  'En Python, la différence principale est la mutabilité :\n'
  '- Une **liste** (`[1, 2, 3]`) est modifiable : on peut ajouter, supprimer ou changer ses éléments.\n'
  '- Un **tuple** (`(1, 2, 3)`) est immuable : une fois créé, son contenu ne peut plus être modifié, ce '
  'qui le rend plus léger et utilisable comme clé de dictionnaire.'),
 ('Comment lire un fichier texte ligne par ligne en Python ?',
  'Utilise un bloc `with open` pour garantir la fermeture automatique du fichier :\n'
  '\n'
  '```python\n'
  'with open("fichier.txt", "r", encoding="utf-8") as f:\n'
  '    for ligne in f:\n'
  '        print(ligne.strip())\n'
  '```'),
 ("Écris une fonction Python qui calcule la factorielle d'un entier.",
  'Voici une implémentation itérative claire :\n'
  '\n'
  '```python\n'
  'def factorielle(n: int) -> int:\n'
  '    if n < 0:\n'
  '        raise ValueError("n doit être positif")\n'
  '    resultat = 1\n'
  '    for i in range(2, n + 1):\n'
  '        resultat *= i\n'
  '    return resultat\n'
  '```'),
 ("Écris une fonction Python qui trouve le maximum d'une liste sans utiliser max().",
  'Voici comment parcourir la liste pour trouver le plus grand élément :\n'
  '\n'
  '```python\n'
  'def trouver_maximum(valeurs: list[float]) -> float:\n'
  '    if not valeurs:\n'
  '        raise ValueError("La liste est vide")\n'
  '    maximum = valeurs[0]\n'
  '    for v in valeurs[1:]:\n'
  '        if v > maximum:\n'
  '            maximum = v\n'
  '    return maximum\n'
  '```'),
 ("Écris une fonction Python qui supprime les doublons d'une liste en gardant l'ordre.",
  "En Python moderne, `dict.fromkeys()` préserve l'ordre d'insertion :\n"
  '\n'
  '```python\n'
  'def sans_doublons(elements: list) -> list:\n'
  '    return list(dict.fromkeys(elements))\n'
  '```')]


def paire(ligne):
    if any(ligne.get(champ) for champ in ("bad_prompt_detected", "bad_response_detected", "bad_entry")):
        return "", ""
    tours = ligne.get("conversations") or ligne.get("messages") or []
    if isinstance(tours, list):
        question = ""
        for tour in tours:
            if not isinstance(tour, dict):
                continue
            role = tour.get("role") or tour.get("from")
            message = tour.get("content") or tour.get("value")
            if role in ("human", "user", "prompter"):
                question = message
            elif question and role in ("assistant", "gpt", "bot"):
                return question, message
    for demande, reponse in (("prompt", "accepted_completion"), ("prompt", "response"),
                             ("instruction", "output"), ("problem", "solution")):
        question, solution = ligne.get(demande), ligne.get(reponse)
        if isinstance(question, str) and isinstance(solution, str):
            contexte = ligne.get("input")
            if demande == "instruction" and isinstance(contexte, str) and contexte.strip():
                question += "\n\n" + contexte.strip()
            return question, solution
    return "", ""


def cle_question(texte):
    return " ".join(unicodedata.normalize("NFKC", texte).casefold().split())


def lire_source(charger, repo, quota, maximum, deja_vues):
    exemples = {}
    if quota == 0:
        return exemples
    flux = charger(repo, split="train", streaming=True)
    for ligne in islice(flux, max(200, 20 * quota)):
        q, r = paire(ligne)
        if not isinstance(q, str) or not isinstance(r, str):
            continue
        q, r = q.strip(), r.strip()
        cle = cle_question(q)
        texte = r.casefold().replace("’", "'")
        if (len(q) < 4 or not 10 <= len(r) <= maximum or cle in deja_vues or cle in exemples
                or "[EOS]" in q or "[EOS]" in r or any(banni in texte for banni in BANNIS)):
            continue
        exemples[cle] = (q, r)
        if len(exemples) >= quota:
            break
    return exemples


def preparer_corpus(out, quota_fr=3000, quota_code=1500, repetitions=25, seed=42, progression=print):
    from datasets import load_dataset

    out = Path(out).expanduser().resolve()
    if min(quota_fr, quota_code, repetitions) < 0:
        raise ValueError("Les quotas et les répétitions doivent être positifs ou nuls.")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Le dossier existe déjà · {out}")

    deja_vues = {cle_question(q) for q, _ in SOCLE}
    progression("Collecte des instructions en français")
    try:
        francais = lire_source(load_dataset, FR, quota_fr, 2200, deja_vues)
    except Exception as exc:
        progression(f"Source française principale indisponible ({type(exc).__name__})")
        francais = {}
    if len(francais) < quota_fr:
        progression("Complément avec la source française de secours")
        francais.update(lire_source(load_dataset, FR_SECOURS, quota_fr - len(francais), 2200, deja_vues | francais.keys()))

    progression("Collecte des exercices de code")
    code = lire_source(load_dataset, CODE, quota_code, 1500, deja_vues | francais.keys())
    if len(francais) < quota_fr:
        progression(f"Instructions françaises utilisables : {len(francais)}/{quota_fr}")
    if len(code) < quota_code:
        progression(f"Exercices de code utilisables : {len(code)}/{quota_code}")

    rng = Random(seed)
    train, validation = list(SOCLE) * repetitions, []
    for source in (francais, code):
        groupes = list(source.values())
        rng.shuffle(groupes)
        nb_validation = max(1, round(len(groupes) * .05)) if len(groupes) > 1 else 0
        validation.extend(groupes[:nb_validation])
        train.extend(groupes[nb_validation:])
    if not train or not validation:
        raise ValueError("Il faut assez d’exemples distincts pour produire les deux splits.")
    rng.shuffle(train)
    rng.shuffle(validation)

    bilan = {
        "profil": "fr-code", "graine": seed,
        "selection": "Premiers exemples valides par source, dédoublonnés par question. Validation répartie par source. Les exemples maison sont réservés au train.",
        "composition": {"Instructions françaises": len(francais), "Exercices de code": len(code),
                        "Exemples maison répétés dans le train": len(SOCLE)*repetitions},
        "sources": [FR, FR_SECOURS, CODE],
    }
    return publier_corpus(out, train, validation, bilan)


def couples_prepares(fichier):
    for echange in exemples_sft(fichier.read_text(encoding="utf-8")):
        tours = list(ROLE_SFT.finditer(echange))
        if (len(tours) == 2 and tours[0].start() == 0
                and (tours[0][1], tours[1][1]) == ("Human", "Assistant")):
            yield echange[tours[0].end():tours[1].start()].strip(), echange[tours[1].end():].strip()


def categorie_courte(question, reponse):
    if not question or not reponse or len(question) > 220 or len(reponse) > 450:
        return None
    if "```" not in reponse:
        francais = re.search(r"\b(?:le|la|les|une|dans|pour|est|comment|quel|bonjour|merci)\b",
                            question+" "+reponse, re.I)
        if francais and len(reponse) <= 300 and not re.search(
            r"\b(?:python|code source|javascript|sql|programme|bibliothèque)\b", question, re.I,
        ):
            return "FR court"
        return None
    bloc = re.search(r"```(?:python|py)\s*\n(.*?)```", reponse, re.S)
    if not bloc or not re.search(r"\b(?:écris|crée|définis|écrire|implémente|fonction)\b", question, re.I):
        return None
    try:
        arbre = ast.parse(bloc[1])
    except SyntaxError:
        return None
    if len(arbre.body) != 1 or not isinstance(arbre.body[0], ast.FunctionDef):
        return None
    fonction = arbre.body[0]
    if (fonction.decorator_list or len(bloc[1].strip().splitlines()) > 10 or
            any(isinstance(n, (ast.Import, ast.ImportFrom, ast.ClassDef)) for n in ast.walk(fonction))):
        return None
    return "Python simple"


def preparer_corpus_court(source, out, seed=42, *, texte_seul=False):
    """Sélection locale reproductible, avec séparation des questions de validation."""
    rng = Random(seed)
    quotas = {"FR court": 480}
    if not texte_seul:
        quotas["Python simple"] = 120
    ancres = list(SOCLE[:9])
    python_maison = [(q, r) for q, r in SOCLE[9:] if categorie_courte(q, r) == "Python simple"]
    if texte_seul:
        ancres[1] = ("Salut", "Salut ! De quoi aimerais-tu parler ?")
        ancres[3] = ("Qui es-tu ?", "Je suis Syncro, un assistant avec qui tu peux discuter en français.")
        ancres[4] = ("Que sais-tu faire ?", "Je peux t’aider à rédiger, à reformuler et à comprendre un sujet.")
        del ancres[7]
        python_maison = []
    python_validation = python_maison[-2:]
    python_train = python_maison[:-2]
    deja = {cle_question(q) for q, _ in (*ancres, *python_maison)}
    resultats, comptes = [], {}
    for split, facteur in (("validation", 0.1), ("train", 1)):
        candidats = list(couples_prepares(source / f"{split}.txt"))
        rng.shuffle(candidats)
        retenus = []
        compte = {k: 0 for k in quotas}
        for q, r in candidats:
            cle = cle_question(q)
            if cle in deja:
                continue
            categorie = categorie_courte(q, r)
            if categorie not in quotas or compte[categorie] >= round(quotas[categorie]*facteur):
                continue
            if texte_seul and re.search(
                r"`|\b(?:programmer|programmation|python|javascript|sql|html|code source|script|algorithme)\b",
                q + "\n" + r, re.I,
            ):
                continue
            compte[categorie] += 1
            deja.add(cle)
            retenus.append((q, r))
        if split == "train":
            retenus.extend(ancres*3+python_train)
            compte["Dialogue maison"] = 3*len(ancres)
            if python_train:
                compte["Python maison"] = len(python_train)
        elif python_validation:
            retenus.extend(python_validation)
            compte["Python maison réservé à la validation"] = len(python_validation)
        if not retenus:
            raise ValueError(f"Aucun échange court retenu dans {split}.")
        rng.shuffle(retenus)
        resultats.append(retenus)
        comptes[split] = compte
    validation, train = resultats
    return publier_corpus(out, train, validation, {
        "profil": "fr-texte" if texte_seul else "fr-court", "graine": seed, "sources": [str(source)],
        "selection": (
            "Échanges courts en français, dédoublonnés par question. Un filtre exclut les blocs de code "
            "et les marqueurs de programmation. Les échanges maison sont réservés au train."
            if texte_seul else
            "FR court et Python simple, filtrés par longueur et dédoublonnés par question. Les blocs Python retenus passent la vérification syntaxique AST. Les salutations maison sont réservées au train et deux exercices Python distincts à la validation."
        ),
        "composition": {"Train · "+k: v for k,v in comptes["train"].items()} |
                       {"Validation · "+k: v for k,v in comptes["validation"].items()},
    })


def publier_corpus(out, train, validation, bilan):
    bilan = dict(bilan, dossier=str(out), train=len(train), validation=len(validation),
                 apercu=[dict(question=q, reponse=r[:450]) for q,r in train[:6]])
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".corpus-sft-", dir=out.parent) as tmp:
        dossier = Path(tmp) / "corpus"
        dossier.mkdir()
        for split, exemples in (("train", train), ("validation", validation)):
            with (dossier / f"{split}.txt").open("w", encoding="utf-8") as fichier:
                for q, r in exemples:
                    fichier.write(texte_conversation([
                        {"role": "user", "content": q}, {"role": "assistant", "content": r},
                    ]))
        (dossier / "selection.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8")
        dossier.rename(out)
    return bilan


def preparer_raisonnement(out, seed=42):
    """Exercices déterministes. La validation réserve d’autres formulations et valeurs."""
    rng = Random(seed)
    noms = "Anna Elias Inès Sami Alice Hugo Léa Louis Nora Adam Jade Rami Eva Rose Yanis".split()

    def serie(validation):
        exemples = {}
        while len(exemples) < (150 if validation else 1500):
            famille = len(exemples) % 3
            if famille == 0:
                a = rng.randint(13, 17) if validation else rng.randint(2, 12)
                b = rng.randint(3, 24)
                c = rng.randint(1, a*b-1)
                q = (f"Un stock comprend {a} lots de {b} livres. Après le don de {c} livres, combien en reste-t-il ?"
                     if validation else f"On a {a} boîtes de {b} billes. On retire {c} billes. Combien reste-t-il de billes ?")
                r = f"Total : {a} × {b} = {a*b}. Reste : {a*b} − {c} = {a*b-c}."
                resultat = str(a*b-c)
            elif famille == 1:
                a, b, c = rng.sample(noms, 3)
                relations = ([f"{c} arrive après {b}.", f"{b} arrive après {a}."] if validation
                             else [f"{a} arrive avant {b}.", f"{b} arrive avant {c}."])
                rng.shuffle(relations)
                rang = rng.randrange(3)
                q = " ".join(relations) + " " + ("Qui arrive en premier ?", "Qui arrive en deuxième ?", "Qui arrive en dernier ?")[rang]
                resultat = (a, b, c)[rang]
                r = f"Ordre d’arrivée : {a}, puis {b}, puis {c}. Réponse : {resultat}."
            else:
                h = rng.randint(16, 20) if validation else rng.randint(6, 15)
                m, duree = rng.randrange(60), rng.randint(15, 150)
                fin, minute = divmod(m+duree, 60)
                resultat = f"{h+fin} h {minute:02d}"
                q = (f"Le concert débute à {h} h {m:02d} et dure {duree} minutes. À quelle heure finit-il ?"
                     if validation else f"Départ à {h} h {m:02d}. Le trajet dure {duree} minutes. Quelle est l’heure d’arrivée ?")
                r = f"{m} + {duree} = {m+duree} min, soit {fin} h {minute:02d}. Fin à {resultat}."
            if rng.randrange(4) == 0:
                q += " Donne uniquement le résultat."
                r = resultat
            else:
                q += " Justifie brièvement."
            exemples[q] = r
        lignes = list(exemples.items())
        rng.shuffle(lignes)
        return lignes

    return publier_corpus(out, serie(False), serie(True), {
        "profil": "fr-raisonnement", "graine": seed, "sources": ["Générateur local Syncro"],
        "selection": "Exercices synthétiques. La validation change les formulations et réserve des valeurs ou inverse les relations. Les familles restent les mêmes.",
        "composition": {"Train · stocks": 500, "Train · ordre": 500, "Train · horaires": 500},
    })


def preparer_corpus_mixte(source, out, seed=42, *, python=False):
    """Associe des échanges courts et des problèmes, sans croiser les splits."""
    rng = Random(seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dialogue, problemes = Path(tmp) / "dialogue", Path(tmp) / "problemes"
        base = preparer_corpus_court(source, dialogue, seed, texte_seul=not python)
        preparer_raisonnement(problemes, seed)
        splits, comptes = {}, {}
        # Réserver les deux partitions avant de compléter le corpus.
        courtes = {s: list(couples_prepares(dialogue / f"{s}.txt")) for s in ("train", "validation")}
        deja = {cle_question(q) for couples in courtes.values() for q, _ in couples}
        reserve = {cle_question(q) for q, _ in couples_prepares(source / "validation.txt")} if python else set()
        for split in ("validation", "train"):
            echanges = courtes[split]
            if python:
                quota = 160 if split == "train" else 16
                candidats = list(couples_prepares(source / f"{split}.txt"))
                rng.shuffle(candidats)
                ajouts = 0
                for q, r in candidats:
                    cle = cle_question(q)
                    if cle in deja or (split == "train" and cle in reserve) or len(q) > 900 or len(r) > 1400:
                        continue
                    bloc = re.search(r"```(?:python|py)\s*\n(.*?)```", r, re.S | re.I)
                    if not bloc:
                        continue
                    try:
                        arbre = ast.parse(bloc[1])
                    except (SyntaxError, ValueError):
                        continue
                    if not any(isinstance(n, ast.FunctionDef) for n in arbre.body):
                        continue
                    echanges.append((q, r))
                    deja.add(cle)
                    ajouts += 1
                    if ajouts == quota:
                        break
                comptes[split + " · Python complémentaire"] = ajouts
            exercices = [(q, r) for q, r in couples_prepares(problemes / f"{split}.txt")
                         if cle_question(q) not in deja]
            retenus = rng.sample(exercices, min(len(echanges), len(exercices)))
            deja.update(cle_question(q) for q, _ in retenus)
            splits[split] = echanges + retenus
            rng.shuffle(splits[split])
            comptes[split + " · raisonnement"] = len(retenus)
        return publier_corpus(out, splits["train"], splits["validation"], {
            "profil": "fr-code-raisonnement" if python else "fr-texte-raisonnement",
            "graine": seed, "sources": [str(source), "Générateur local Syncro"],
            "selection": ("Échanges et problèmes résolus en proportions voisines par nombre d’exemples. La part de tokens peut différer."
                          + (" Les fonctions Python supplémentaires peuvent être en anglais. Seule leur syntaxe est vérifiée." if python else "")),
            "composition": base["composition"] | comptes,
        })
