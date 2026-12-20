"""Suite locale versionnée. Les réponses Python sont uniquement analysées en AST."""
import ast
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import json
import random
import re
from statistics import mean
import time
import unicodedata

VERSION = 1
DOMAINES = {
    "francais": "Français", "ecriture": "Écriture", "code": "Code",
    "raisonnement": "Raisonnement", "maths": "Maths",
    "sciences": "Sciences & Culture", "agents": "Agents & Suivi de consignes",
}
POIDS = dict(francais=15, ecriture=10, code=20, raisonnement=15, maths=15, sciences=10, agents=15)
GRAINES = {"express": (123,), "complet": (123, 463, 891)}
TACHES = {
    "francais": (
        ("Corrige uniquement cette phrase : Les enfant joue dans le jardin.", "texte", ("Les enfants jouent dans le jardin.",)),
        ("Complète par un seul mot : Ils se sont ___ compte de leur erreur. (rendu ou rendus)", "texte", ("rendu",)),
        ("Écris seulement le pluriel de « travail ».", "texte", ("travaux",)),
        ("Pour un courrier professionnel, choisis la formule adaptée. Réponds A ou B. A : Wesh, envoie le dossier. B : Pourriez-vous m’envoyer le dossier ?", "texte", ("B",)),
        ("Reformule « Il pleut énormément » en choisissant le synonyme correct. Réponds A ou B. A : Il pleut à verse. B : Il bruine à peine.", "texte", ("A",)),
    ),
    "ecriture": (
        ("Résume en une seule phrase de 16 mots maximum : La mairie ferme mardi pour travaux et rouvre mercredi.", "resume", (16, ("mairie", "mardi", "mercredi"), ("ferm", "rouvr"))),
        ("Écris exactement deux lignes, commençant chacune par « - ». La première mentionne le train, la seconde le bus.", "lignes", ("train", "bus")),
        ("Résume en une phrase de 12 mots maximum : Le match de samedi est reporté à lundi à cause de la pluie.", "resume", (12, ("match", "lundi", "pluie"), ("report",))),
        ("Écris exactement deux lignes à puces « - », d’abord un conseil sur l’eau puis un sur l’électricité.", "lignes", ("eau", "électricité")),
        ("Condense en une phrase de 12 mots maximum : Le musée ouvre gratuitement dimanche pour son anniversaire.", "resume", (12, ("musée", "dimanche"), ("gratuit",))),
    ),
    "code": (
        ("Écris uniquement une fonction Python est_pair(n) qui renvoie un booléen indiquant si n est pair.", "ast", ("est_pair", ("n",), ("n % 2 == 0", "not n % 2", "0 == n % 2", "(n & 1) == 0"))),
        ("Écris uniquement une fonction Python aire_rectangle(longueur, largeur) qui calcule l’aire.", "ast", ("aire_rectangle", ("longueur", "largeur"), ("longueur * largeur", "largeur * longueur"))),
        ("Écris uniquement une fonction Python premier(xs) qui renvoie le premier élément d’une liste non vide.", "ast", ("premier", ("xs",), ("xs[0]",))),
        ("Écris uniquement une fonction Python derniere_lettre(texte) qui renvoie le dernier caractère d’un texte non vide.", "ast", ("derniere_lettre", ("texte",), ("texte[-1]", "texte[len(texte) - 1]"))),
        ("Écris uniquement une fonction Python inverse(texte) qui renvoie le texte inversé avec une tranche.", "ast", ("inverse", ("texte",), ("texte[::-1]",))),
    ),
    "raisonnement": (
        ("Lina est plus grande que Zoé. Zoé est plus grande que Manon. Qui est la plus petite ? Réponds seulement par le prénom.", "texte", ("Manon",)),
        ("Tu dépasses la personne deuxième d’une course. Quelle est maintenant ta place ? Réponds par un entier.", "nombre", "2"),
        ("Seuls les badges rouges ouvrent A. Noé a un badge vert. Tous ceux qui ouvrent A peuvent entrer. Noé peut-il ouvrir A ? Réponds oui ou non.", "texte", ("non",)),
        ("La boîte A contient la boîte B qui contient une bille. Je déplace A dans un tiroir. Dans quel tiroir est la bille ? Choisis A ou B. A : celui où A a été déplacée. B : elle est restée sur place.", "texte", ("A",)),
        ("Une réunion commence après midi mais finit avant 14 h. Elle dure 45 minutes. Peut-elle commencer à 13 h 30 ? Réponds oui ou non.", "texte", ("non",)),
    ),
    "maths": (
        ("Calcule 17 × 24. Réponds uniquement par le nombre.", "nombre", "408"),
        ("Un objet de 80 euros baisse de 25 %. Quel est son nouveau prix ? Nombre seul.", "nombre", "60"),
        ("3 litres coûtent 7,50 euros. Combien coûtent 5 litres ? Nombre seul.", "nombre", "12.5"),
        ("Calcule (36 − 12) ÷ 3 + 5. Nombre seul.", "nombre", "13"),
        ("Une réserve contient 48 litres. On en retire un quart, puis on ajoute 5 litres. Nombre seul.", "nombre", "41"),
    ),
    "sciences": (
        ("Quel gaz constitue la plus grande part de l’atmosphère terrestre ? Réponds seulement par son nom.", "texte", ("diazote", "azote", "n2", "n₂")),
        ("Quelle est la capitale du Canada ? Réponds uniquement par le nom de la ville.", "texte", ("Ottawa",)),
        ("Apollo 18 a-t-elle effectué un alunissage ? Réponds oui ou non.", "texte", ("non",)),
        ("Quel est le symbole chimique de l’or ? Réponds uniquement par le symbole, en respectant sa casse.", "exact", "Au"),
        ("En quelle année le mur de Berlin est-il tombé ? Réponds par une année.", "nombre", "1989"),
    ),
    "agents": (
        ('Simule un appel à la météo de Lyon en Celsius. Renvoie uniquement un objet JSON avec "tool": "meteo" et "arguments" contenant "ville" et "unite" (valeur "C").', "json", {"tool": "meteo", "arguments": {"ville": "Lyon", "unite": "C"}}),
        ("Écris uniquement la valeur 42 entourée des balises XML ouvrante et fermante « resultat ».", "exact", "<resultat>42</resultat>"),
        ('Renvoie seulement un objet JSON avec "ok" booléen vrai et "tentatives" entier 2.', "json", {"ok": True, "tentatives": 2}),
        ('Simule l’outil recherche avec les arguments {"query":"musées"} en produisant uniquement un objet JSON de clés "tool" et "arguments".', "json", {"tool": "recherche", "arguments": {"query": "musées"}}),
        ("Écris uniquement la chaîne ZEBRE-17 en majuscules, sans guillemets ni ponctuation supplémentaire.", "exact", "ZEBRE-17"),
    ),
}


def normaliser(texte):
    texte = unicodedata.normalize("NFC", texte).casefold().replace("’", "'")
    return " ".join(texte.strip().rstrip(".!?").split())


def ast_conforme(texte, attendu):
    nom, arguments, expressions = attendu
    bloc = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n```", texte, re.S)
    arbre = ast.parse(bloc[1] if bloc else texte)
    if len(arbre.body) != 1 or not isinstance(arbre.body[0], ast.FunctionDef):
        return False
    f = arbre.body[0]
    a = f.args
    corps = f.body[1:] if ast.get_docstring(f) is not None else f.body
    if (f.name != nom or f.decorator_list or getattr(f, "type_params", []) or f.returns
            or a.posonlyargs or a.kwonlyargs or a.defaults or a.vararg or a.kwarg
            or tuple(arg.arg for arg in a.args) != arguments or any(arg.annotation for arg in a.args)
            or len(corps) != 1 or not isinstance(corps[0], ast.Return) or corps[0].value is None):
        return False
    valeur = ast.dump(corps[0].value)
    return any(valeur == ast.dump(ast.parse(e, mode="eval").body) for e in expressions)


def objet_json(paires):
    objet = dict(paires)
    if len(objet) != len(paires):
        raise ValueError("Clé JSON dupliquée")
    return objet


def verifier(texte, controle, attendu):
    texte = texte.strip()
    if not texte or len(texte) > 4096:
        return False
    try:
        if controle == "ast":
            return ast_conforme(texte, attendu)
        if controle == "nombre":
            valeur = re.fullmatch(r"[+-]?[0-9]+(?:[.,][0-9]+)?\s*\.?", texte)
            return bool(valeur and Decimal(texte.rstrip(".").strip().replace(",", ".")) == Decimal(attendu))
        if controle == "json":
            valeur = json.loads(texte, object_pairs_hook=objet_json)
            return json.dumps(valeur, sort_keys=True) == json.dumps(attendu, sort_keys=True)
        if controle == "exact":
            return texte == attendu
        if controle == "lignes":
            lignes = texte.splitlines()
            return len(lignes) == len(attendu) and all(
                ligne.startswith("- ") and mot in normaliser(ligne) for ligne, mot in zip(lignes, attendu)
            )
        if controle == "resume":
            maximum, mots, racines = attendu
            norme = normaliser(texte)
            return (len(norme.split()) <= maximum and not re.search(r"[.!?\n]", norme)
                    and all(re.search(rf"\b{re.escape(mot)}\b", norme) for mot in mots)
                    and all(racine in norme for racine in racines))
        return normaliser(texte) in {normaliser(v) for v in attendu}
    except (SyntaxError, ValueError, RecursionError):
        return False


def bilan(exemples, tarif):
    secondes = sum(t["secondes"] for t in exemples)
    tokens = sum(t["tokens"] for t in exemples)
    return dict(score=100 * mean(t["correct"] for t in exemples), taches=len(exemples),
                secondes_tache=secondes / len(exemples), tokens_seconde=tokens / secondes if secondes else None,
                cout_tache=tarif * secondes / (3600 * len(exemples)) if tarif is not None else None)


def executer(profil, generer, progression, tarif=None, *, graines=None):
    graines = GRAINES[profil] if graines is None else graines
    taches = [(domaine, i, tache) for domaine, taches in TACHES.items()
              for i, tache in enumerate(taches[:2] if profil == "express" else taches)]
    exemples = []
    total = len(taches) * len(graines)
    par_graine = defaultdict(lambda: defaultdict(list))
    for graine in graines:
        for domaine, i, (prompt, controle, attendu) in taches:
            texte, tokens, secondes = generer(prompt, graine)
            correct = verifier(texte, controle, attendu)
            par_graine[graine][domaine].append(correct)
            exemples.append(dict(domaine=domaine, id=f"{domaine}-{i+1}", prompt=prompt,
                                 texte=texte, correct=correct, attendu=attendu,
                                 controle=controle, graine=graine, tokens=tokens, secondes=secondes))
            progression(len(exemples), total)
    scores = [sum(POIDS[d] * mean(notes) for d, notes in resultats.items()) / sum(POIDS.values()) * 100
              for resultats in par_graine.values()]
    general = bilan(exemples, tarif) | dict(score=mean(scores), scores_graines=dict(zip(graines, scores)))
    if len(scores) > 1:
        rng = random.Random(190)
        bootstrap = sorted(mean(rng.choices(scores, k=len(scores))) for _ in range(2000))
        general["intervalle95"] = [bootstrap[50], bootstrap[1949]]
    domaines = {d: bilan([e for e in exemples if e["domaine"] == d], tarif) for d in DOMAINES}
    domaines["sciences"]["taux_echec"] = 100 - domaines["sciences"]["score"]
    return dict(version=VERSION, profil=profil, date=datetime.now(timezone.utc).isoformat(),
                domaines={"general": general, **domaines}, exemples=exemples, tarif_horaire=tarif)


def principal():
    import os
    from pathlib import Path
    import sys

    if hasattr(os, "nice"):
        os.nice(10)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    from evaluation import charger_inference
    from modeling_syncro import generer
    from sauvegarde import chemin_checkpoint

    torch.set_num_threads(1)
    chemin, mode, profil, tarif, revision, *options = sys.argv[1:]
    graines = json.loads(options[0]) if options else None
    pagine = (Path(chemin) / "hierarchie.json").is_file() and mode == "int4"
    checkpoint = Path(chemin) / "hierarchie.json" if pagine else chemin_checkpoint(Path(chemin), mode)
    if str(checkpoint.stat().st_mtime_ns) != revision:
        raise RuntimeError("Le checkpoint a changé avant le chargement.")
    if pagine:
        from inference_pages import charger_pages
        (modele, tokenizer, _), cache, _ = charger_pages(Path(chemin), "cpu", 0, 1, False)
    else:
        modele, tokenizer, _ = charger_inference(chemin, mode, "cpu")
    if str(checkpoint.stat().st_mtime_ns) != revision:
        raise RuntimeError("Le checkpoint a changé pendant le chargement.")

    def reponse(question, graine):
        prompt = f"\n\nHuman: {question}\n\nAssistant:"
        stats = {}
        debut = time.perf_counter()
        texte = generer(modele, tokenizer, prompt, 96, .3, graine, top_p=.9,
                        limite_caracteres=False, stats=stats)[len(prompt):].strip()
        return texte, stats["tokens"], time.perf_counter() - debut

    def publier(fait, total):
        print(json.dumps({"progression": f"{fait} / {total}"}), flush=True)

    print(json.dumps({"resultat": executer(profil, reponse, publier, float(tarif) if tarif else None, graines=graines)},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    principal()
