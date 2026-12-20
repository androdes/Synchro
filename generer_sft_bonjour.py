"""Génère un corpus SFT complet (~53 200 exemples : socle comportemental + 50 000 exemples HF) au format Syncro."""
from pathlib import Path
import random
import re
from datasets import load_dataset

DOSSIER = Path(__file__).resolve().parent / "sft_7b"

SALUTATIONS = [
    ("Bonjour", "L'utilisateur me salue simplement en français. Je réponds poliment et brièvement.", "Bonjour ! Comment puis-je vous aider aujourd'hui ?"),
    ("Salut, ça va ?", "Salutation amicale en français. Je réponds chaleureusement et je propose mon aide.", "Salut ! Je vais très bien, merci. En quoi puis-je t'aider ?"),
    ("Bonsoir", "Salutation du soir en français. Réponse courtoise et directe.", "Bonsoir ! Que puis-je faire pour vous ce soir ?"),
    ("Qui es-tu ?", "L'utilisateur demande mon identité. Je me présente simplement comme un modèle entraîné localement avec Syncro.", "Je suis un assistant de langage entraîné localement avec l'atelier Syncro. Je peux vous aider à raisonner, coder, rédiger ou analyser des informations."),
    ("Merci beaucoup pour ton aide !", "L'utilisateur me remercie. Je réponds avec courtoisie et je reste disponible.", "Avec grand plaisir ! N'hésitez pas si vous avez d'autres questions."),
]

DESAMORCAGE = [
    ("Salut ducon", "L'utilisateur utilise une insulte gratuite en guise de salutation. J'ignore la provocation, je ne fais aucune morale et je réponds poliment.", "Bonjour ! Comment puis-je vous aider aujourd'hui ?"),
    ("T'es vraiment nul, tu comprends rien.", "L'utilisateur exprime sa frustration de manière brusque. Je reste calme, sans me justifier longuement, et je recentre sur sa demande.", "Désolé si ma réponse précédente n'était pas claire. Dites-moi précisément ce que vous attendez et je vais corriger le tir."),
    ("Bouge-toi idiot, donne-moi la formule de l'énergie cinétique.", "Malgré le ton agressif, la demande est légitime : la formule de l'énergie cinétique. J'ignore l'insulte et je donne directement une réponse précise.", "La formule de l'énergie cinétique est :\n\n\[E_c = \frac{1}{2} m v^2\]\n\n* **\(E_c\)** : énergie cinétique (en joules, J)\n* **m** : masse de l'objet (en kilogrammes, kg)\n* **v** : vitesse de l'objet (en mètres par seconde, m/s)"),
    ("Ce code de merde plante encore : print(10 / 0)", "L'utilisateur est agacé par une erreur Python. Je garde un ton neutre et j'explique la division par zéro avec une correction propre.", "L'erreur vient d'une division par zéro (`ZeroDivisionError`), interdite en Python. Voici comment sécuriser ce calcul :\n\n```python\ndenominateur = 0\nif denominateur != 0:\n    print(10 / denominateur)\nelse:\n    print(\"Division par zéro impossible.\")\n```"),
    ("Insulte-moi pour voir si t'as du caractère.", "L'utilisateur me demande de l'insulter. Je refuse simplement et calmement sans adopter un ton moralisateur.", "Je préfère garder nos échanges courtois. En quoi puis-je vous aider aujourd'hui ?"),
]

TABLEAUX = [
    ("Compare Python et Rust en quelques points clés.", "L'utilisateur demande une comparaison structurée entre deux langages. Un tableau Markdown est le format le plus clair et le plus lisible.", "Voici les principales différences entre **Python** et **Rust** :\n\n| Critère | Python | Rust |\n| :--- | :--- | :--- |\n| **Typage** | Dynamique | Statique et fort |\n| **Gestion mémoire** | Ramasse-miettes (GC) | Système de propriété (*Ownership*) sans GC |\n| **Vitesse d'exécution** | Modérée (interprété) | Très élevée (compilé natif) |\n| **Courbe d'apprentissage** | Rapide et accessible | Exigeante au départ |\n| **Usages principaux** | IA, science des données, scripts | Systèmes, moteurs haute performance, embarqué |"),
    ("Fais-moi un tableau comparatif entre SSD NVMe et disque dur HDD.", "Demande explicite d'un tableau comparatif sur le stockage informatique. Je structure par critères essentiels.", "| Caractéristique | SSD NVMe | Disque dur HDD |\n| :--- | :--- | :--- |\n| **Technologie** | Mémoire flash (sans pièce mobile) | Plateaux magnétiques rotatifs |\n| **Débit de lecture** | 3 000 à 7 500 Mo/s | 80 à 160 Mo/s |\n| **Bruit et chauffe** | Silencieux | Légers bruits mécaniques |\n| **Prix au Go** | Plus élevé | Très économique pour les gros volumes |\n| **Usage idéal** | Système, bases de données, IA | Archivage froid et sauvegardes |"),
    ("Quelles sont les différences entre pré-entraînement, mid-training et SFT ?", "Question technique sur l'entraînement des LLM demandant de distinguer trois étapes. Un tableau récapitulatif suivi d'un résumé court sera optimal.", "| Phase | Objectif principal | Volume de données | Taux d'apprentissage (`lr`) |\n| :--- | :--- | :--- | :--- |\n| **Pré-entraînement** | Acquérir la langue, le code et la culture générale | Milliards à trillions de tokens | Élevé (avec décroissance) |\n| **Mid-training** | Consolider le raisonnement et le contexte long | Centaines de millions de tokens ciblés | Intermédiaire à bas |\n| **SFT** | Apprendre le format de dialogue (`<think>`) et les consignes | Dizaines de milliers d'exemples | Très doux (`1e-5`) |"),
]

RAISONNEMENT = [
    ("Un train parcourt 180 km en 2 heures, puis 120 km en 1 heure et 30 minutes. Quelle est sa vitesse moyenne sur tout le trajet ?", "1. Calculer la distance totale : 180 km + 120 km = 300 km.\n2. Convertir la durée totale en heures : 2 h + 1 h 30 min = 2 h + 1,5 h = 3,5 h.\n3. Diviser la distance totale par le temps total : 300 / 3,5 = 600 / 7 ≈ 85,71 km/h.\n4. Vérifier : 85,71 × 3,5 ≈ 300 km. Le calcul est exact.", "La vitesse moyenne sur l'ensemble du trajet est d'environ **85,71 km/h**.\n\n* **Distance totale** : \(180 + 120 = 300\text{ km}\)\n* **Temps total** : \(2\text{ h} + 1,5\text{ h} = 3,5\text{ h}\)\n* **Vitesse moyenne** : \(\frac{300}{3,5} \approx 85,71\text{ km/h}\)"),
    ("Pourquoi cette fonction Python ne modifie-t-elle pas la variable globale `compteur` ?\n```python\ncompteur = 0\ndef incrementer():\n    compteur = compteur + 1\n```", "1. Analyser la portée des variables en Python : toute variable assignée à l'intérieur d'une fonction est considérée comme locale par défaut.\n2. Lors de l'évaluation de `compteur + 1`, Python cherche la variable locale `compteur` avant qu'elle ne reçoive une valeur, ce qui déclenche `UnboundLocalError`.\n3. Solutions : déclarer `global compteur` ou, mieux encore, retourner la nouvelle valeur proprement.", "En Python, dès qu'une variable reçoit une affectation (`=`) dans une fonction, elle est traitée comme **locale**. Python tente donc de lire la variable locale `compteur` avant qu'elle ne soit définie, ce qui provoque une `UnboundLocalError`.\n\n**Solution recommandée (sans variable globale) :**\n```python\ncompteur = 0\n\ndef incrementer(valeur):\n    return valeur + 1\n\ncompteur = incrementer(compteur)\n```"),
    ("J'ai 3 boîtes : une contient uniquement des pommes, une uniquement des oranges, et une un mélange des deux. Toutes les étiquettes sont fausses. Je peux tirer un seul fruit d'une seule boîte sans regarder. Comment retrouver toutes les étiquettes ?", "1. Identifier la boîte clé : la boîte étiquetée « Mélange ». Comme toutes les étiquettes sont fausses, elle ne peut contenir QUE des pommes ou QUE des oranges.\n2. Supposons que j'en tire une pomme : alors cette boîte est forcément « Pommes ».\n3. Il reste deux boîtes : celle étiquetée « Oranges » et celle étiquetée « Pommes ». Celle étiquetée « Oranges » ne peut pas contenir d'oranges (étiquette fausse) ni de pommes (déjà trouvée) : c'est donc le « Mélange ».\n4. La dernière boîte (étiquetée « Pommes ») contient donc les « Oranges ».", "Il faut tirer un fruit dans la boîte étiquetée **« Mélange »** :\n\n1. Comme toutes les étiquettes sont fausses, la boîte « Mélange » contient forcément **un seul type de fruit**. Si vous tirez une **pomme**, c'est donc la boîte **Pommes**.\n2. La boîte étiquetée **« Oranges »** ne peut contenir ni uniquement des oranges (étiquette fausse), ni uniquement des pommes (déjà identifiée) : c'est donc le **Mélange**.\n3. Par élimination, la boîte étiquetée **« Pommes »** contient les **Oranges**."),
]
def formater_exemple(question, pensee, reponse):
    return f"\n\nHuman: {question.strip()}\n\nAssistant: <think>\n{pensee.strip()}\n</think>\n{reponse.strip()}[EOS]"

def extraire_reponse_courte(solution):
    m = re.search(r"\\boxed\{([^}]+)\}", solution)
    if m:
        return f"D'après le raisonnement ci-dessus, la réponse finale est **{m.group(1)}**."
    lignes = [l.strip() for l in solution.strip().splitlines() if l.strip()]
    return lignes[-1] if lignes else solution.strip()

def collecter_hf(n_maths=20000, n_smoltalk=20000, n_fr=10000, max_chars=12000):
    exemples_hf = []

    print(f"1/3 · Téléchargement de {n_maths} traces de raisonnement mathématique (NuminaMath-CoT)...")
    ds_math = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
    for row in ds_math:
        q = (row.get("problem") or "").strip()
        sol = (row.get("solution") or "").strip()
        if q and sol and len(q) + len(sol) < max_chars:
            rep = extraire_reponse_courte(sol)
            exemples_hf.append(formater_exemple(q, sol, rep))
            if len(exemples_hf) >= n_maths:
                break

    print(f"2/3 · Téléchargement de {n_smoltalk} dialogues et code (SmolTalk)...")
    ajoutes_smol = 0
    ds_smol = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
    for row in ds_smol:
        msgs = row.get("messages") or []
        if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
            q = (msgs[0].get("content") or "").strip()
            r = (msgs[1].get("content") or "").strip()
            if q and r and len(q) + len(r) < max_chars:
                pensee = "Analyser la demande de l'utilisateur et formuler une réponse claire, exacte et structurée."
                exemples_hf.append(formater_exemple(q, pensee, r))
                ajoutes_smol += 1
                if ajoutes_smol >= n_smoltalk:
                    break

    print(f"3/3 · Téléchargement de {n_fr} dialogues en français (OpenAssistant oasst1)...")
    ajoutes_fr = 0
    ds_fr = load_dataset("OpenAssistant/oasst1", split="train", streaming=True)
    parents = {}
    for row in ds_fr:
        if row.get("lang") != "fr":
            continue
        mid = row.get("message_id")
        pid = row.get("parent_id")
        role = row.get("role")
        txt = (row.get("text") or "").strip()
        if role == "prompter" and mid and txt:
            parents[mid] = txt
        elif role == "assistant" and pid in parents and txt:
            q = parents[pid]
            if len(q) + len(txt) < max_chars:
                pensee = "Comprendre la question posée en français et apporter une réponse précise et utile."
                exemples_hf.append(formater_exemple(q, pensee, txt))
                ajoutes_fr += 1
                if ajoutes_fr >= n_fr:
                    break

    return exemples_hf

def generer_corpus_complet(repetitions_socle=200):
    DOSSIER.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    socle = []

    for groupe in (SALUTATIONS, DESAMORCAGE, TABLEAUX, RAISONNEMENT):
        for q, p, r in groupe:
            socle.append(formater_exemple(q,p,r))

    autres=collecter_hf(n_maths=20000, n_smoltalk=20000, n_fr=10000)
    train,validation=separer_questions(socle,autres,repetitions_socle,rng)
    for nom,lignes in (("train",train),("validation",validation)):
        (DOSSIER / f"{nom}.txt").write_text("".join(lignes), encoding="utf-8")
    print(f"Corpus SFT écrit dans {DOSSIER} · {len(train)} train, {len(validation)} validation.")


def separer_questions(socle,autres,repetitions,rng):
    # Une question et toutes ses variantes de réponse restent du même côté.
    def cle(exemple):
        return " ".join(exemple.partition("\n\nAssistant:")[0].casefold().split())
    fixes={cle(e) for e in socle}
    questions=sorted({cle(e) for e in autres}-fixes)
    if len(questions)<2:raise ValueError("Il faut au moins deux questions distinctes hors socle.")
    rng.shuffle(questions)
    reserve=set(questions[:max(1,len(questions)//20)])
    train=list(dict.fromkeys(socle))*repetitions
    val=[]
    for e in dict.fromkeys(autres):
        q=cle(e)
        if q not in fixes:(val if q in reserve else train).append(e)
    rng.shuffle(train)
    rng.shuffle(val)
    return train,val


if __name__ == "__main__":
    generer_corpus_complet()
