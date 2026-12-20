"""Prépare un corpus SFT de développement en français."""
import json
from datasets import load_dataset

BANNIS = (
    "modèle de langue", "en tant qu'ia", "en tant que modèle",
    "intelligence artificielle développée", "as an ai", "language model"
)

def propre(txt: str) -> str:
    return txt.replace("\\n", "\n").replace("\\t", "\t").strip()

def est_valide(q: str, r: str) -> bool:
    if len(q) < 4 or len(r) < 12 or len(r) > 2500:
        return False
    low = r.lower()
    return not any(b in low for b in BANNIS)

exemples = []

# 1. Salutations et échanges naturels (anti-tic robotique)
salutations = [
    ("Bonjour", "Salut ! Comment puis-je t'aider aujourd'hui ?"),
    ("Salut, ça va ?", "Salut ! Ça va très bien, merci. Sur quoi travailles-tu ?"),
    ("Qui es-tu ?", "Je suis ton assistant local spécialisé en développement et en français. Que veux-tu faire ?"),
    ("Tu peux m'aider à coder ?", "Bien sûr. Dis-moi quel langage tu utilises et ce que tu veux construire."),
    ("Merci beaucoup", "Avec plaisir ! N'hésite pas si tu as d'autres questions."),
]
for _ in range(15):
    for q, r in salutations:
        exemples.append(f"\n\nHuman: {q}\n\nAssistant: {r}")

# 2. Instructions & raisonnement en français (Alpaca-GPT4-French)
ds_fr = load_dataset("FreedomIntelligence/alpaca-gpt4-french", split="train", streaming=True)
n = 0
for row in ds_fr:
    convs = row.get("conversations") or []
    if len(convs) >= 2:
        q, r = propre(convs[0].get("value", "")), propre(convs[1].get("value", ""))
        if est_valide(q, r):
            exemples.append(f"\n\nHuman: {q}\n\nAssistant: {r}")
            n += 1
            if n >= 2500:
                break

# 3. Code expliqué proprement (Magicoder)
ds_code = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
n = 0
for row in ds_code:
    q, r = propre(row.get("problem", "")), propre(row.get("solution", ""))
    if est_valide(q, r):
        exemples.append(f"\n\nHuman: {q}\n\nAssistant: {r}")
        n += 1
        if n >= 2000:
            break

# 4. Dialogues naturels (OpenAssistant)
ds_oasst = load_dataset("OpenAssistant/oasst1", split="train", streaming=True)
messages = {}
for i, row in enumerate(ds_oasst):
    if i > 25000:
        break
    messages[row["message_id"]] = row
n = 0
for row in messages.values():
    if row.get("role") == "assistant" and row.get("lang") in ("fr", "en"):
        parent = messages.get(row.get("parent_id"))
        if parent and parent.get("role") == "prompter":
            q, r = propre(parent["text"]), propre(row["text"])
            if est_valide(q, r):
                exemples.append(f"\n\nHuman: {q}\n\nAssistant: {r}")
                n += 1
                if n >= 1000:
                    break

import random
random.seed(42)
random.shuffle(exemples)

out_path = "sft_dev_fr_propre.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for ex in exemples:
        f.write(json.dumps({"text": ex}, ensure_ascii=False) + "\n")

print(f"Dataset SFT propre généré : {len(exemples)} exemples dans {out_path}")
