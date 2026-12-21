"""Portable loader for a pinned, verified Synchro inference package."""
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from safetensors.torch import load_file
from modeling_syncro import construire_modele, generer, jetons_prompt


def charger(dossier, config):
    dossier = Path(dossier)
    modele = construire_modele(config)
    prefix = f"normes_sortie.{modele.nb_etages - 1}."
    attendu = modele.state_dict()
    noms = sorted(n for n in attendu if not n.startswith("normes_sortie.") or n.startswith(prefix))
    poids = load_file(dossier / "model.safetensors")
    if set(poids) != {f"t{i:06d}" for i in range(len(noms))}:
        raise ValueError("Unexpected tensor inventory")
    state = {nom: poids[f"t{i:06d}"] for i, nom in enumerate(noms)}
    for nom in set(attendu) - set(noms):
        state[nom] = state[prefix + nom.rsplit(".", 1)[1]]
    modele.load_state_dict(state, strict=True, assign=True)
    tok = Tokenizer.from_file(str(dossier / "tokenizer_bpe.json"))
    if tok.get_vocab_size() != config["vocab"] or tok.token_to_id("[EOS]") != 3:
        raise ValueError("Unexpected tokenizer")
    return modele.float().eval(), tok


def contenu(message):
    texte = message["content"]
    if isinstance(texte, list):
        return "".join(x.get("text", "") for x in texte if x.get("type") == "text")
    return str(texte)


def prompt_compact(tok, message, historique, assistant, budget):
    def tour(question):
        return f"\n\nHuman: {question}\n\nAssistant:"
    prompt = tour(message.strip()) if assistant else message
    if len(jetons_prompt(tok, prompt)) > budget:
        raise ValueError("Message trop long. Raccourcis-le ou réduis la réponse. / Shorten the prompt or reply length.")
    if assistant:
        for i in range(len(historique)-1, 0, -2):
            q, r = historique[i-1:i+1]
            if (q["role"], r["role"]) != ("user", "assistant"):
                break
            essai = tour(contenu(q)) + " " + contenu(r) + prompt
            if len(jetons_prompt(tok, essai)) > budget:
                break
            prompt = essai
    return prompt


def repondre(modele, tok, message, historique, assistant, maximum, temperature, top_p, graine):
    maximum = min(max(int(maximum), 1), 256, modele.contexte-1)
    if not message.strip() or len(message) > 16000:
        raise ValueError("Message vide ou trop long. / Empty or oversized prompt.")
    prompt = prompt_compact(tok, message, historique, assistant, modele.contexte-maximum)
    sortie = generer(modele, tok, prompt, maximum=maximum, temperature=float(temperature),
                     top_p=float(top_p), seed=None if int(graine)<0 else int(graine),
                     brut=not assistant, limite_caracteres=False)
    return sortie[len(prompt):].strip()
