"""Construit un dépôt Hugging Face local à partir d'un checkpoint Syncro."""
from html import escape
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE

from config import champs_largeurs, CHAMPS_LARGEURS
from config import ESSAIS, MODE_GUI, CHAMPS_REPARTITION, champs_repartition
from evaluation import mode_modele
from modeling_syncro import construire_modele, generer
from sauvegarde import CHAMPS_VISION, chemin_checkpoint, etat_eclate, etat_rope, metadata


def lire_checkpoint(run, temporaire):
    mode = mode_modele(run) or MODE_GUI
    meilleur = run / "meilleur.pt"
    chemin = meilleur if meilleur.is_file() else chemin_checkpoint(run, mode)
    if not chemin.is_file():
        raise ValueError(f"Aucun checkpoint d’inférence dans {run}.")
    checkpoint = metadata(chemin, mode)
    if chemin.suffix == ".json":
        return checkpoint, etat_eclate(chemin, checkpoint, temporaire), mode
    if "state" in checkpoint:
        return checkpoint, etat_rope(checkpoint), mode

    # Certains meilleurs poids sont sauvegardés comme state_dict seul.
    if not checkpoint or not all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        raise ValueError(f"Format de poids inconnu dans {chemin.name}.")
    base = chemin_checkpoint(run, mode)
    if base == chemin or not base.is_file():
        raise ValueError("Un state_dict seul nécessite le checkpoint d’origine pour sa configuration.")
    settings = metadata(base, mode)
    champs = ("tokenizer", "vocab", "contexte", "width", "contexte_direct", "layers",
              "etages", "experts", "top_k", "partage", "porte_contexte", "attention_config", *CHAMPS_REPARTITION, *CHAMPS_LARGEURS, *CHAMPS_VISION)
    config = {k: settings[k] for k in champs if k in settings}
    return config, etat_rope(dict(config, state=checkpoint)), mode


def configuration(checkpoint):
    config = dict(model_type="syncro-moe", architectures=["Modele"], torch_dtype="bfloat16",
                  vocab=checkpoint["vocab"], contexte=checkpoint["contexte"], width=checkpoint["width"],
                  porte_contexte=checkpoint.get("porte_contexte", False),
                  contexte_direct=checkpoint["contexte_direct"], layers=checkpoint.get("layers", 4),
                  etages=checkpoint.get("etages", 2), experts=checkpoint.get("experts", 0),
                  top_k=checkpoint.get("top_k", 2), partage=checkpoint.get("partage", False),
                  vision=checkpoint.get("vision", False), **champs_repartition(checkpoint), **champs_largeurs(checkpoint))
    if checkpoint.get("attention_config"):
        config["attention_config"] = checkpoint["attention_config"]
    config.update({k: checkpoint[k] for k in CHAMPS_VISION if k in checkpoint})
    return config


def compter_parametres(config, etat):
    dernier = f"normes_sortie.{config['etages'] - 1}."
    actifs = 0
    for nom, tenseur in etat.items():
        route = re.search(r"^etages\.(\d+)\..*\.mlp\.1\.experts\.(\d+)\.", nom)
        if route:
            etage, expert = map(int, route.groups())
            seuils = config.get("top_k_etages")
            seuil = seuils[etage] if seuils is not None else config["top_k"]
            if expert >= seuil:
                continue
        if nom.startswith("normes_sortie.") and not nom.startswith(dernier):
            continue
        if nom.startswith("projecteur_vision."):
            continue
        actifs += tenseur.numel()
    return sum(t.numel() for t in etat.values()), actifs


def mesures_run(checkpoint, racine, mode):
    pas = checkpoint.get("step")
    mesures = {}
    fiche = racine / f"{mode}.json"
    if fiche.is_file() and pas is not None:
        candidat = json.loads(fiche.read_text(encoding="utf-8"))
        if candidat.get("step") == pas:
            mesures = candidat
    mesures.update({k: checkpoint[k] for k in ("step", "train_tokens", "history", "progression_flux") if k in checkpoint})
    derniere = next((ligne for ligne in reversed(mesures.get("history", []))
                     if "validation_bpb" in ligne and ligne.get("step", 0) <= pas), {}) if pas is not None else {}
    return mesures, derniere


FICHIERS_PUBLICS = frozenset({"model.safetensors", "tokenizer_bpe.json", "config.json", "README.md"})
CONFIG_PUBLIQUE = frozenset({
    "num_hidden_layers", "hidden_size", "vocab_size", "max_position_embeddings", "torch_dtype",
})
INTERNE = re.compile(
    r"opt_state|entrainement\.log|avec\.json|modeling_syncro|pertes?_etages?|"
    r"(?<![^\W_])(?:[ée]tages?|workers?|offload)(?![^\W_])|local[-_ ]loss",
    re.IGNORECASE,
)


def noms_publics(etat):
    # Aucun nom de module Syncro n’est écrit dans l’en-tête safetensors.
    return {f"t{i:06d}": etat[nom] for i, nom in enumerate(sorted(etat))}


def model_card(titre, config, total, actifs, validation, exemples):
    bpb = validation.get("validation_bpb")
    affichage_bpb = f"{bpb:.4f}" if bpb is not None else "Non renseigné / Unrecorded"
    sorties = "\n\n".join(f"**{escape(prompt)}**\n\n<pre>{escape(reponse)}</pre>" for prompt, reponse in exemples)
    return f"""---
language: [fr, en, code]
license: apache-2.0
tags: [french, text-generation, code]
pipeline_tag: text-generation
---

# {titre}

Modèle expérimental Syncro pour la génération de texte en français et
en anglais, ainsi que de code.

An experimental Syncro model for French and English text generation and coding.

| Mesure / Metric | Valeur / Value |
|---|---:|
| Paramètres totaux publiés / Published parameters | {total:,} |
| Paramètres actifs par token texte / Active parameters per text token | {actifs:,} |
| Fenêtre de contexte / Context window | {config['max_position_embeddings']:,} tokens |
| Langues / Languages | Français, English, code |
| BPB final de validation / Final validation BPB | {affichage_bpb} |

## Exemples réels / Generated examples

{sorties or "Aucun exemple joint à cet aperçu. / No examples included in this preview."}

## Limites / Limitations

Modèle expérimental. Les réponses peuvent contenir des hallucinations et le
code peut être incorrect. Vérifiez les faits et testez le code avant usage.
Le BPB provient de la validation du run.

Experimental model. Outputs may hallucinate and generated code may be
incorrect. Verify facts and test code before use. BPB comes from the run’s
validation.

## Format des poids / Weights format

Ce paquet contient des poids Safetensors BF16 aux noms de tenseurs anonymisés.
Un chargeur compatible avec cette convention est nécessaire.

This BF16 Safetensors package uses anonymized tensor names and requires a
loader that supports this convention.
"""


def titre_public(repo_id):
    if repo_id and (not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo_id) or INTERNE.search(repo_id)):
        raise ValueError("--repo-id doit être un identifiant public au format utilisateur/nom-modele.")
    return repo_id or "Syncro"


def fiche_publique(run, checkpoint, etat, mode, repo_id, exemples=()):
    racine = run if run.is_dir() else run.parent
    interne = configuration(checkpoint)
    if set(interne.get("attention_config") or {}) - {"groupe"}:
        raise ValueError("Le format public actuel ne décrit pas l’attention personnalisée. Conserve le checkpoint Syncro.")
    config = dict(num_hidden_layers=interne["layers"], hidden_size=interne["width"],
                  vocab_size=interne["vocab"], max_position_embeddings=interne["contexte"],
                  torch_dtype="bfloat16")
    total, actifs = compter_parametres(interne, etat)
    _, validation = mesures_run(checkpoint, racine, mode)
    carte = model_card(titre_public(repo_id), config, total, actifs, validation, exemples)
    return config, carte


def verifier_export_public(dossier):
    from safetensors import safe_open
    from tokenizers import Tokenizer

    elements = list(dossier.iterdir())
    if {p.name for p in elements} != FICHIERS_PUBLICS or any(not p.is_file() or p.is_symlink() for p in elements):
        raise ValueError("L’export doit contenir exactement les quatre fichiers publics.")
    config = json.loads((dossier / "config.json").read_text(encoding="utf-8"))
    if (config.keys() != CONFIG_PUBLIQUE or config["torch_dtype"] != "bfloat16"
            or any(type(config[k]) is not int or config[k] <= 0 for k in CONFIG_PUBLIQUE - {"torch_dtype"})):
        raise ValueError("Configuration publique inattendue.")
    if INTERNE.search((dossier / "README.md").read_text(encoding="utf-8")):
        raise ValueError("Référence interne détectée dans la fiche publique.")
    tokenizer = Tokenizer.from_file(str(dossier / "tokenizer_bpe.json"))
    if not isinstance(tokenizer.model, BPE) or tokenizer.get_vocab_size() != config["vocab_size"]:
        raise ValueError("Le tokenizer public est incompatible.")
    # La sérialisation canonique exclut tout champ additionnel ; les chaînes
    # lexicales du vocabulaire et les règles de fusion conservent leur sens.
    if tokenizer.to_str() != (dossier / "tokenizer_bpe.json").read_text(encoding="utf-8"):
        raise ValueError("Le tokenizer public contient des données hors sérialisation canonique.")
    with safe_open(str(dossier / "model.safetensors"), framework="pt") as poids:
        cles = poids.keys()
        if (not cles or poids.metadata() != {"format": "pt"} or
                any(k != f"t{i:06d}" or poids.get_slice(k).get_dtype() != "BF16" for i, k in enumerate(cles))):
            raise ValueError("L’en-tête des poids contient des noms, types ou métadonnées inattendus.")
    return config


def previsualiser_hf(run, repo_id=None):
    titre_public(repo_id)
    with TemporaryDirectory(prefix="syncro-card-") as tmp:
        checkpoint, etat, mode = lire_checkpoint(run, Path(tmp))
        return fiche_publique(run, checkpoint, poids_inference(checkpoint, etat), mode, repo_id)[1]


def poids_inference(checkpoint, etat):
    finale = f"normes_sortie.{checkpoint.get('etages', 2) - 1}."
    return {nom: t for nom, t in etat.items()
            if not nom.startswith("normes_sortie.") or nom.startswith(finale)}


def generer_exemples(checkpoint, etat, tokenizer):
    modele = construire_modele(configuration(checkpoint))
    manquants, inattendus = modele.load_state_dict(etat, assign=True, strict=False)
    attendus = {f"normes_sortie.{i}.{champ}" for i in range(modele.nb_etages - 1) for champ in ("weight", "bias")}
    if set(manquants) != attendus or inattendus:
        raise ValueError("Le checkpoint ne correspond pas à la configuration d’inférence.")
    modele.eval()
    exemples = []
    for prompt in ("La capitale de la France est", "def addition(a, b):\n    "):
        texte = generer(modele, tokenizer, prompt, maximum=8, seed=19, brut=True, limite_caracteres=False)
        sortie = texte[len(prompt):].strip()
        if sortie and not INTERNE.search(sortie):
            exemples.append((prompt, sortie))
    return exemples


def exporter_hf(run, out, repo_id=None):
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise RuntimeError("Installe safetensors pour créer l’export public.") from exc

    run, out = Path(run).expanduser(), Path(out).expanduser()
    if not run.exists():
        run = ESSAIS / run
    titre_public(repo_id)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"Le dossier d’export n’est pas vide · {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    racine = run if run.is_dir() else run.parent
    with TemporaryDirectory(prefix="syncro-hf-", dir=out.parent) as espace:
        temporaire = Path(espace)
        checkpoint, etat, mode = lire_checkpoint(run, temporaire)
        texte_tokenizer = checkpoint.get("tokenizer", {}).get("json")
        if not texte_tokenizer:
            texte_tokenizer = (racine / "tokenizer_bpe.json").read_text(encoding="utf-8")
        tokenizer = Tokenizer.from_str(texte_tokenizer)
        etat = {cle: t.to(torch.bfloat16).contiguous() for cle, t in poids_inference(checkpoint, etat).items()}
        # Les normalisations intermédiaires ne servent qu’à l’entraînement.
        config, carte = fiche_publique(run, checkpoint, etat, mode, repo_id, generer_exemples(checkpoint, etat, tokenizer))
        del checkpoint
        paquet = temporaire / "paquet"
        paquet.mkdir()
        save_file(noms_publics(etat), paquet / "model.safetensors", metadata={"format": "pt"})
        (paquet / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        (paquet / "tokenizer_bpe.json").write_text(tokenizer.to_str(), encoding="utf-8")
        (paquet / "README.md").write_text(carte, encoding="utf-8")
        verifier_export_public(paquet)
        paquet.rename(out)
    return out, config
