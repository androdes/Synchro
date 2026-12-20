"""Lancement des runs en arrière-plan et suivi temps réel pour Gradio."""
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import gradio as gr

from config import ESSAIS, EXTENSIONS, HUGGINGFACE, IMPORT, MODE_GUI, MODES
from evaluation import lire_resultats
from sauvegarde import chemin_checkpoint, metadata, metadata_finetune
from gui_actions import choix_reprise, lister_essais, sources_disponibles, urls_workers, verifier_chemin_essai
from ui_utils import cartes, figure_experts, figure_live, journal_lisible

def demarrer_entrainement(controleur, script_app, dossier_defaut, appareils, reprise_val, largeur, contexte, couches,
                          etages, experts, top_k, vocab_size, offload, pas, batch, lr, refresh, validation,
                          graine, appareil, source, fichier_train, fichier_val, champ, hf_dataset,
                          hf_config, hf_colonne, hf_split, hf_rows, adam8bit, streaming, partage, gradient_checkpointing, vision=False, geler_llm=False, workers_texte="", finetune=False):
    if appareil not in appareils:
        raise gr.Error("Ce périphérique est indisponible.")
    if source not in sources_disponibles():
        raise gr.Error("Choisis un corpus.")
    chemin_reprise = None
    if reprise_val:
        try:
            chemin_reprise = verifier_chemin_essai(reprise_val, dossier_defaut)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

    try:
        workers = urls_workers(workers_texte)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc

    finetune = bool(chemin_reprise and finetune)
    if chemin_reprise and chemin_checkpoint(chemin_reprise, MODE_GUI).suffix == ".json" and not (workers or finetune):
        raise gr.Error("La reprise de ce manifeste nécessite les URLs de ses workers distants.")

    if chemin_reprise:
        checkpoint = (metadata_finetune(chemin_reprise, MODE_GUI) if finetune
                      else metadata(chemin_reprise, MODE_GUI))
        vision = vision or checkpoint.get("vision", False)
        etages = checkpoint.get("etages", 2)
        del checkpoint

    imports, options_hf = [], []
    if source == HUGGINGFACE:
        from donnees import sources_huggingface
        hf_dataset, hf_colonne = (hf_dataset or "").strip(), (hf_colonne or "").strip()
        if not hf_dataset or not hf_colonne:
            raise gr.Error("Renseigne l’identifiant Hugging Face et la colonne texte.")
        try:
            sources_huggingface(hf_dataset, hf_config, hf_colonne)
            streaming = streaming or "=" in hf_dataset or "," in hf_dataset
            hf_rows = int(hf_rows)
            if hf_rows < (0 if streaming else 1):
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise gr.Error("Identifiant Hugging Face ou nombre de lignes invalide.") from exc
        options_hf = ["--hf-dataset", hf_dataset, "--text-field", hf_colonne,
                      "--hf-split", (hf_split or "train").strip() or "train", "--hf-rows", str(hf_rows)]
        if hf_config and hf_config.strip():
            options_hf.extend(("--hf-config", hf_config.strip()))

    if source == IMPORT:
        if not fichier_train:
            raise gr.Error("Ajoute le fichier d’entraînement.")
        for role, fichier in (("entrainement", fichier_train), ("validation", fichier_val)):
            if fichier:
                chemin = Path(fichier)
                if chemin.suffix.lower() not in EXTENSIONS or not chemin.is_file():
                    raise gr.Error("Choisis un fichier .txt ou .jsonl.")
                imports.append((role, chemin))

    try:
        largeur, contexte, couches, etages, experts, top_k, vocab_size, pas, batch, refresh, validation, graine = map(
            int, (largeur, contexte, couches, etages, experts, top_k, vocab_size, pas, batch, refresh, validation, graine)
        )
        lr = float(lr)
    except (ValueError, TypeError):
        raise gr.Error("Renseigne tous les paramètres numériques.") from None

    if workers and len(workers) != etages - 1:
        raise gr.Error(f"Ce modèle à {etages} étages attend {etages - 1} URL(s) de workers distants.")

    if min(contexte, pas, batch, refresh, validation, etages) < 1 or vocab_size < 128 or largeur < 4 or largeur % 4 or couches < etages:
        raise gr.Error("Vérifie les dimensions (largeur multiple de 4, couches >= étages, vocab >= 128).")
    if experts < 0 or top_k < 1 or (experts and top_k > experts) or not math.isfinite(lr) or lr <= 0:
        raise gr.Error("Paramètres MoE ou taux d'apprentissage invalides.")

    def preparer_lancement():
        if chemin_reprise is not None and not finetune and chemin_reprise.resolve().parent == ESSAIS.resolve():
            destination = chemin_reprise
        else:
            nom = f"{datetime.now():%Y-%m-%d_%H-%M-%S} · {couches}L-{etages}St-{experts}E-d{largeur} · {uuid4().hex[:5]}"
            destination = ESSAIS / nom
            destination.mkdir()
        commande = [
            sys.executable, "-u", str(script_app), "entrainer",
            "--out", str(destination), "--modes", MODE_GUI,
            "--width", str(largeur), "--context", str(contexte),
            "--layers", str(couches), "--etages", str(etages),
            "--experts", str(experts), "--top-k", str(top_k),
            "--vocab-size", str(vocab_size),
            "--steps", str(pas), "--batch-size", str(batch), "--lr", str(lr),
            "--refresh", str(refresh), "--report", str(validation),
            "--seed", str(graine), "--device", appareil, *options_hf,
        ]
        for url in workers:
            commande.extend(("--worker", url))
        if streaming and source == HUGGINGFACE:
            commande.append("--streaming")
        commande.append("--partage" if partage else "--no-partage")
        if gradient_checkpointing:
            commande.append("--gradient-checkpointing")
        if vision:
            commande.append("--vision")
        if geler_llm:
            commande.append("--geler-llm")
        if adam8bit:
            commande.append("--adam8bit")
        if offload:
            commande.append("--offload")
        if chemin_reprise is not None:
            commande.extend(("--finetune" if finetune else "--resume", str(chemin_reprise)))
        if imports:
            dossier_corpus = destination / "corpus"
            for role, original in imports:
                copie = dossier_corpus / (role + original.suffix.lower())
                if vision or finetune:
                    # Le dossier de fine-tuning ne contient pas encore d’artefacts du run.
                    # En vision, les chemins image relatifs dépendent du JSONL d’origine.
                    copie = original
                else:
                    dossier_corpus.mkdir(exist_ok=True)
                    shutil.copyfile(original, copie)
                commande.extend(("--train-file" if role == "entrainement" else "--val-file", str(copie)))
            commande.extend(("--text-field", champ.strip() if champ and champ.strip() else "text"))
            if chemin_reprise is None:
                commande.append("--train-tokenizer")
        return commande, destination

    try:
        controleur.demarrer(preparer_lancement, couches=couches, etages=etages, experts=experts)
    except RuntimeError as exc:
        raise gr.Error(str(exc)) from exc

    genre = f"· {experts} experts" if experts else "· dense"
    action_txt = "Fine-tuning lancé" if finetune else "Reprise lancée" if chemin_reprise else "Entraînement lancé"
    return f"**{action_txt}** · {couches} couches en {etages} étages {genre}."

def arreter_entrainement(controleur):
    if not controleur.arreter():
        return "**Aucun entraînement en cours.**"
    return "**Arrêt demandé** · sauvegarde après le paquet en cours."


def actualiser_etat(controleur, ancien, reference, dossier_defaut, a_cuda):
    t = controleur.etat()
    if t is None:
        return gr.skip(), cartes(reference, a_cuda=a_cuda), *([gr.skip()] * 7)
    code = t["code"]
    signature = [t["id"], t["mtime"], code, t["stop"], t["nb_saves"]]
    if signature == ancien:
        return (gr.skip(),) * 9
    journal = t["contenu"]
    lignes_j = journal.splitlines()
    mesures, derniers = {}, []
    for ligne in lignes_j:
        mode, _, data = ligne.partition(" ")
        if mode in MODES and data.startswith("{"):
            try:
                r = json.loads(data)
                mesures.setdefault(mode, []).append(r)
                derniers.append(r)
            except json.JSONDecodeError:
                pass
    etat = ("Arrêt en cours" if t["stop"] else "En cours") if code is None else (
        "Arrêté" if ("ARRET" in lignes_j or t["stop"]) else (
            "Terminé" if code == 0 else f"Erreur d’entraînement (code {code})"
        )
    )
    genre = f"{t['experts']} experts" if t["experts"] else "dense"
    details = f"**{etat}** · {t['couches']} couches ({t.get('etages', 2)} étages) · {genre}"
    r = derniers[-1] if derniers else None
    choix, choix_rep = gr.skip(), gr.skip()
    meme_run = ancien is not None and ancien[0] == signature[0]
    precedent = ancien[4] if meme_run else 0
    vient_de_finir = code is not None and (not meme_run or ancien[2] is None)
    if t["nb_saves"] > precedent or vient_de_finir:
        sauvegardes = lire_resultats(t["dossier"])
        if sauvegardes:
            choix = gr.update(choices=lister_essais(dossier_defaut), value=str(t["dossier"]))
            choix_rep = gr.update(choices=choix_reprise(dossier_defaut))
            details += " · Snapshot disponible dans **Génération**."
        elif vient_de_finir:
            choix = gr.update(choices=lister_essais(dossier_defaut))
            choix_rep = gr.update(choices=choix_reprise(dossier_defaut))
    return (details, cartes(r, code is None, a_cuda), figure_live(mesures),
            figure_experts(r.get("charge_experts") if r else None),
            journal_lisible(journal), signature, choix, choix, choix_rep)
