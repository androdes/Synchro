"""Logique métier et callbacks de l'interface Gradio."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import torch

from config import BOS, DATA_DIR, ESSAIS, HUGGINGFACE, IMPORT, MODE_GUI, TOKENIZER_DEFAULT, WIKIPEDIA
from modele import Modele
from evaluation import charger, mode_modele, runs_essais
from sauvegarde import chemin_checkpoint, metadata

def urls_workers(texte):
    urls = [valeur.strip().rstrip("/") for valeur in (texte or "").split(",") if valeur.strip()]
    for url in urls:
        try:
            u = urlsplit(url)
            port = u.port
            valide = (u.scheme in ("http", "https") and u.hostname and u.username is None
                      and u.password is None and not u.query and not u.fragment
                      and port != 0 and not any(caractere.isspace() for caractere in url))
        except ValueError:
            valide = False
        if not valide:
            raise ValueError(f"URL de worker invalide · {url}")
    if len(set(urls)) != len(urls):
        raise ValueError("Indique une URL distincte par worker.")
    return urls


def interroger_worker(url):
    destination = urlsplit(url)
    connexion = HTTPSConnection if destination.scheme == "https" else HTTPConnection
    client = connexion(destination.hostname, destination.port, timeout=1.2)
    jeton = os.environ.get("SYNCRO_WORKER_TOKEN")
    entetes = {"Authorization": f"Bearer {jeton}"} if jeton else {}
    resultat = {"url": url}
    try:
        client.request("GET", destination.path + "/etat", headers=entetes)
        reponse = client.getresponse()
        if reponse.status in (401, 403):
            return dict(resultat, statut="Accès refusé")
        if reponse.status in (404, 501):
            return dict(resultat, statut="État indisponible")
        if reponse.status != 200:
            return dict(resultat, statut=f"Erreur HTTP {reponse.status}")
        etat = json.loads(reponse.read(4096))
        if not isinstance(etat, dict) or type(etat.get("etage")) is not int:
            return dict(resultat, statut="Réponse inattendue")
        return dict(resultat, statut="En ligne", etage=etat["etage"], pas=etat.get("step"),
                    device=etat.get("device"), vram_libre=etat.get("vram_libre"),
                    vram_totale=etat.get("vram_totale"))
    except (OSError, HTTPException):
        return dict(resultat, statut="Hors ligne")
    except ValueError:
        return dict(resultat, statut="Réponse inattendue")
    finally:
        client.close()


def etats_workers(texte):
    urls = urls_workers(texte)
    if not urls:
        return []
    with ThreadPoolExecutor(max_workers=min(len(urls), 16)) as pool:
        return list(pool.map(interroger_worker, urls))


def sources_disponibles():
    sources = [HUGGINGFACE, IMPORT]
    if all(p.is_file() for p in (DATA_DIR / "train.txt", DATA_DIR / "validation.txt", TOKENIZER_DEFAULT)):
        sources.insert(0, WIKIPEDIA)
    return sources


def lister_essais(dossier_defaut, mode=None):
    fourni = [("Modèle Wikipédia fourni", str(dossier_defaut))] if mode_modele(dossier_defaut) else []
    if mode and not chemin_checkpoint(dossier_defaut, mode).is_file():
        fourni = []
    return fourni + [
        (chemin.name, str(chemin))
        for chemin, _ in runs_essais(ESSAIS)
        if mode is None or chemin_checkpoint(chemin, mode).is_file()
    ]


def profil_sft(nom):
    return "sft" in (nom or "").lower().split()


def choix_reprise(dossier_defaut):
    return [("Nouveau modèle (à partir de zéro)", "")] + lister_essais(dossier_defaut, MODE_GUI)


def verifier_chemin_essai(selection, dossier_defaut):
    autorises = {valeur for _, valeur in lister_essais(dossier_defaut)}
    if selection not in autorises:
        raise ValueError("Sélectionne un modèle sauvegardé.")
    return Path(selection)

def calculer_taille(vocab_defaut, vocab_choisi, largeur, contexte, couches, etages, experts, top_k, source, reprise_val="", partage=True):
    couches, etages, experts, top_k = map(int, (couches, etages, experts, top_k))
    if layers_invalides := (couches < etages or etages < 1):
        return f"**Il faut au moins {etages} couches pour {etages} étages.**"
    if experts and top_k > experts:
        return f"**Top-k doit rester inférieur ou égal à {experts}.**"
    v = int(vocab_choisi) if source != WIKIPEDIA else vocab_defaut
    if reprise_val:
        try:
            ckpt = metadata(reprise_val, MODE_GUI)
            v = ckpt.get("vocab", v)
            partage = ckpt.get("partage", False)
        except Exception:
            pass
    with torch.device("meta"):
        modele = Modele(v, int(contexte), width=int(largeur), contexte_direct=True,
                        layers=couches, etages=etages, experts=experts, top_k=top_k, partage=partage)
    poids = sum(p.numel() for p in modele.parameters())
    indicatif = "environ " if (source != WIKIPEDIA and not reprise_val) else ""
    moe = f" · {experts} experts · top-{top_k}" if experts else " · dense"
    if experts and partage:
        moe += " · expert partagé"
    prefixe = "Reprise · " if reprise_val else ""
    return (f"**{prefixe}{indicatif}{poids:,} paramètres** · vocab {v:,} · {couches} couches en {etages} étages{moe}").replace(",", " ")

def detecter_hf(dataset, configuration):
    import gradio as gr
    from datasets import get_dataset_config_names, load_dataset_builder
    from huggingface_hub.utils import validate_repo_id

    dataset, configuration = (dataset or "").strip(), (configuration or "").strip()
    if "=" in dataset or "," in dataset:
        from donnees import sources_huggingface
        try:
            sources_huggingface(dataset, configuration)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        return gr.skip(), gr.skip(), gr.skip()
    if not dataset:
        raise gr.Error("Indique l’identifiant du dataset, par exemple wikimedia/wikipedia.")
    try:
        validate_repo_id(dataset)
        configs = get_dataset_config_names(dataset)
        choisie = configuration if configuration in configs else (
            "20231101.fr" if dataset == "wikimedia/wikipedia" and "20231101.fr" in configs else
            configs[0] if configs else None
        )
        fiche = load_dataset_builder(dataset, name=choisie).info
    except Exception as exc:
        raise gr.Error(f"Impossible de détecter le dataset : {exc}") from exc
    colonnes = [nom for nom, type_ in (fiche.features or {}).items()
                if getattr(type_, "dtype", None) in ("string", "large_string") or nom == "conversations"]
    noms_probables = ("text", "texte", "conversations", "chosen", "content", "contenu", "review")
    colonne = next((nom for nom in noms_probables if nom in colonnes), None)
    if colonne is None:
        colonne = colonnes[0] if len(colonnes) == 1 else "text" if not colonnes else None
    partitions = list(fiche.splits or ["train"])
    split = "train" if "train" in partitions else partitions[0]
    return (gr.update(choices=configs, value=choisie),
            gr.update(choices=colonnes or ["text"], value=colonne),
            gr.update(choices=partitions, value=split))

@torch.inference_mode()
def inspecter_routage(selection, texte, dossier_defaut):
    import gradio as gr
    try:
        rep = verifier_chemin_essai(selection, dossier_defaut)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    mode = mode_modele(rep)
    fichier = chemin_checkpoint(rep, mode)
    model, tokenizer, _ = charger.__wrapped__(str(rep), mode, fichier.stat().st_mtime_ns)
    if not model.routeurs():
        return [[0, "Ce checkpoint est dense", "Sélectionne un modèle MoE"]]
    ids = [BOS, *tokenizer.encode(texte[:4096]).ids][:model.contexte]
    dernier = model.routeurs()[-1]
    dernier.observe = True
    model(torch.tensor([ids]))
    return [[i, tokenizer.id_to_token(token), ", ".join(f"E{x}" for x in choix)]
            for i, (token, choix) in enumerate(zip(ids, dernier.routes[0].tolist(), strict=True))]
