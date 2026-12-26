"""API locale de Syncro Studio."""
import base64
import binascii
from io import BytesIO
from typing import Literal
from publication_modele import PublicationModele, publier_modele
from publication_space import OptionsSpace, preparer_space, publier_space
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
import hashlib
import json
import math
import os
import platform
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import sqlite3
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
from tempfile import TemporaryFile
from uuid import uuid4
from urllib.parse import urlencode

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from efficacite import Options as OptionsEfficacite
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles
import torch

from api_inference import MoteurInference, ajouter_api_inference, identifiant_modele, route_inference
from audit_qualite import DOMAINES, GRAINES, POIDS, VERSION
from config import champs_largeurs, CHAMPS_LARGEURS, dimensions_experts
from config import ESSAIS, HERE, MODE_GUI, MODES, CHAMPS_REPARTITION, champs_repartition, repartition_etages
import controleur_sortie as sortie
from controleur_run import ControleurRun, chemin_token_hf, enregistrer_token_hf, environnement_run
from evaluation import charger, charger_inference, continuer, mode_modele, repondre_conversation, runs_essais
from export_hf import exporter_hf, previsualiser_hf, titre_public, verifier_export_public
from flux_donnees import RejeuLots, cache_validation
from gui_actions import etats_workers, urls_workers
from optimiseurs import checkpoint_sft, recommander_lr, lr_couture
from profils import PROFILS
from sauvegarde import chemin_checkpoint, lire_manifest, metadata, metadata_finetune, profil_extension_etages

ARCHITECTURE_420M = dict(layers=12, etages=4, width=768, experts=8, top_k=2,
                         partage=True, vocab=32768, contexte=1024)
CORPUS_420M = (
    "HuggingFaceFW/fineweb-2:fra_Latn:text=0.40, "
    "HuggingFaceFW/fineweb-edu:sample-10BT:text=0.25, "
    "codeparrot/github-code-clean:all-all:code=0.20, "
    "wikimedia/wikipedia:20231101.fr:text=0.15"
)

CORPUS_160M = (
    "HuggingFaceFW/fineweb-2:fra_Latn:text=0.55, "
    "codeparrot/github-code-clean:Python-all:code=0.30, "
    "wikimedia/wikipedia:20231101.fr:text=0.15"
)


def presets_socles():
    """Budgets Chinchilla à lots pleins pour les petits socles, budgets pilotes au-delà."""
    configurations = (
        ("35", "35M", 6, 3, 256, 10, 512, 32, 42997, "Repère dense", "Itération rapide sur le français et Python."),
        ("62", "62M", 6, 3, 384, 8, 512, 48, 50658, "Repère dense", "Socle compact pour des continuations et du code court."),
        ("135", "135M", 12, 4, 448, 7, 1024, 32, 82614, "Repère dense", "Compromis compact pour du texte et du Python sur une fenêtre de 1 024 tokens."),
        ("420_repere", "420M", 12, 4, 768, 8, 1024, 48, 171714, "Repère dense", "Budget étendu à environ 8,44 milliards de tokens à lots pleins."),
        ("1370", "1,37B", 16, 4, 896, 16, 1024, 16, 100000, "Pilote", "Commence avec 1,64 milliard de tokens prévus. Contrôle le débit, la VRAM et la validation avant de prolonger."),
        ("2650", "2,65B", 24, 4, 1024, 16, 1024, 8, 100000, "Pilote", "Commence avec 819 millions de tokens prévus. Le gradient checkpointing réduit le pic d’activations."),
        ("4460", "4,46B", 32, 8, 1152, 16, 1024, 8, 50000, "Séquentiel", "Entraîne l’étage 0. Reprends le même dossier pour chaque étage suivant après validation. Le budget affiché couvre un seul étage."),
        ("11500", "11,53B", 32, 8, 1536, 24, 1024, 8, 50000, "Distribué", "Renseigne sept URLs de workers distincts. Vérifie la VRAM de chaque GPU, la bande passante et le coût avant lancement."),
    )
    presets = {}
    for cle, taille, couches, etages, largeur, experts, contexte, batch, pas, usage, objectif in configurations:
        categorie = "Pré-entraînement · compact" if usage == "Repère dense" else "Pré-entraînement · grande échelle"
        presets[f"syncro{cle}_pre"] = dict(
            ARCHITECTURE_420M, layers=couches, etages=etages, width=largeur, experts=experts,
            contexte=contexte, batch=batch, pas=pas, report=2000, refresh=10,
            mode="nouveau", base="", streaming=True, hf_dataset=CORPUS_160M if cle in ("35", "62", "135") else CORPUS_420M,
            hf_config="", hf_rows=0, hf_split="train", text_field="text",
            adam8bit=True, checkpointing=True, offload=False, extension=False, vision=False, geler_llm=False,
            etage_actif=0 if usage == "Séquentiel" else -1, lr_auto=True, remplissage=100,
            workers_requis=etages-1 if usage == "Distribué" else 0,
            fiche=[categorie, f"Syncro-{taille} · {usage}", objectif],
        )
    return presets


def presets_comparaison_etages():
    commun = dict(
        layers=6, etages=3, width=128, experts=4, top_k=1, partage=True,
        vocab=4096, contexte=256, batch=8, pas=1000, report=100, refresh=10,
        mode="nouveau", base="", workers="", etage_actif=-1, seed=19,
        hf_dataset="HuggingFaceFW/fineweb-2", hf_config="fra_Latn", hf_rows=0,
        hf_split="train", text_field="text", streaming=True, remplissage=100,
        lr=0.0003, lr_auto=False, adam8bit=False, checkpointing=False,
        offload=False, compile=False, prefetch=True, extension=False,
        vision=False, geler_llm=False,
    )
    return {
        f"mini_comparaison_{profil}": dict(
            commun, couches_etages=couches,
            fiche=["Comparaison · mini", f"Mini · {titre}",
                   f"{repartition} couches. Même corpus français, même graine et même budget de "
                   "2 048 000 tokens à lots pleins. Compare le BPB de l’étage final au même pas."],
        )
        for profil, titre, couches, repartition in (
            ("uniforme", "Uniforme 2–2–2", None, "2–2–2"),
            ("pyramidal", "Pyramidal 1–2–3", [1, 2, 3], "1–2–3"),
        )
    }


def presets_pyramidaux():
    configurations = (
        ("decouverte", "Découverte locale", (1, 2, 3), (4, 6, 8), 256, 512, 16, 2000, 250, -1,
         "Teste rapidement le débit et la validation d’une petite pyramide sur le corpus FR + Python."),
        ("fr_python", "Socle FR + Python", (2, 4, 8, 8), (8, 16, 16, 16), 256, 512, 48, 65000, 1000, -1,
         "Reprend la pyramide 2 → 4 → 8 → 8 avec un budget de pré-entraînement plus long."),
        ("sequentiel", "Grand modèle · première phase", (2, 4, 6, 8), (4, 8, 16, 16), 896, 1024, 8, 20000, 500, 0,
         "Démarre par l’étage 0 sur une seule carte. Reprends le même dossier avec l’étage 1, puis 2 et 3."),
    )
    catalogue = {}
    for cle, titre, couches, experts, width, contexte, batch, pas, report, actif, objectif in configurations:
        repartition = " → ".join(f"E{i} {c}L/{e}E" for i, (c, e) in enumerate(zip(couches, experts)))
        execution = (
            "Chaque lot traverse les étages dans l’ordre et chacun apprend avec sa perte locale."
            if actif < 0 else
            "Seul E0 apprend pendant cette phase. Le budget affiché couvre cette phase."
        )
        tokens = f"{batch * contexte * pas:,}".replace(",", " ")
        catalogue[f"pyramide_{cle}"] = dict(
            ARCHITECTURE_420M, layers=sum(couches), etages=len(couches), width=width,
            experts=max(experts), couches_etages=list(couches), experts_etages=list(experts),
            vocab=8192, contexte=contexte, batch=batch, pas=pas, report=report, refresh=10,
            mode="nouveau", base="", workers="", etage_actif=actif,
            hf_dataset=CORPUS_160M, hf_config="", hf_rows=0, hf_split="train", text_field="text",
            streaming=True, remplissage=100, lr_auto=True, adam8bit=True,
            checkpointing=actif >= 0, offload=False, compile=False, prefetch=False,
            extension=False, vision=False, geler_llm=False,
            fiche=["Pré-entraînement · pyramidal", titre, objectif,
                   f"{repartition}. {execution} Budget à lots pleins de {tokens} tokens."],
        )
    return catalogue


def dernier_corpus_sft(racine):
    if not racine.is_dir():
        return ""
    corpus = (p for p in racine.iterdir() if p.is_dir()
              and (p / "train.txt").is_file() and (p / "validation.txt").is_file())
    dernier = max(corpus, key=lambda p: (p.stat().st_mtime_ns, p.name), default=None)
    return str(dernier.resolve()) if dernier else ""


class EnvoiAnnule(RuntimeError):
    pass


def chemin_eclat(info):
    chemin = PurePosixPath(info["path"])
    if chemin.is_absolute() or ".." in chemin.parts or chemin.suffix != ".pt":
        raise ValueError("Chemin d’éclat invalide.")
    return chemin


class CalibrageLR(BaseModel):
    base: str = ""
    mode: str = "nouveau"
    width: int = Field(256, ge=8, le=4096, multiple_of=8)
    batch: int = Field(4, ge=1, le=1024)


class ParcoursInt4(BaseModel):
    bits_kv: Literal[0,4,8] = 4
    cible: int = Field(ge=8, le=1048576)
    segment: int = Field(ge=64, le=4096)
    tours: int = Field(ge=1, le=10000)
    exposant: float = Field(ge=0, le=1)
    lots: list[int] = Field(min_length=1, max_length=20)
    fenetres: list[int] = Field(min_length=1, max_length=32)
    distantes: list[int] = Field(min_length=1, max_length=32)
    page: int = Field(ge=1, le=8192)
    auto: bool
    deport: bool
    sonde: bool
    seuil: bool


class AjoutInt4(BaseModel):
    couches: int = Field(ge=1,le=128)
    experts: int = Field(ge=1,le=128)
    top_k: int = Field(ge=1,le=128)
    specialiste: int = Field(ge=0,le=65536)
    partage: int = Field(ge=0,le=65536)


class ConstructionInt4(BaseModel):
    ajout: AjoutInt4 | None = None
    actif: int = Field(ge=0,le=31)
    joint: int = Field(0,ge=-1)


class OptionsCollectif(BaseModel):
    continu: bool = False
    positions: Literal[32,64,128,256,512] = 128
    contextuel: bool = False
    dimension: Literal[16,32,64] = 32
    k: int = Field(32,ge=8,le=64)
    memoire: bool = False


class CalibrationCollectif(OptionsCollectif):
    gpu_aux: str = Field("auto",pattern=r"^(auto|cpu|cuda:[0-9]{1,2})$")
    appareil_calibration: str = Field("auto",pattern=r"^(auto|cpu|cuda:[0-9]{1,2})$")
    modele: str
    texte: str = Field(min_length=1,max_length=100000)


class SortieCollective(OptionsCollectif):
    mode: str = Field(pattern="^(vote|appris|adaptatif|contextuel)$")
    poids: list[float] | None = Field(None,max_length=32)
    seuil: float = Field(0,ge=-.2,le=.2,allow_inf_nan=False)


class AtelierCorpus(BaseModel):
    pedagogie: Literal["non","recit","explication","domaine"] = "non"
    seuil: int = Field(45,ge=0,le=100)
    proches: bool = False
    recycler: bool = True
    packing: bool = True
    unite: str = Field("tokens",pattern="^(tokens|documents)$")
    langue: str = Field("toutes",pattern="^(toutes|fr|en|es|code)$")
    qualite: bool = False
    dedup: bool = True
    etages: dict[str,str] = Field(default_factory=dict)


class ModeKernels(BaseModel):
    run_id: str
    mode: Literal["standard","adaptatif","optimise","experimental"]


class RepriseDirecte(BaseModel):
    experts_adaptatifs: bool = False
    mode_kernels: Literal["standard","adaptatif","optimise","experimental"] | None = None
    modele: str
    pas: int = Field(ge=0)
    objectif: int = Field(gt=0)


class Entrainement(CalibrageLR):
    couture: bool = False
    efficacite: OptionsEfficacite | None = None
    placement_global: Literal["auto","resident","pagine"] = "auto"
    profondeur: int = Field(1,ge=0,le=32)
    auxiliaire: float = Field(0,ge=0,le=1)
    rotation: bool = False
    recits: Literal[0,2,5] | None = None
    experience: Literal["A","B","C"] | None = None
    collectif: OptionsCollectif | None = None
    atelier_corpus: AtelierCorpus | None = None
    tirage: bool = False
    construction_int4: ConstructionInt4 | None = None
    parcours_int4: ParcoursInt4 | None = None
    data: str = ""
    train_file: str = ""
    val_file: str = ""
    hf_dataset: str = ""
    hf_config: str = ""
    text_field: str = "text"
    hf_split: str = "train"
    hf_rows: int = Field(0, ge=0)
    streaming: bool = False
    workers: str = ""
    device: str = "cuda"
    gpu_aux: str = Field("auto",pattern=r"^(auto|cpu|cuda:[0-9]{1,2})$")
    layers: int = Field(8, ge=1, le=128)
    etages: int = Field(2, ge=1, le=32)
    etage_actif: int = Field(-1, ge=-1, le=31)
    cycle_etages: bool = False
    cycle_memes_lots: bool = False
    porte_contexte: bool = False
    consolidation: int | None = Field(None, ge=0)
    contexte_direct: bool = True
    controleur_auto: bool = False
    cycle_sft_passages: float | None = Field(None, gt=0, le=10)
    experts: int = Field(8, ge=0, le=128)
    couches_etages: list[int] | None = Field(None, min_length=1, max_length=32)
    experts_etages: list[int] | None = Field(None, min_length=1, max_length=32)
    largeurs_experts: list[int] | None = Field(None, min_length=1, max_length=32)
    largeurs_partages: list[int] | None = Field(None, min_length=1, max_length=32)
    top_k_etages: list[int] | None = Field(None, min_length=1, max_length=32)
    top_k: int = Field(2, ge=1)
    contexte: int = Field(512, ge=8, le=1048576)
    vocab: int = Field(8192, ge=128, le=262144)
    pas: int = Field(2000, ge=1)
    report: int = Field(50, ge=1)
    refresh: int = Field(10, ge=1)
    seed: int = Field(19, ge=0, le=2**32-1)
    lr: float = Field(0, ge=0, le=1)
    lr_auto: bool = False
    lr_plan: Literal["auto","fixe","cosinus","plateau"] = "auto"
    lr_chauffe: int = Field(-1,ge=-1)
    lr_fin: float = Field(.25,gt=0,le=1)
    lr_patience: int = Field(4,ge=2)
    lr_reduction: float = Field(.5,gt=0,lt=1)
    lr_lion: float = Field(1.,gt=0,le=4)
    lr_routeur: float = Field(.5,gt=0,le=4)
    cout_h: float = Field(0, ge=0)
    partage: bool = True
    stockage: str = Field("standard",pattern="^(standard|ram|disque)$")
    volume_pages: str = Field("studio",pattern="^(studio|maison)$")
    reprise_pages: str = ""
    tranche: int = Field(4,ge=1,le=32)
    sauvegarde_minutes: int = Field(5,ge=1,le=1440)
    cache_mio: int = Field(256,ge=0,le=8192)
    precision_experts: Literal["bf16","int4"] | None = None
    cache_adaptatif: bool = False
    mode_experts: Literal["standard","cache","auto","groupe"] = "standard"
    retour_direct: bool = False
    cache_predictif: bool = False
    ouverture_fusionnee: bool = False
    anticiper: bool = True
    kernels: dict | None = None
    attention_config: dict | None = None
    moteur: str = Field("adamw",pattern="^(adamw|lion[48]|hybride[48]|hybride-adafactor)$")
    prefixe_bits: int = Field(0,ge=0,le=8)
    liberer: bool = False
    adam8bit: bool = False
    checkpointing: bool = True
    compile: bool = False
    prefetch: bool = False
    offload: bool = False
    vision: bool = False
    geler_llm: bool = False
    extension: bool = False


def recette_int4(manifeste, dossier):
    if "recette_run" in manifeste:
        return {"lr_plan":"fixe","lr_routeur":1.,**manifeste["recette_run"]}
    # Migration facultative d’un run antérieur, sans réécrire son manifeste.
    fichier=dossier/".reprise-studio.json"
    if fichier.is_file() and not fichier.is_symlink():
        try:
            ancien=json.loads(fichier.read_text(encoding="utf-8"))
            if isinstance(ancien,dict) and ancien.get("architecture")==manifeste["architecture"]:
                return ancien.get("recette")
        except (ValueError,OSError):
            pass
    return None


def plan_continuation(m, demande):
    r=m.get("recette") or {}
    if m["pas"]!=demande.pas or r.get("objectif")!=demande.objectif:
        raise ValueError("La sauvegarde a changé. Actualise le catalogue.")
    reste=demande.objectif-demande.pas
    if reste<=0:
        raise ValueError("Objectif atteint. Choisis un nouveau budget.")
    if (m.get("recette_partielle") or m.get("cycle_rejeu") or m.get("progression")
        or m.get("branche") or m.get("fusion") or r.get("cycle_etages")
        or r.get("cycle_sft_passages") is not None or r.get("workers") or r.get("experience")
        or (r.get("efficacite") or {}).get("machines",1)>1):
        raise ValueError("Ce parcours nécessite une reprise avec modifications.")
    options={**m["config"],**r,"pas":reste,"workers":"","extension":False}
    # Le BPE sauvegardé peut être plus petit que le minimum demandé à la création.
    options["vocab"]=max(128,options["vocab"])
    if demande.experts_adaptatifs:
        if not m.get("int4") or r.get("device") not in {f"cuda:{i}" for i in cartes_triton()}:
            raise HTTPException(409,"GPU ou modèle incompatible avec les experts adaptatifs.")
        options.update(mode_experts="auto",cache_predictif=True,retour_direct=True,
                       kernels={**(r.get("kernels") or {}),"mode":"adaptatif"})
    if demande.mode_kernels:
        options["kernels"] = {**(r.get("kernels") or {}),"mode":demande.mode_kernels}
    if m.get("int4"):
        options.update(mode="nouveau",base="",reprise_pages=m["nom"],volume_pages=m["volume"],
                       stockage=m["stockage"],etage_actif=-1)
        if r.get("construction_int4"):
            plan=r["construction_int4"]
            options["construction_int4"]=dict(actif=plan["actif"],joint=min(reste,plan["joint"]))
    else:
        options.update(mode="resume",base=m["id"],stockage="standard",reprise_pages="",
                       etage_actif=m.get("etage_actif",-1))
    return Entrainement.model_validate(options)


@lru_cache(maxsize=32)
def controleur_integre(ckpt, revision):
    return metadata(ckpt, MODE_GUI).get("controleur_sortie")


def controleur_checkpoint(ckpt, revision):
    # La calibration manuelle ne prime que pour la révision exacte concernée.
    return sortie.lire(ckpt, revision) or controleur_integre(ckpt, revision)


class Calibration(BaseModel):
    modele: str
    texte: str = Field(min_length=1, max_length=100000)


class Generation(BaseModel):
    graine_generation: int | None = Field(None, ge=0, le=2147483647)
    collectif: SortieCollective | None = None
    appareil: str | None = Field(None, pattern=r"^(cpu|cuda:[0-9]{1,2})$")
    repli_cpu: bool = False
    appareil_int4: str = Field("cpu", pattern=r"^(cpu|cuda:[0-9]{1,2})$")
    cache_int4: int = Field(256, ge=0, le=8192)
    groupe_int4: int = Field(4, ge=1, le=32)
    anticiper_int4: bool = True
    etages_dynamiques: bool = False
    placement_auto: bool = False
    favoris: bool = False
    prediction: bool = False
    projection: Literal["non","auto","oui"] = "non"
    kv_dynamique: bool = False
    speculation: int = Field(0,ge=0,le=4)
    controleur_appris: bool = False
    sortie_auto: bool = False
    modele: str
    prompt: str = Field(min_length=1, max_length=8388608)
    historique: list[dict[str, str]] = Field(default_factory=list, max_length=100)
    temperature: float = Field(.65, ge=0, le=3)
    top_p: float = Field(.9, gt=0, le=1)
    seuil_sortie: float = Field(0., ge=0, le=1)
    stabilite: bool = False
    entropie_max: float | None = Field(None, ge=0, allow_inf_nan=False)
    repetition_penalty: float = Field(1.05, ge=1, le=3)
    maximum: int = Field(128, ge=1, le=1024)
    brut: bool = False
    image: str | None = Field(None, max_length=12_000_000)


class AuditQualite(BaseModel):
    modele: str
    profil: str = "express"
    tarif_horaire: float | None = Field(None, ge=0, allow_inf_nan=False)


class MesureCorpusSFT(BaseModel):
    base: str
    mode: str = "finetune"
    data: str = ""
    train_file: str = ""
    val_file: str = ""
    text_field: str = "text"
    contexte: int = Field(512, ge=8, le=1048576)
    extension: bool = False



def chemin_audit(chemin):
    return chemin / "audit_qualite.json" if chemin.is_dir() else chemin.with_suffix(".audit_qualite.json")


def lire_audit(chemin, mode):
    try:
        donnees = json.loads(chemin_audit(chemin).read_text(encoding="utf-8"))
        if donnees.get("version") == VERSION and donnees.get("mode") == mode and donnees.get("modele") == chemin.name:
            return donnees.get("profils", {})
    except (OSError, ValueError, AttributeError):
        pass
    return {}


def vram_audit(fiche):
    """Ordre de grandeur pour une inférence FP32, une séquence et son KV-cache."""
    config = fiche["config"]
    if fiche["params"] is None or config["vision"]:
        return None
    return 4 * fiche["params"] + 8 * config["layers"] * config["width"] * config["contexte"] + 2**30


def cible_auxiliaire(cartes, principal, choix="auto"):
    # Les budgets sont indépendants. Une cible absente ou presque pleine reste au repos.
    reserve = "cuda:0" if principal == "cuda" else principal
    eligibles = [g for g in cartes if f"cuda:{g['index']}" != reserve
                 and (choix!="auto" or (g.get("utilisation") or 0)<90)
                 and choix in ("auto", f"cuda:{g['index']}") and g["libre"] >= 1024**3]
    if not eligibles:
        return "cpu"
    return "cuda:" + str(max(eligibles, key=lambda g:g["libre"])["index"])


@lru_cache(maxsize=1)
def cartes_triton():
    import importlib.util
    if importlib.util.find_spec("triton") is None:
        return set()
    try:
        lignes = subprocess.check_output(["nvidia-smi","--query-gpu=index,compute_cap","--format=csv,noheader,nounits"],
                                         timeout=2,text=True,stderr=subprocess.DEVNULL)
        return {int(i) for i,cap in (l.split(",") for l in lignes.splitlines()) if float(cap)>=8}
    except (OSError,ValueError,subprocess.SubprocessError):
        return set()


def ressources(racine):
    try:
        cols = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=1.5, stderr=subprocess.DEVNULL,
        ).splitlines()
        gpu = [dict(index=int(i), nom=n, triton=int(i) in cartes_triton(), total=int(t)*1048576, libre=int(f)*1048576, utilisation=int(u) if u.isdigit() else None)
               for i, n, t, f, u in (ligne.split(", ") for ligne in cols)]
    except (OSError, ValueError, subprocess.SubprocessError):
        gpu = []
    from config import memoire_disponible
    ram = memoire_disponible()
    disque = shutil.disk_usage(racine)
    return dict(gpu=gpu, ram=ram, disque=dict(total=disque.total, libre=disque.free))


class IdentiteModele(BaseModel):
    modele: str
    alias: str = Field(max_length=32)
    note: str = Field(max_length=500)


def chemin_identite(chemin):
    return chemin / "identite_studio.json" if chemin.is_dir() else chemin.with_suffix(".studio.json")


def identite_modele(chemin):
    fichier = chemin_identite(chemin)
    try:
        fiche = json.loads(fichier.read_text(encoding="utf-8"))
    except FileNotFoundError:
        fiche = {}
    code = hashlib.sha256(chemin.name.encode()).hexdigest()[:6].upper()
    return dict(alias=fiche.get("alias", ""), note=fiche.get("note", ""), code=code)


@lru_cache(maxsize=32)
def historique_chinchilla(chemin, mode, revision):
    ckpt = metadata(chemin, mode)
    if checkpoint_sft(ckpt):
        return None
    nombre = decrire(chemin, mode, revision)["params"]
    if not nombre:
        return None
    etages = [0] * ckpt.get("etages", 2)
    historique = []
    precedent = 0
    for row in ckpt.get("history", []):
        tokens = row.get("tokens")
        if not isinstance(tokens, int) or tokens < precedent:
            continue
        delta, precedent = tokens - precedent, tokens
        actif = row.get("etage_actif", -1)
        if isinstance(actif, int) and 0 <= actif < len(etages):
            etages[actif] += delta
        elif actif == -1:
            etages = [n + delta for n in etages]
        historique.append(dict(pas=row.get("step", 0), tokens=list(etages), tokens_lus=row.get("tokens_lus", tokens)))
    return dict(cible=20 * nombre, historique=historique)


def recette_checkpoint(checkpoint, ckpt):
    if "recette_run" in ckpt:
        recette = dict(ckpt["recette_run"])
        if recette.get("batch") is None and ckpt.get("batch_size") is not None:
            recette["batch"] = ckpt["batch_size"]
        return recette, False
    try:
        m = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8")) if checkpoint.suffix == ".pt" else ckpt
    except (OSError, ValueError):
        m = {}
    if m.get("step") != ckpt.get("step"):
        m = {}
    champs = {"batch_size": "batch", "lr": "lr", "refresh": "refresh", "gradient_checkpointing": "checkpointing", "seed": "seed"}
    recette = {cible: m[cle] for cle, cible in champs.items() if cle in m}
    if "batch" not in recette and ckpt.get("batch_size") is not None:
        recette["batch"] = ckpt["batch_size"]
    if "lr" in recette:
        recette["lr_auto"] = False
    if "etage_actif" in ckpt:
        recette["etage_actif"] = ckpt["etage_actif"]
    if ckpt.get("optim_type") in ("AdamW8bit", "AdamW"):
        recette["adam8bit"] = ckpt["optim_type"] == "AdamW8bit"
    if ckpt.get("vision"):
        recette["vision"] = True
    historique = m.get("history") or ckpt.get("history") or []
    dernier = historique[-1] if historique else {}
    if isinstance(dernier.get("objectif"), int):
        recette["objectif"] = dernier["objectif"]
    progression = (ckpt.get("progression_flux") or m.get("progression_flux") or {}).get("corpus") or {}
    sources = progression.get("sources") or []
    if sources:
        spec = ", ".join(f"{nom}:{config or ''}:{champ}={poids}" for nom, config, champ, poids in sources)
        recette.update(hf_dataset=spec, hf_config="", hf_split=progression.get("split", "train"),
                       hf_rows=progression.get("lignes") or 0, text_field="text", streaming=True)
    return recette, True


@lru_cache(maxsize=32)
def decrire(chemin, mode, revision):
    ckpt = metadata(chemin, mode)
    from export_hf import configuration, compter_parametres
    config = configuration(ckpt)
    mesure = next((r["validation_bpb"] for r in reversed(ckpt.get("history", [])) if "validation_bpb" in r), None)
    if "state" in ckpt:
        total, _ = compter_parametres(config, ckpt["state"])
    else:
        total = ckpt.get("params_generation")
    checkpoint = chemin_checkpoint(chemin, mode)
    recette, recette_partielle = recette_checkpoint(checkpoint, ckpt)
    groupes = (ckpt.get("opt_state") or {}).get("param_groups") or []
    if groupes and isinstance(groupes[0].get("lr"), (int, float)):
        recette = {**recette, "lr_effectif": groupes[0]["lr"]}
    date = re.match(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", chemin.name)
    origine = ckpt.get("finetune")
    return dict(id=str(chemin), api_id=identifiant_modele(chemin), nom=chemin.name, mode=mode, config=config, params=total,
                date=date[0] if date else None, checkpoint=checkpoint.name, recette=recette,
                gradient=(ckpt.get("history") or [{}])[-1].get("gradient"), recette_partielle=recette_partielle, empreintes=(ckpt.get("history") or [{}])[-1].get("empreintes"),
                origine=str(Path(origine).resolve()) if origine else None,
                pas=ckpt.get("step", 0), greffe_etage0=ckpt.get("greffe_etage0"),
                extension_etages=ckpt.get("extension_etages"), tokens_vus=ckpt.get("train_tokens"), bpb=mesure, etage_actif=ckpt.get("etage_actif", -1),
                type="Fine-tuné" if checkpoint_sft(ckpt) else "Pré-entraîné / phase non renseignée")


def verifier_export(dossier):
    verifier_export_public(dossier)
    fichiers = {}
    for p in sorted(dossier.iterdir()):
        with p.open("rb") as f:
            fichiers[p.name] = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(dossier=str(dossier), fichiers=fichiers, poids="model.safetensors")


def creer_studio(racine=ESSAIS, autre=None, script_app=HERE / "app.py", device_api="cpu", distant=False):
    racine = Path(racine).resolve()
    racine.mkdir(parents=True, exist_ok=True)
    controleur = ControleurRun()
    calcul = threading.Lock()
    verrou_jobs = threading.Lock()
    verrou_modeles = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio")
    jobs = {}
    annulations_envoi = {}
    pilotes_relay = {}
    arret = {"pause": False}

    @asynccontextmanager
    async def duree_de_vie(_):
        try:
            yield
        finally:
            with verrou_jobs:
                for _, stop in pilotes_relay.values():
                    stop.set()
                for identifiant, signal_envoi in annulations_envoi.items():
                    if not jobs[identifiant].get("publication"):
                        signal_envoi.set()

    app = FastAPI(title="Syncro Studio", docs_url=None, redoc_url=None, lifespan=duree_de_vie)
    def _hosts_acceptes():
        hosts = {"127.0.0.1", "localhost", "testserver"}
        try:
            hosts.add(socket.getfqdn())
            for info in socket.getaddrinfo(socket.gethostname(), None):
                hosts.add(info[4][0])
        except OSError:
            pass
        return sorted(hosts)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=_hosts_acceptes())
    app.mount("/assets", StaticFiles(directory=HERE / "studio_web"), name="studio-assets")

    @app.middleware("http")
    async def proteger_commandes(request: Request, call_next):
        origin = request.headers.get("origin")
        externe = origin and origin != f"{request.url.scheme}://{request.headers['host']}"
        # Les invitations entre Studios donnent accès aux seules routes à jeton.
        partage = externe and re.fullmatch(r"https?://(?:127[.]0[.]0[.]1|localhost)(?::[0-9]+)?", origin) and (
            request.url.path == "/api/collab/projets" and request.method in ("GET", "OPTIONS")
            or re.fullmatch(r"/api/collab/(projets/[^/]+/reserver|taches/[^/]+/(kit|battement|liberer|soumettre))",
                            request.url.path))
        from fastapi.responses import JSONResponse, Response
        if partage and request.method == "OPTIONS":
            response = Response(status_code=204)
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type, X-Reservation"
        else:
            if externe and not route_inference(request.url.path) and (
                    request.method == "POST" or request.url.path.startswith("/api/collab/")):
                if not partage or not request.headers.get("authorization", "").startswith("Bearer "):
                    return JSONResponse({"detail": "Origine refusée."}, status_code=403)
            response = await call_next(request)
        if partage:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers.append("Vary", "Origin")
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    async def erreur(_, exc):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": str(exc)}, status_code=400)

    for exception in (ValueError, OSError, RuntimeError):
        app.add_exception_handler(exception, erreur)

    @app.get("/")
    def index():
        return FileResponse(HERE / "studio_web" / "index.html")

    @app.post("/api/hf/fiches")
    def fiches(c: Entrainement):
        from donnees import sources_huggingface
        from huggingface_hub import HfApi
        ids=list(dict.fromkeys(s[0] for s in sources_huggingface(c.hf_dataset,c.hf_config,c.text_field)))
        if len(ids)>32:
            raise ValueError("Vérifie au plus 32 dépôts à la fois.")
        def fiche(repo):
            try:
                info=HfApi(token=environnement_run().get("HF_TOKEN")).dataset_info(repo,timeout=8)
                carte=info.card_data or {}
                return dict(repo=repo,licence=carte.get("license"),langues=carte.get("language"),
                            revision=info.sha,acces=info.gated)
            except Exception:
                return dict(repo=repo,erreur="Fiche inaccessible")
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(fiche,ids))

    @app.post("/api/hf/apercu")
    def apercu_huggingface(c: Entrainement):
        from donnees import sources_huggingface
        sources_huggingface(c.hf_dataset, c.hf_config, c.text_field)
        options = c.model_dump(include={"hf_dataset", "hf_config", "hf_split", "text_field",
                                        "hf_rows", "streaming", "seed", "tirage", "atelier_corpus"})
        env = environnement_run()
        try:
            r = subprocess.run([sys.executable, "-m", "flux_donnees"], cwd=HERE, env=env,
                               input=json.dumps(options), text=True, capture_output=True, timeout=150)
        except subprocess.TimeoutExpired:
            raise ValueError("Hugging Face ne répond pas après 150 secondes. Réessaie.") from None
        if r.returncode:
            raise ValueError("Lecture Hugging Face impossible. Vérifie la source, la colonne, le réseau et les droits du token.")
        return json.loads(r.stdout)

    @app.get("/api/hf/token")
    def statut_token_hf():
        return dict(enregistre=chemin_token_hf().is_file(), distant=distant,
                    environnement=bool(os.getenv("HF_TOKEN")))

    @app.post("/api/hf/token")
    async def modifier_token_hf(request: Request):
        if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
            raise HTTPException(415, "JSON requis.")
        try:
            data = await request.json()
        except ValueError:
            raise HTTPException(400, "Requête invalide.") from None
        if data == {"supprimer": True}:
            enregistrer_token_hf(None)
        else:
            token = data.get("token") if isinstance(data, dict) else None
            if not isinstance(token, str) or not re.fullmatch(r"hf_[a-zA-Z0-9]{10,256}", token.strip()):
                raise HTTPException(400, "Format invalide. Colle un token Hugging Face commençant par hf_.")
            enregistrer_token_hf(token.strip())
        return statut_token_hf()

    def catalogue():
        runs = runs_essais(racine)
        if autre and autre != racine and (mode := mode_modele(autre)):
            if autre not in {p for p, _ in runs}:
                runs.append((autre, mode))
        return runs

    def modele_perm(id_modele):
        for chemin, mode in catalogue():
            if str(chemin) == id_modele:
                return chemin, mode
        raise HTTPException(404, "Checkpoint introuvable dans le catalogue.")

    def modele_supprimable(chemin):
        return chemin.parent == racine and not chemin.is_symlink()

    @app.get("/api/modeles")
    def modeles():
        liste = []
        for chemin, mode in catalogue():
            try:
                fiche = decrire(chemin, mode, chemin_checkpoint(chemin, mode).stat().st_mtime_ns)
                rejeu = RejeuLots.lire(chemin / f".cycle-rejeu-{mode}") if chemin.is_dir() else None
                plan = rejeu.plan if rejeu else None
                cycle = ({"pas": plan["pas"], "reglages": plan.get("reglages", {}), "sft": bool(plan.get("sft"))} if plan and
                         fiche["pas"] < plan["debut_pas"] + plan["pas"] * plan["etages"] else None)
                liste.append({**fiche, "modifie":chemin_checkpoint(chemin,mode).stat().st_mtime, **identite_modele(chemin), "supprimable": modele_supprimable(chemin),
                              "cycle_rejeu": cycle})
            except (OSError, RuntimeError, ValueError, KeyError):
                continue
        return liste

    @app.get("/api/chinchilla")
    def chinchilla(modele: str):
        chemin, mode = modele_perm(modele)
        revision = chemin_checkpoint(chemin, mode).stat().st_mtime_ns
        return historique_chinchilla(chemin, mode, revision)

    @app.get("/api/modeles/validation-hf")
    def exemples_validation(modele: str):
        from tokenizers import Tokenizer
        from donnees import indices_validation
        chemin, mode = modele_perm(modele)
        checkpoint = chemin_checkpoint(chemin, mode)
        ckpt = metadata(checkpoint, mode)
        r = ckpt.get("recette_run", {})
        if not r.get("hf_dataset") or not r.get("batch"):
            raise ValueError("Aucune validation Hugging Face enregistrée pour ce modèle.")
        bpe = Tokenizer.from_str(ckpt["tokenizer"]["json"])
        for config in dict.fromkeys((r.get("hf_config") or None, r.get("hf_config"))):
            _, nom = cache_validation(r["hf_dataset"], config, r["hf_split"], r["text_field"],
                                       r["hf_rows"], r["seed"], ckpt["contexte"], r["batch"],
                                       bool(ckpt.get("sft_masque")), bpe)
            if r.get("atelier_corpus"):
                from atelier_corpus import cache_atelier
                nom=cache_atelier(r["hf_dataset"],config,r["hf_split"],r["text_field"],r["hf_rows"],
                                   r["seed"],ckpt["contexte"],bpe,r["atelier_corpus"])
            cache = checkpoint.parent / nom
            if cache.is_file() and not cache.is_symlink():
                break
        else:
            raise ValueError("Cache de validation absent pour cette configuration.")
        table, tailles, _ = torch.load(cache, map_location="cpu", weights_only=True)
        if isinstance(table, tuple):
            table = table[0]
        indices = torch.cat(indices_validation(len(tailles), r["batch"]))
        return dict(extraits=[bpe.decode(table[i, 1:1+int(tailles[i])].tolist())[:480]
                              for i in indices[:5].tolist()])

    @app.get("/api/modeles/historique")
    def historique_modele(modele: str):
        champs = ("step","tokens","stockage","taux_pages","lr_effectif","perte_temoin","entrainement_nats","validation_bpb_etages",
                  "validation_tokens","validation_octets","pertinence","suivi_sft","recits","efficacite",
                  "gradient","debut_phase","validation_bpb","pertes_etages","charge_experts_etages",
                  "charge_experts","controleur","consolidation","empreintes","corpus")
        for volume in (["studio"] if distant else ["studio","maison"]):
            root=volume_pages(volume).resolve()
            dossier=Path(modele)
            if dossier.is_symlink() or dossier.resolve().parent!=root:continue
            manifeste=dossier/"hierarchie.json"
            if manifeste.is_symlink() or not manifeste.is_file():continue
            meta=json.loads(manifeste.read_text(encoding="utf-8"))
            journal=dossier/"entrainement.log"
            points={}
            if journal.is_file() and not journal.is_symlink():
                with journal.open(encoding="utf-8",errors="replace") as flux:
                    for brut in flux:
                        mode,_,texte=brut.partition(" ")
                        if mode not in MODES or not texte.startswith("{"):continue
                        try:ligne=json.loads(texte)
                        except ValueError:continue
                        pas=ligne.get("step")
                        if isinstance(pas,int) and pas<=meta["step"] and "pertes_etages" in ligne:
                            points[pas]={k:ligne[k] for k in champs if k in ligne}
            return [points[i] for i in sorted(points)] or [{k:meta[k] for k in champs if k in meta}]
        chemin, mode = modele_perm(modele)
        ckpt = metadata(chemin, mode)
        return [{k: ligne[k] for k in champs if k in ligne} for ligne in ckpt.get("history", [])]

    @app.post("/api/modeles/supprimer")
    def supprimer_modele(payload: dict):
        with verrou_modeles, calcul, verrou_jobs:
            chemin, _ = modele_perm(payload.get("modele"))
            if not modele_supprimable(chemin):
                raise HTTPException(403, "La suppression est réservée aux modèles du dossier essais de ce Studio.")
            if payload.get("confirmation") != identite_modele(chemin)["code"]:
                raise ValueError("Le code de confirmation du modèle ne correspond pas.")
            run = controleur.etat()
            if run and run["code"] is None and any(
                p is not None and Path(p).resolve().is_relative_to(chemin)
                for p in (run["dossier"], run.get("base"))
            ):
                raise HTTPException(409, "Ce modèle est utilisé par un entraînement en cours.")
            if any(j.get("modele") == str(chemin) and j["etat"] in ("En attente", "En cours")
                   for j in jobs.values()):
                raise HTTPException(409, "Un audit ou un export utilise encore ce modèle.")
            if chemin.is_dir():
                shutil.rmtree(chemin)
            else:
                chemin.unlink()
                for annexe in (chemin_identite(chemin), chemin_audit(chemin)):
                    annexe.unlink(missing_ok=True)
            charger.cache_clear()
            decrire.cache_clear()
        return {"supprime": str(chemin)}

    @app.post("/api/modeles/identite")
    def enregistrer_identite(fiche: IdentiteModele):
        chemin, _ = modele_perm(fiche.modele)
        alias = " ".join(fiche.alias.split())
        note = fiche.note.strip()
        destination = chemin_identite(chemin)
        temporaire = destination.with_name(f".{destination.name}.{uuid4().hex}")
        try:
            temporaire.write_text(json.dumps(dict(alias=alias, note=note), ensure_ascii=False), encoding="utf-8")
            temporaire.replace(destination)
        finally:
            temporaire.unlink(missing_ok=True)
        return identite_modele(chemin)

    @app.get("/api/presets")
    def presets():
        base = next(v for k,v in PROFILS.items() if k.startswith("Pré-entraînement Bilingue"))
        sft = next(v for k,v in PROFILS.items() if k.startswith("SFT Assistant Dev"))
        catalogue = {**presets_comparaison_etages(), **presets_socles(), **presets_pyramidaux()}
        corpus_local = dernier_corpus_sft(HERE / "donnees_sft_prepares")
        for cle, taille, batch, pas in (("62", "62M", 16, 1500), ("135", "135M", 8, 2000),
                                       ("1370", "1,37B", 4, 2500), ("2650", "2,65B", 2, 2500)):
            base_id = f"syncro{cle}_pre"
            architecture = {k: catalogue[base_id][k] for k in ARCHITECTURE_420M}
            catalogue[f"syncro{cle}_sft"] = dict(
                **architecture, base_preset=base_id, mode="finetune", hf_dataset="", streaming=False,
                data=corpus_local, pas=pas, batch=batch, report=250, refresh=10,
                adam8bit=True, checkpointing=True, offload=False, extension=False, vision=False,
                geler_llm=False, lr_auto=True,
                fiche=["Fine-tuning", f"Syncro-{taille} · SFT FR + Code",
                       "Aligne le modèle sur les conversations et les exercices de code du corpus préparé.",
                       "Sélectionne un checkpoint compatible. Le budget de cette passe est distinct du pré-entraînement."],
            )
        # Les profils privés ne sélectionnent que des dossiers locaux et une base connue.
        for fichier in HERE.glob("sft_*/profil.json"):
            dossier = fichier.parent
            if dossier.is_symlink() or fichier.is_symlink() or not all(
                (dossier / nom).is_file() for nom in ("train.txt", "validation.txt")
            ):
                continue
            try:
                profil = json.loads(fichier.read_text(encoding="utf-8"))
                chemin = next(p for p, mode in runs_essais(racine) if mode == "avec" and p.name == profil["base"])
                meta = json.loads((chemin / "avec.json").read_text(encoding="utf-8"))
                batch, fenetres = int(profil["batch"]), int(profil["fenetres"])
                meilleur = (chemin / "meilleur.pt").is_file()
                if meilleur != bool(profil.get("meilleur", False)):
                    continue
                pas_source = ((meta.get("history") or [{}])[-1].get("suivi_sft", {}).get("pas")
                              if meilleur else meta["step"])
                lr = float(profil.get("lr", 0))
                if (pas_source != profil["pas_base"] or meta.get("experts") != 0
                        or not 1 <= batch <= 1024 or fenetres < 1 or not (lr == 0 or 1e-6 <= lr <= 1e-4)):
                    continue
                pas = (fenetres + batch - 1) // batch
                catalogue[dossier.name] = dict(
                    mode="finetune", base=str(chemin), data=str(dossier), stockage="standard",
                    hf_dataset="", train_file="", val_file="", streaming=False, workers="",
                    layers=meta["layers"], width=meta["width"], etages=meta["etages"], experts=0,
                    vocab=meta["vocab"], contexte=meta["contexte"], extension=False, vision=False,
                    geler_llm=False, etage_actif=-1, profondeur=0, rotation=False, auxiliaire=0,
                    controleur_auto=False, collectif=None, consolidation=0, moteur="adamw",
                    lr_auto=not lr, **({"lr":lr} if lr else {}), batch=batch, pas=pas, report=max(1,min(50,pas//3)), refresh=5,
                    seed=int(profil["seed"]), adam8bit=False, offload=False, checkpointing=False,
                    prefetch=True, compile=False, profil_local=True, pas_source=pas_source, meilleurs_poids=meilleur,
                    fiche=["Fine-tuning", str(profil["titre"]),
                           f"Un passage sur les dialogues locaux · batch {batch} · {pas} pas. Le Studio recompte les fenêtres avant le lancement.",
                           "Poids de la base, optimiseur neuf et gradient global. Compare une relance avec et sans historique."],
                )
            except (OSError, ValueError, KeyError, TypeError, StopIteration):
                continue
        return {
            **catalogue,
            "fil_fr_60m": dict(
                mode="nouveau", base="", stockage="standard", workers="", etage_actif=-1,
                layers=12, width=640, etages=1, experts=0, top_k=1, partage=False,
                vocab=16384, contexte=1024, batch=4, pas=24415, report=2500, refresh=10,
                seed=19, lr_auto=True, prefetch=True, adam8bit=False, checkpointing=False,
                vision=False, geler_llm=False, extension=False, offload=False, compile=False,
                porte_contexte=False, controleur_auto=False, streaming=True, remplissage=100,
                hf_config="", hf_split="train", text_field="text", hf_rows=0,
                hf_dataset=("HuggingFaceFW/fineweb-2:fra_Latn:text=35, "
                            "btecsec/tinystories-fr:default:text=30, "
                            "rayml/french_gutenberg:default:content=25, "
                            "wikimedia/wikipedia:20231101.fr:text=10"),
                atelier_corpus=AtelierCorpus().model_dump(),
                fiche=["Français · complétion", "Fil français · 60 M dense",
                       "Apprendre à poursuivre une phrase et garder le fil du récit sur un seul étage de 12 couches.",
                       "Premier palier de 100 M de tokens. Compare les mêmes amorces en mode Brut et les paires du banc d’essai. Surveille les parts réellement lues, notamment si les récits courts s’épuisent."],
            ),
            "syncro160_pre": dict(
                ARCHITECTURE_420M, width=464, mode="nouveau", base="", hf_dataset=CORPUS_160M,
                hf_config="", hf_rows=0, hf_split="train", text_field="text", streaming=True,
                pas=65105, batch=48, lr_auto=True, report=2000, refresh=50, adam8bit=True,
                checkpointing=False, offload=False, extension=False, vision=False, geler_llm=False,
            ),
            "syncro420_pre": dict(
                **ARCHITECTURE_420M, mode="nouveau", base="", hf_dataset=CORPUS_420M, hf_config="",
                hf_rows=0, hf_split="train", text_field="text", streaming=True, pas=65000, batch=48,
                lr_auto=True, report=2000, refresh=50, adam8bit=True, checkpointing=False,
                offload=False, extension=False, vision=False, geler_llm=False,
            ),
            "syncro420_sft": dict(
                **ARCHITECTURE_420M, mode="finetune", hf_dataset="", streaming=False,
                data=corpus_local, base_preset="syncro420_pre", pas=2500, batch=8,
                lr_auto=True, report=250, refresh=25, adam8bit=True, checkpointing=True,
                offload=False, extension=False, vision=False, geler_llm=False,
            ),
            "fondamental": dict(mode="nouveau", hf_dataset=base["hf_dataset"], streaming=True, hf_rows=0,
                                layers=12, width=384, experts=8, partage=True, vocab=32768, contexte=1024,
                                batch=4, lr_auto=True, adam8bit=True, offload=False, extension=False, vision=False, geler_llm=False),
            "sft": dict(mode="finetune", hf_dataset=sft["hf_dataset"], streaming=True, hf_rows=0, pas=3000,
                        lr_auto=True, batch=2, adam8bit=False, offload=True, extension=False, vision=False, geler_llm=False),
            "contexte": dict(mode="finetune", extension=True, contexte=2048, batch=1, lr_auto=True,
                            adam8bit=False, offload=True, vision=False, geler_llm=False),
            "vision": dict(mode="finetune", vision=True, geler_llm=True, contexte=512, batch=1,
                           lr_auto=True, adam8bit=False, offload=True, extension=False, hf_dataset="", streaming=False),
        }

    @app.post("/api/lr")
    def calibrage_lr(c: CalibrageLR):
        if c.mode not in ("nouveau", "resume", "finetune", "greffe", "ajouter_etage"):
            raise ValueError("Mode d’entraînement inconnu.")
        if c.mode != "nouveau" and c.base:
            chemin, mode = modele_perm(c.base)
            revision = chemin_checkpoint(chemin, mode).stat().st_mtime_ns
            fiche = decrire(chemin, mode, revision)
            return recommander_lr(fiche["config"]["width"], c.batch, "nouveau" if c.mode in ("greffe", "ajouter_etage") else c.mode,
                                  fiche["type"] == "Fine-tuné")
        return recommander_lr(None if c.mode == "finetune" else c.width, c.batch, c.mode)

    def volume_pages(volume):
        if volume == "studio":return racine
        if distant or volume != "maison":raise ValueError("Volume indisponible sur ce Studio.")
        return Path.home() / "Syncro_pages"

    @app.get("/api/stockage")
    def espaces_pages():
        rep={}
        for volume in (["studio"] if distant else ["studio","maison"]):
            root=volume_pages(volume)
            reprises={}
            for f in root.glob("*/hierarchie.json"):
                if f.is_symlink() or f.parent.is_symlink():continue
                try:
                    m=json.loads(f.read_text())
                    arch=m["architecture"]
                    cles=("precision_experts","vocab","width","layers","etages","experts","top_k","partage","porte_contexte","contexte","batch","seed","tranche","attention_config","contexte_direct")
                    controle=sortie.lire(f,f.stat().st_mtime_ns)
                    reprises[f.parent.name]=dict(calendrier_pages=m.get("calendrier_pages"),recette=recette_int4(m,f.parent),modifie=f.stat().st_mtime,sft=bool(m.get("sft_masque")),branche=m.get("branche"),fusion=m.get("fusion"),croissance=m.get("croissance"),efficacite=m.get("efficacite"),gradient=m.get("gradient"),collectif=m.get("collectif"),corpus=m.get("corpus"),controleur=controle["bilan"] if controle else None,progression=m.get("progression"),step=m["step"],params=m["params"],pic=m.get("pic_gpu"),tokens=m.get("tokens"),stockage=m.get("stockage"),
                        config={k:arch[k] for k in (*cles,*CHAMPS_LARGEURS,*CHAMPS_REPARTITION) if k in arch}, source=arch.get("source"))
                except (KeyError,ValueError,OSError):continue
            rep[volume]=dict(chemin=str(root),libre=shutil.disk_usage(root if root.exists() else root.parent).free,reprises=reprises)
        return rep

    @app.post("/api/continuer")
    def continuer_entrainement(demande: RepriseDirecte):
        etat=controleur.etat()
        if etat and etat.get("code") is None:
            raise HTTPException(409,"Un entraînement est déjà en cours.")
        for volume,v in espaces_pages().items():
            for nom,m in v["reprises"].items():
                if (Path(v["chemin"])/nom).as_posix()==Path(demande.modele).as_posix():
                    cible=dict(m,int4=True,volume=volume,nom=nom,pas=m["step"])
                    return lancer_verifie(plan_continuation(cible,demande),demande)
        cible=next((m for m in modeles() if m["id"]==demande.modele),None)
        if not cible:raise HTTPException(404,"Checkpoint introuvable.")
        return lancer_verifie(plan_continuation(cible,demande),demande)

    @app.post("/api/run")
    def lancement(c: Entrainement):
        return lancer_verifie(c)

    def lancer_verifie(c,continuation=None):
        local_requis = (c.workers.strip() or c.offload or c.vision or c.geler_llm or c.etage_actif != -1
                        or c.cycle_etages or c.cycle_sft_passages is not None or c.construction_int4
                        or c.mode in ("greffe", "ajouter_etage"))
        if c.couture:
            pages = c.stockage != "standard"
            if (local_requis or c.profondeur != 0 or c.auxiliaire or c.rotation or c.extension
                    or c.parcours_int4 or c.efficacite or c.experience or c.recits is not None
                    or c.etages < 2 or (pages and (not c.reprise_pages or c.mode != "nouveau"))
                    or (not pages and (not c.base or c.mode != "resume"))):
                raise ValueError("Couture · choisis une base texte complète avec au moins deux étages et une correction globale sans gel.")
            c.lr_auto, c.lr = False, lr_couture(c.lr, c.lr_auto)
        if "profondeur" not in c.model_fields_set:
            c.profondeur = 1 if local_requis else 0
        base, mode = (None, "avec" if c.contexte_direct else "sans")
        if c.recits is not None and (c.experience or c.mode!="resume" or c.profondeur!=0 or c.stockage!="standard" or c.batch!=16 or c.contexte!=1024 or c.collectif or c.auxiliaire or c.controleur_auto or not c.atelier_corpus or c.pas>12818 or c.extension or c.adam8bit or c.moteur!="adamw"):
            raise ValueError("Reprise narrative globale, 16 × 1 024, AdamW sans arbitre ni contrôleur.")
        if c.efficacite:
            from efficacite import verifier
            o=c.efficacite
            verifier(o,batch=c.batch,etages=c.etages,global_actif=c.profondeur==0,
                     atelier=c.atelier_corpus.model_dump() if c.atelier_corpus else None,
                     incompatible=local_requis or c.mode not in ("nouveau","resume") or c.experience or c.recits is not None or
                     o.machines>1 and (c.collectif or c.liberer or c.adam8bit or c.moteur!="adamw"))
            if o.professeur:
                prof=Path(o.professeur)
                if prof.is_symlink() or not (prof/"hierarchie.json").is_file():
                    modele_perm(o.professeur)
                elif prof.parent not in [volume_pages(v) for v in (["studio"] if distant else ["studio","maison"])] or (prof/"hierarchie.json").is_symlink():
                    raise ValueError("Professeur INT4 hors catalogue.")
        if c.collectif and c.collectif.continu and (not c.collectif.contextuel or c.collectif.memoire):
            raise ValueError("En continu, active l’arbitre contextuel et décoche la mémoire des conclusions.")
        if c.collectif and (c.etages<2 or c.workers.strip() or c.vision or c.collectif.k not in (8,16,32,64)):
            raise ValueError("L’arbitre demande au moins deux étages texte locaux et 8, 16, 32 ou 64 candidats.")
        if c.atelier_corpus:
            from donnees import sources_huggingface
            if c.vision or c.mode=="finetune":
                raise ValueError("Désactive l’atelier pour la vision ou le SFT.")
            if c.parcours_int4 and not c.atelier_corpus.packing:
                raise ValueError("Active le remplissage pour le contexte segmenté.")
            if c.hf_dataset:
                c.streaming=True
                for spec in [c.hf_dataset,*c.atelier_corpus.etages.values()]:
                    sources_huggingface(spec,c.hf_config,c.text_field)
            elif c.atelier_corpus.etages:
                raise ValueError("Les mélanges par étage nécessitent une source Hugging Face.")
        if c.profondeur != 1 and local_requis:
            raise ValueError("Gradient partagé · sélectionne tous les étages simultanés, texte local sans offload classique, ni croissance.")
        if c.experience and (c.mode!="resume" or c.stockage!="standard" or c.collectif or c.controleur_auto or c.workers.strip() or c.cycle_etages or c.etage_actif!=-1 or c.offload or c.moteur!="adamw" or c.adam8bit or not c.checkpointing or not c.atelier_corpus):
            raise ValueError("Ce checkpoint utilise un ancien protocole figé. Quitte ce protocole pour modifier les réglages.")
        pagine=c.stockage!="standard"
        if c.placement_global != "auto" and (
            not pagine or c.etages < 2 or 0 < c.profondeur < c.etages
        ):
            raise ValueError("Le placement global demande plusieurs étages MoE INT4 et une correction globale.")
        croissance = c.construction_int4
        if croissance:
            if not pagine or (not c.reprise_pages and (croissance.ajout or croissance.actif!=0)):
                raise ValueError("Commence par E0 ou sélectionne une base INT4.")
            if croissance.actif>=c.etages or croissance.joint>c.pas or (not croissance.actif and croissance.joint):
                raise ValueError("Vérifie l’étage actif et les pas de consolidation.")
        if c.parcours_int4 and not (pagine and c.reprise_pages):
            raise ValueError("Sélectionne un checkpoint INT4 avant l’extension.")
        if pagine:
            corrections = []
            if c.mode != "nouveau":
                corrections.append("Architecture · choisis Nouveau modèle, puis sélectionne le modèle INT4 en haut et clique sur Reprendre.")
            if c.workers.strip():
                corrections.append("Architecture · vide le champ Workers distants.")
            if c.etage_actif != -1 or c.cycle_etages or c.cycle_sft_passages is not None:
                corrections.append("Architecture · sélectionne Tous les étages simultanés (standard).")
            for actif, titre in ((c.compile, "Compiler le modèle"), (c.offload, "Offload RAM"),
                                 (c.geler_llm, "Geler le LLM"), (c.vision, "Vision SigLIP")):
                if actif:
                    corrections.append(f"Performance · décoche « {titre} ».")
            if c.experts_etages:
                for i, nombre in enumerate(c.experts_etages):
                    if nombre < 1:
                        corrections.append(f"Architecture · étage {i}, indique au moins un expert et un Top-K inférieur ou égal au nombre d’experts.")
            elif not c.experts:
                corrections.append(f"Architecture · règle Experts MoE sur au moins {c.top_k} pour le Top-K choisi.")
            if corrections:
                raise ValueError(" ".join(corrections))
            destination=volume_pages(c.volume_pages)
            if c.reprise_pages:
                reprise=(destination/c.reprise_pages).resolve()
                if (reprise.parent!=destination.resolve() or reprise.name!=c.reprise_pages or
                    not (reprise/"hierarchie.json").is_file() or (reprise/"hierarchie.json").is_symlink()):
                    raise ValueError("Checkpoint paginé introuvable.")
                manifeste=json.loads((reprise/"hierarchie.json").read_text())
                if continuation and manifeste["step"]!=continuation.pas:
                    raise HTTPException(409,"La sauvegarde a changé.")
                arch=manifeste["architecture"]
                if c.couture and (arch["etages"] != c.etages or manifeste.get("branche")
                                  or manifeste.get("progression") or manifeste.get("sft_masque")):
                    raise ValueError("Couture · sélectionne une base paginée complète, non segmentée, avant SFT.")
                if c.precision_experts and c.precision_experts!=arch.get("precision_experts","int4"):
                    raise ValueError("La précision des experts doit correspondre au checkpoint.")
                c.precision_experts=arch.get("precision_experts","int4")
                mode = "avec" if arch.get("contexte_direct", True) else "sans"
                if c.couture or c.parcours_int4 or croissance or c.atelier_corpus:
                    from construction_int4 import agrandir, profils
                    if manifeste.get("progression") and not c.parcours_int4:
                        raise ValueError("Réactive la lecture segmentée pour ce checkpoint.")
                    if croissance and croissance.ajout:
                        arch=agrandir(arch,croissance.ajout.model_dump())
                        if croissance.actif!=arch["etages"]-1:
                            raise ValueError("Le nouvel étage doit être actif.")
                    if profils(c.model_dump())!=profils(arch):
                        raise ValueError("Le profil des étages existants doit être conservé.")
                    for cle in ("width","layers","vocab","etages","partage","porte_contexte","tranche","seed"):
                        if getattr(c,cle)!=arch[cle]:
                            raise ValueError(f"Construction INT4 · restaure {cle} à {arch[cle]} en resélectionnant la base.")
                if c.parcours_int4:
                    if c.parcours_int4.cible < arch["contexte"]:
                        raise ValueError("La cible doit au moins égaler le contexte enregistré.")
        etages = c.etages
        greffe = c.mode == "greffe"
        ajout = c.mode == "ajouter_etage"
        if c.mode != "nouveau":
            if c.mode not in ("resume", "finetune", "greffe", "ajouter_etage"):
                raise ValueError("Mode d’entraînement inconnu.")
            base, mode = modele_perm(c.base)
            ckpt = metadata(base, mode)
            if c.couture and (ckpt.get("etages") != c.etages or ckpt.get("vision") or checkpoint_sft(ckpt)):
                raise ValueError("Couture · sélectionne une base texte multi-étages avant SFT.")
            if continuation and ckpt.get("step")!=continuation.pas:
                raise HTTPException(409,"La sauvegarde a changé.")
            if not greffe:
                etages = ckpt.get("etages", 2)
        if greffe:
            if c.vision or c.geler_llm or ckpt.get("vision"):
                raise ValueError("La greffe de l’étage 0 est réservée aux modèles texte.")
            if etages < 2 or c.etage_actif > 1:
                raise ValueError("La greffe nécessite au moins deux étages. Commence à l’étage 0 ou 1.")
            c.width, c.vocab = ckpt["width"], ckpt["vocab"]
            c.contexte = max(c.contexte, ckpt["contexte"])
            c.top_k, c.partage = ckpt.get("top_k", 2), ckpt.get("partage", False)
        from contexte_long import verifier
        if c.prefixe_bits not in (0,4,8):
            raise ValueError("Préfixe attendu en 4 ou 8 bits.")
        if c.attention_config is not None:
            verifier(c.attention_config, ckpt["width"] if base else c.width)
            if base and c.attention_config.get("kv_heads",0)!=(ckpt.get("attention_config") or {}).get("kv_heads",0):
                raise ValueError("Le nombre de têtes KV doit correspondre à la base.")
        if c.extension and (c.mode not in ("resume","finetune") or c.contexte <= ckpt["contexte"]):
            raise ValueError("L’extension RoPE nécessite une reprise ou un fine-tuning et une fenêtre supérieure à celle de la base.")
        if ajout:
            couches, experts, seuils = profil_extension_etages(ckpt, c.couches_etages, c.experts_etages, c.top_k_etages)
            c.couches_etages, c.experts_etages = list(couches), list(experts)
            c.top_k_etages = list(seuils)
            c.layers, c.experts = sum(couches), max(experts)
            c.etages = etages = len(couches)
            c.width, c.contexte, c.vocab = ckpt["width"], ckpt["contexte"], ckpt["vocab"]
            c.top_k, c.partage = ckpt.get("top_k", 2), ckpt.get("partage", False)
            c.etage_actif = etages - 1
        elif base and not greffe:
            profil = repartition_etages(ckpt.get("layers", 4), etages, ckpt.get("experts", 0),
                                        ckpt.get("top_k", 2), **champs_repartition(ckpt))
            for cle, valeurs in zip(CHAMPS_REPARTITION, profil, strict=True):
                demande = getattr(c, cle)
                if demande is not None and tuple(demande) != valeurs:
                    raise ValueError("La répartition doit correspondre au checkpoint de base.")
        else:
            couches, experts, seuils = repartition_etages(c.layers, c.etages, c.experts, c.top_k, **champs_repartition(c))
            if greffe:
                source = repartition_etages(ckpt.get("layers", 4), ckpt.get("etages", 2),
                                            ckpt.get("experts", 0), c.top_k, **champs_repartition(ckpt))
                for cle, valeurs, origine in zip(CHAMPS_REPARTITION, (couches, experts, seuils), source, strict=True):
                    if getattr(c, cle) is not None and valeurs[0] != origine[0]:
                        raise ValueError("La géométrie de l’étage 0 doit correspondre au checkpoint source.")
                c.couches_etages = list(couches := (source[0][0], *couches[1:]))
                c.experts_etages = list(experts := (source[1][0], *experts[1:]))
                c.top_k_etages = list((source[2][0], *seuils[1:]))
            if sum(couches) > 128 or max(experts) > 128:
                raise ValueError("Studio accepte jusqu’à 128 couches au total et 128 experts par étage.")
            c.layers, c.experts = sum(couches), max(experts)
        dimensions_experts(c.width, c.etages, **champs_largeurs(c))
        workers = urls_workers(c.workers)
        from pilotage import verifier_options
        if c.kernels is None and not c.workers.strip() and not c.compile and c.device in {f"cuda:{i}" for i in cartes_triton()}:
            c.kernels = {"mode":"adaptatif"}
        verifier_options(c.kernels or {})
        if workers and (c.kernels or {}).get("mode","standard")!="standard":
            raise ValueError("Les kernels personnalisés nécessitent des étages locaux.")
        if c.cycle_sft_passages is not None and (
            c.mode not in ("finetune", "resume") or c.cycle_etages or c.cycle_memes_lots
            or c.etage_actif != -1 or etages < 2 or workers or c.offload or c.vision or c.geler_llm
            or c.extension or c.hf_dataset or c.streaming or ckpt.get("vision") or ckpt.get("format")
            or c.mode == "resume" and (not base.is_dir() or not checkpoint_sft(ckpt))
        ):
            raise ValueError("Le cycle SFT nécessite un checkpoint texte, un corpus local et au moins deux étages, sans offload ni workers.")
        if c.consolidation and (not (c.cycle_etages or c.cycle_sft_passages is not None) or c.consolidation > c.pas):
            raise ValueError("Choisis un cycle et au maximum autant de pas de consolidation que de pas par étage.")
        if workers and (c.attention_config or (base and ckpt.get("attention_config")) or c.moteur!="adamw" or c.liberer):
            raise ValueError("Les options expérimentales nécessitent des étages locaux.")
        if workers and (c.porte_contexte or (base and ckpt.get("porte_contexte"))):
            raise ValueError("Les portes de contexte nécessitent des étages locaux.")
        if c.cycle_memes_lots and not (c.cycle_etages and c.streaming and c.hf_dataset):
            raise ValueError("Le rejeu du cycle nécessite un corpus Hugging Face en streaming.")
        if c.cycle_etages and (
            c.mode != "resume" or not base.is_dir() or c.etage_actif != -1 or workers or c.offload
            or c.vision or c.geler_llm or ckpt.get("vision") or ckpt.get("format") or checkpoint_sft(ckpt)
        ):
            raise ValueError("Le cycle nécessite un checkpoint de pré-entraînement texte monolithique, sans workers ni offload.")
        if c.etage_actif >= 0:
            if c.etage_actif >= etages:
                raise ValueError(f"Sélectionne un étage entre 0 et {etages - 1}.")
            if workers or c.offload or c.vision or c.geler_llm or (base is not None and ckpt.get("vision")):
                raise ValueError("Le mode séquentiel nécessite un modèle texte local, sans workers ni offload.")
        if workers and len(workers) != etages - 1:
            raise ValueError(f"Ce modèle nécessite {etages - 1} URLs de workers distants.")
        if c.offload and c.adam8bit and c.device.startswith("cuda") and not workers:
            raise ValueError("AdamW 8 bits et offload RAM sont incompatibles pour des étages locaux.")
        if sum(bool(x) for x in (c.data, c.train_file, c.hf_dataset)) != 1 or c.val_file and not c.train_file:
            raise ValueError("Choisis un dossier train/validation, des fichiers locaux ou un corpus Hugging Face.")
        if c.device != "cpu" and not re.fullmatch(r"cuda(?::\d+)?", c.device):
            raise ValueError("Périphérique invalide.")
        if c.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA indisponible sur le maître.")

        if continuation and c.device.startswith("cuda:") and int(c.device.split(":")[1])>=torch.cuda.device_count():
            raise ValueError("GPU absent. Choisis un périphérique dans la reprise avec modifications.")

        def commande():
            if pagine and continuation:
                dossier=reprise
            elif pagine:
                dossier=reprise if c.reprise_pages and not (c.couture or c.parcours_int4 or croissance or c.atelier_corpus) else destination / f"{time.strftime('%Y-%m-%d_%H-%M-%S')} · {(c.precision_experts or 'int4').upper()} · {uuid4().hex[:5]}"
                if c.couture or not c.reprise_pages or c.parcours_int4 or croissance or c.atelier_corpus:dossier.mkdir(parents=True)
            elif c.mode == "resume" and (c.etage_actif >= 0 or c.cycle_etages or c.cycle_sft_passages is not None):
                dossier = base if base.is_dir() else base.parent
            else:
                dossier = racine / f"{time.strftime('%Y-%m-%d_%H-%M-%S')} · {c.mode} · {uuid4().hex[:5]}"
                dossier.mkdir()
            cmd = [sys.executable, "-u", str(script_app), "entrainer", "--out", str(dossier), "--modes", mode]
            options = dict(layers=c.layers, width=c.width, etages=c.etages, experts=c.experts, top_k=c.top_k,
                           context=c.contexte, vocab_size=c.vocab, batch_size=c.batch, steps=c.pas,
                           report=c.report, refresh=c.refresh, lr=c.lr, device=c.device, text_field=c.text_field, seed=c.seed)
            if pagine:
                from taux_pages import options as options_lr
                options.update(options_lr(c))
                options.update(mode_experts=c.mode_experts,precision_experts=c.precision_experts or "int4",placement_global=c.placement_global,stockage=c.stockage,tranche=c.tranche,cache_mio=c.cache_mio,sauvegarde_minutes=c.sauvegarde_minutes)
                if croissance:
                    options["construction_int4"]=croissance.model_dump_json()
                if c.reprise_pages and manifeste.get("sft_masque"):
                    cmd.append("--sft")
                if c.couture:
                    options["base_construction"] = reprise
                    cmd.append("--couture-int4")
                elif continuation:
                    cmd.append("--reprendre-pages")
                elif c.parcours_int4:
                    options.update(base_longue=reprise,parcours_int4=c.parcours_int4.model_dump_json())
                elif (croissance or c.atelier_corpus) and c.reprise_pages:options["base_construction"]=reprise
                elif c.reprise_pages:cmd.append("--reprendre-pages")
                for option in ("retour_direct","cache_adaptatif","cache_predictif","ouverture_fusionnee"):
                    if getattr(c,option):
                        cmd.append("--"+option.replace("_","-"))
                if not c.anticiper:cmd.append("--no-anticiper")
            options.update(profondeur=c.profondeur,auxiliaire=c.auxiliaire)
            if c.rotation:cmd.append("--rotation")
            if c.recits is not None:options["recits"]=c.recits
            if c.experience:options["experience"]=c.experience
            if c.collectif:
                options["collectif"]=c.collectif.model_dump_json()
            if c.atelier_corpus:
                filtres=c.atelier_corpus.model_dump()
                if not filtres["proches"]:
                    del filtres["proches"]
                if filtres["pedagogie"]=="non":
                    del filtres["pedagogie"],filtres["seuil"]
                options["atelier_corpus"]=json.dumps(filtres)
            if c.efficacite:
                options["efficacite"]=c.efficacite.model_dump_json()
            if c.kernels:
                options["kernels"]=json.dumps(c.kernels)
            if c.attention_config is not None:
                options["attention_config"] = json.dumps(c.attention_config)
            options.update(moteur=c.moteur,prefixe_bits=c.prefixe_bits)
            if c.liberer:
                cmd.append("--liberer")
            if not base or greffe or ajout:
                options.update({k: ",".join(map(str, v)) for k, v in (champs_repartition(c) | champs_largeurs(c)).items()})
            if c.etage_actif >= 0 or greffe:
                options["etage_actif"] = c.etage_actif
            if c.porte_contexte:
                cmd.append("--porte-contexte")
            cmd.append("--controleur-auto" if c.controleur_auto else "--no-controleur-auto")
            if c.consolidation is not None:
                options["consolidation"] = c.consolidation
            if c.cycle_etages:
                cmd.append("--cycle-etages")
            if c.cycle_memes_lots:
                cmd.append("--cycle-memes-lots")
            if c.cycle_sft_passages is not None:
                options["cycle_sft"] = c.cycle_sft_passages
            if c.hf_dataset:
                options.update(hf_dataset=c.hf_dataset, hf_rows=c.hf_rows, hf_split=c.hf_split)
                if c.hf_config:
                    options["hf_config"] = c.hf_config
            for nom in ("data", "train_file", "val_file"):
                if valeur := getattr(c, nom):
                    chemin = Path(valeur).expanduser().resolve()
                    if not chemin.exists():
                        raise ValueError(f"Chemin de données introuvable · {chemin}")
                    options[nom] = chemin
            if c.couture and not pagine:
                cmd.append("--couture")
            if base:
                options["greffer_etage0" if greffe else c.mode] = base
            if c.extension:
                options["extension_contexte"] = c.contexte
            for cle, valeur in options.items():
                cmd.extend(("--" + cle.replace("_", "-"), str(valeur)))
            for url in workers:
                cmd.extend(("--worker", url))
            for actif, option in ((c.lr_auto or c.lr == 0,"lr-auto"), (c.adam8bit,"adam8bit"), (c.checkpointing,"gradient-checkpointing"),
                                  (c.compile,"compile"), (c.prefetch,"prefetch"), (c.offload,"offload"), (c.vision,"vision"), (c.geler_llm,"geler-llm"),
                                  (c.streaming and c.hf_dataset,"streaming"),
                                  (not base and not c.hf_dataset,"train-tokenizer")):
                if actif:
                    cmd.append("--"+option)
            cmd.append("--partage" if c.partage else "--no-partage")
            return cmd, dossier

        with verrou_modeles:
            if base is not None and not base.exists():
                raise HTTPException(404, "Le modèle de base a été supprimé.")
            aux = cible_auxiliaire(ressources(racine)["gpu"],c.device,c.gpu_aux)
            controleur.demarrer(commande, couture=c.couture, ajout=bool(ajout or (croissance and croissance.ajout)),
                                temoin_base=manifeste.get("croissance") if pagine and c.couture else None,
                                budget_couture=c.pas, workers=c.workers, cout_h=c.cout_h, base=base,
                                device=c.device, auxiliaire=aux)
        arret["pause"] = False
        return {"statut": "Lancement"}

    @app.post("/api/kernels")
    def changer_kernels(c: ModeKernels):
        etat = controleur.etat()
        if not etat or not ((etat.get("direct") or {}).get("pilotage") or {}).get("possible"):
            raise HTTPException(409,"Changement indisponible sur ce run.")
        try:
            return controleur.kernels(c.run_id,c.mode)
        except RuntimeError as exc:
            raise HTTPException(409,str(exc)) from None

    @app.post("/api/run/{action}")
    def arreter(action: str, run_id: str | None = None):
        if action not in ("pause", "stop"):
            raise HTTPException(404)
        demande = controleur.arreter(run_id)
        if demande:
            arret["pause"] = action == "pause"
        return {"demande": demande}

    @app.get("/api/contexte")
    def contexte():
        return {"courbes_int4":True,"continuation":True,"fabrique_placement":True,"gpu_aux":True,"generaliste_v1":True,"efficacite_v1":True,"gradient_pagine":True,"laboratoire":True,"recits_v1":True,"gradient_groupes":True,"arbitre_continu":True,"arbitre_contextuel":True,"melange_v2":True,"collectif":True,"atelier_corpus":True,"construction_int4":True, "progression_int4": True, "chat_memoire": True, "inference_int4": True, "pages_profils": True, "pages_int4": True, "objectifs_multiples": True, "parcours_sft": True, "syncro_v2": True, "sortie_multicritere": True, "controleur_appris": True, "automatismes": True, "distant": distant, "hote": platform.node() if distant else None,
                "racine_modeles": str(racine.resolve()) if distant else None}

    @app.get("/api/checkpoint/eclat")
    def eclat_checkpoint(modele: str, pas: int, etage: int):
        from transport_etages import ouvrir_reponse

        chemin, mode = modele_perm(modele)
        checkpoint = chemin_checkpoint(chemin, mode)
        if checkpoint.suffix != ".json":
            raise HTTPException(404, "Checkpoint non éclaté.")
        meta = lire_manifest(checkpoint)
        if meta["step"] != pas:
            raise HTTPException(409, "Le checkpoint a changé pendant le transfert. Relance le rapatriement.")
        if not 0 < etage < len(meta["eclats"]):
            raise HTTPException(404, "Éclat introuvable.")
        info = meta["eclats"][etage]
        source = checkpoint.parent / chemin_eclat(info)
        if source.is_file():
            return FileResponse(source, media_type="application/octet-stream")

        def envoyer():
            with ouvrir_reponse(info["url"], "eclat", info) as flux:
                yield from iter(lambda: flux.read(1024**2), b"")

        return StreamingResponse(envoyer(), media_type="application/octet-stream")

    @app.get("/api/telemetrie")
    def telemetrie(workers: str = ""):
        from suivi_collectif import courbes_dossier
        t = controleur.etat()
        r = ressources(racine)
        if not t:
            return dict(ressources=r, workers=etats_workers(workers), run=None)
        historique = []
        arbitrage=None
        progression_arbitre=None
        for ligne in t["contenu"].splitlines():
            mode, _, json_ligne = ligne.partition(" ")
            if ligne.startswith("Arbitre "):
                progression_arbitre=ligne
            if mode=="COLLECTIF":
                try:
                    arbitrage=json.loads(json_ligne)
                except ValueError:
                    pass
            if mode in MODES and json_ligne.startswith("{"):
                try:
                    historique.append(json.loads(json_ligne))
                except ValueError:
                    pass
        courant = historique[-1] if historique else {}
        debut = historique[0] if historique else {}
        precedent = historique[-2] if len(historique) > 1 else courant
        duree = courant.get("seconds", 0) - precedent.get("seconds", 0)
        pas = courant.get("step", 0)
        vitesse = (courant["tokens"] - precedent["tokens"])/duree if duree > 0 else None
        eta = (max(0, courant["objectif"]-pas)*duree/(pas-precedent["step"])
               if duree > 0 and pas > precedent["step"] else None)
        direct = t.get("direct")
        if direct:
            vitesse, eta = direct.get("vitesse"), direct.get("eta")
        code = t["code"]
        statut = ("Sauvegarde en cours" if t["stop"] else "En cours") if code is None else (
            "Erreur" if code else "En pause" if t["stop"] and arret["pause"] else "Arrêté" if t["stop"] else "Terminé")
        return dict(ressources=r, workers=etats_workers(t["workers"] if code is None else workers),
                    run=dict(id=t["id"], temoin_base=t.get("temoin_base"), couture=t.get("couture",False), ajout=t.get("ajout",False), budget_couture=t.get("budget_couture"), device=t.get("device","cuda:0"), auxiliaire=t.get("auxiliaire","cpu"), statut=statut, actif=code is None, dossier=str(t["dossier"]),
                             nb_saves=t["nb_saves"], courbes_collectif=courbes_dossier(t["dossier"]),
                             historique=historique, progression_arbitre=progression_arbitre, collectif=arbitrage, courant=courant, direct=direct, vitesse=vitesse, eta=eta,
                             cout=round(t["cout_h"]*max(0,courant.get("seconds",0)-debut.get("seconds",0))/3600,4)
                             if t["cout_h"] else None, journal=t["contenu"].splitlines()[-80:]))

    @app.post("/api/guide/sonde")
    def sonde_guide(c: Entrainement, rappel: bool = False):
        from modele import Modele
        from pilotage import verifier_options
        machine = ressources(racine)
        cpu = c.device == "cpu"
        gpu = next((g for g in machine["gpu"] if c.device == f"cuda:{g['index']}"), None)
        if not cpu and not gpu:
            raise ValueError("Périphérique indisponible sur cette machine.")
        if rappel:
            chemin, mode = modele_perm(c.base)
            ckpt = metadata(chemin, mode)
            if c.contexte > ckpt["contexte"] or ckpt.get("vision"):
                raise ValueError("Choisis un palier déjà entraîné sur un modèle texte.")
            payload = dict(checkpoint=str(chemin), longueur=c.contexte, device=c.device)
        else:
            if (c.mode!="nouveau" or c.vision or c.workers or c.offload or c.etage_actif!=-1
                    or c.couches_etages or c.experts_etages or c.top_k_etages or c.compile):
                raise ValueError("La sonde compare des modèles texte neufs, uniformes et résidents, sans compilation globale.")
            if c.layers>32 or c.experts>32 or c.batch*c.contexte>(2048 if cpu else 16384):
                raise ValueError("Sonde trop volumineuse. Réduis le contexte ou le batch.")
            verifier_options(c.kernels or {})
            with torch.device("meta"):
                modele = Modele(c.vocab,c.contexte,width=c.width,layers=c.layers,etages=c.etages,
                         experts=c.experts,top_k=c.top_k,partage=c.partage,porte_contexte=c.porte_contexte,contexte_direct=c.contexte_direct,
                         attention_config=c.attention_config, **champs_largeurs(c))
            params = sum(p.numel() for p in modele.parameters())
            libre = machine["ram"]["libre"] if cpu else gpu["libre"]
            besoin = 16 * params
            if not cpu and c.moteur == "hybride4" and c.liberer:
                # Poids FP32, moments compacts des experts et gradients de l’étage courant.
                experts = min(params, sum(2*c.width*h*l*c.experts for h,l in zip(modele.largeurs_experts,modele.couches_etages)))
                local = max(sum(p.numel() for p in etage.parameters()) for etage in modele.etages)
                besoin = 4 * params + 8 * (params - experts) + experts * 0.6 + 6 * (local + c.vocab * c.width)
            besoin += c.batch * c.contexte * c.width * 128
            if (not libre or (cpu and params > 40_000_000) or besoin > libre * .85
                    or (not cpu and 4 * params > machine["ram"]["libre"] * .8)):
                raise ValueError("Modèle trop grand pour la sonde rapide avec la mémoire disponible.")
            payload=c.model_dump(include={"device","seed","moteur","adam8bit","liberer","vocab","contexte",
                "width","layers","etages","experts","top_k","partage","attention_config","porte_contexte",
                "kernels","batch","checkpointing",*CHAMPS_LARGEURS})
        with calcul:
            if (controleur.etat() or {}).get("code", 0) is None:
                raise ValueError("Attends la fin du run actif pour mesurer la machine.")
            try:
                resultat=subprocess.run([sys.executable,str(HERE/"sonde_guide.py")],input=json.dumps(payload),
                    capture_output=True,text=True,timeout=180)
            except subprocess.TimeoutExpired as exc:
                raise ValueError("Sonde interrompue après trois minutes. Choisis un palier plus court.") from exc
            if resultat.returncode or not resultat.stdout.strip():
                raise ValueError("Sonde interrompue. "+(resultat.stderr.strip().splitlines() or ["Vérifie la mémoire libre."])[-1][:230])
            return json.loads(resultat.stdout.splitlines()[-1])

    @app.post("/api/generation")
    def generation(c: Generation):
        if c.graine_generation is None:
            from secrets import randbits
            c = c.model_copy(update={"graine_generation":randbits(31)})
        chemin = Path(c.modele)
        volumes = [volume_pages("studio")]
        if not distant:
            volumes.append(volume_pages("maison"))
        pagine = (chemin.parent in volumes and chemin.name not in ("", ".", "..")
                  and not chemin.is_symlink() and (chemin / "hierarchie.json").is_file())
        if pagine:
            if c.image:
                raise ValueError("Le banc INT4 accepte uniquement du texte.")
            from inference_pages import inferer
        else:
            chemin, mode = modele_perm(c.modele)
        appareil = c.appareil or (c.appareil_int4 if pagine else "cpu")

        def produire(cible):
            if pagine:
                options = c.model_copy(update={"appareil_int4": cible})
                resultat = inferer(chemin, options, lambda charge: generer_mesure(chemin, "int4", options, charge))
            else:
                resultat = generer_mesure(chemin, mode, c, appareil=cible)
            resultat.update(appareil=cible, repli=cible != appareil, graine_generation=c.graine_generation)
            return resultat

        with calcul:
            if appareil == "cpu":
                return produire("cpu")
            if not torch.cuda.is_available() or torch.device(appareil).index >= torch.cuda.device_count():
                if c.repli_cpu:
                    return produire("cpu")
                raise ValueError("GPU indisponible. Choisis un autre périphérique dans Performance et mémoire.")
            try:
                with torch.cuda.device(appareil):
                    return produire(appareil)
            except torch.cuda.OutOfMemoryError as exc:
                if not c.repli_cpu:
                    raise ValueError("VRAM insuffisante. Active la gestion automatique ou choisis le CPU.") from exc
            finally:
                torch.cuda.empty_cache()
            # Sortir du bloc except libère le traceback et les tenseurs de la tentative GPU.
            return produire("cpu")

    def generer_mesure(chemin, mode, c, charge=None, appareil="cpu"):
        if charge is None:
            ckpt = chemin_checkpoint(chemin, mode)
            revision = ckpt.stat().st_mtime_ns
            charge = (charger(str(chemin), mode, revision) if appareil == "cpu" else
                      charger_inference(chemin, mode, appareil))
        model, tokenizer, device = charge
        if mode == "int4" and c.brut and 1 + len(tokenizer.encode(c.prompt).ids) > model.contexte:
            raise ValueError(f"L’amorce dépasse le contexte de {model.contexte} tokens.")
        controleur = None
        decision=None
        if c.collectif:
            import collectif
            f=chemin/"hierarchie.json" if mode=="int4" else ckpt
            rev=model.revision_collectif if mode=="int4" else collectif.revision(f)
            if mode!="int4" and rev[0]!=revision:
                raise ValueError("Le checkpoint vient de changer. Réessaie.")
            decision=collectif.Decision(model,c.collectif.model_dump(),collectif.lire(f,rev))
        elif c.controleur_appris or c.sortie_auto:
            data = model.controleur_int4 if mode=="int4" else controleur_checkpoint(ckpt, revision)
            if data:
                controleur = sortie.ControleurSortie(data["profils"], device)
            elif c.controleur_appris:
                raise ValueError("Entraîne le contrôleur pour cette version du checkpoint.")
        image = None
        if c.image:
            if not model.vision:
                raise ValueError("Le checkpoint sélectionné est un modèle texte.")
            from PIL import Image, UnidentifiedImageError
            try:
                raw = base64.b64decode(c.image, validate=True)
                with Image.open(BytesIO(raw)) as entree:
                    if entree.width * entree.height > 16_000_000:
                        raise ValueError("L’image dépasse 16 millions de pixels.")
                    image = entree.convert("RGB")
            except (UnidentifiedImageError, binascii.Error, Image.DecompressionBombError) as exc:
                raise ValueError("Image illisible.") from exc
        routes = model.routeurs()
        routeur = routes[-1] if routes else None
        compte = torch.zeros(len(routeur.experts),dtype=torch.long) if routeur is not None else None
        def compter(module, *_):
            if module.routes is not None:
                compte.add_(torch.bincount(module.routes.flatten().cpu(), minlength=len(compte)))
        stats = dict(performance=dict(kv=c.kv_dynamique,speculation=c.speculation))
        if routeur is not None:
            routeur.observe = True
            hook = routeur.register_forward_hook(compter)
        depart = time.perf_counter()
        try:
            options = dict(charge=charge, collectif=decision, controleur=controleur, top_p=c.top_p, seuil_sortie=0 if c.sortie_auto else c.seuil_sortie, stabilite=c.stabilite,
                           entropie_max=c.entropie_max, repetition_penalty=c.repetition_penalty, stats=stats, limite_caracteres=False)
            if c.brut:
                rep = continuer(chemin, mode, c.prompt, c.maximum, c.temperature, c.graine_generation, image=image, brut=True, **options)[len(c.prompt):]
            else:
                rep = repondre_conversation(chemin, mode, c.prompt, c.historique, c.maximum, c.temperature, c.graine_generation, image=image, **options)
        finally:
            if routeur is not None:
                hook.remove()
                routeur.observe = False
                routeur.routes = None
        sec = time.perf_counter()-depart
        experts = [] if compte is None else [dict(expert=i+1, passages=n) for i,n in
                    sorted(enumerate(compte.tolist()),key=lambda x:-x[1])[:4] if n]
        return dict(texte=rep, performance=stats["performance"], collectif=decision.bilan(tokenizer) if decision else None, sorties=stats.get("sorties"), tokens=stats["tokens"], vitesse=stats["tokens"]/max(.001,sec), experts=experts)

    def soumettre(nom, travail, modele=None, annulation=None):
        identifiant = uuid4().hex
        with verrou_jobs:
            if modele is not None and not modele.exists():
                raise HTTPException(404, "Le modèle a été supprimé.")
            if any(j["nom"] == nom and j["etat"] in ("En attente", "En cours") for j in jobs.values()):
                raise ValueError("Cette opération est déjà en cours.")
            jobs[identifiant] = dict(nom=nom, etat="En attente", modele=str(modele) if modele is not None else None)
            if annulation is not None:
                annulations_envoi[identifiant] = annulation
        def executer():
            try:
                jobs[identifiant]["etat"] = "En cours"
                jobs[identifiant].update(resultat=travail(jobs[identifiant]), etat="Terminé")
            except EnvoiAnnule:
                jobs[identifiant].update(etat="Annulé")
            except Exception as exc:
                jobs[identifiant].update(erreur=str(exc), etat="Erreur")
            finally:
                with verrou_jobs:
                    annulations_envoi.pop(identifiant, None)
        executor.submit(executer)
        return {"id": identifiant}

    from fabrique import installer as installer_fabrique
    installer_fabrique(app,soumettre,environnement_run,EnvoiAnnule)

    def index_int4(modele):
        d = Path(modele)
        volumes = [volume_pages("studio")] + ([] if distant else [volume_pages("maison")])
        f = d/"hierarchie.json"
        if d.parent in volumes and d.name not in ("",".","..") and not d.is_symlink() and f.is_file() and not f.is_symlink():
            return f

    @app.get("/api/collectif")
    def lire_collectif(modele: str):
        import collectif
        f=index_int4(modele) or chemin_checkpoint(*modele_perm(modele))
        data=collectif.lire(f)
        from suivi_collectif import consulter
        return dict(courbes=consulter(f),attention_disponible=bool(data and data.get("attention")), **({k:data[k] for k in ("bilan","k","memoire","automatique")} if data else {}))

    @app.post("/api/collectif")
    def entrainer_collectif(c: CalibrationCollectif):
        import collectif
        f=index_int4(c.modele)
        if f:
            mode="int4"
        else:
            chemin,mode=modele_perm(c.modele)
            f=chemin_checkpoint(chemin,mode)
        def travail(job):
            with calcul:
                options=c.model_dump()
                options["continu"]=False
                choix=c.appareil_calibration
                auto=choix=="auto"
                if auto:
                    run=controleur.etat()
                    actif=run and run["code"] is None
                    choix=cible_auxiliaire(ressources(racine)["gpu"],run.get("device","cuda:0") if actif else None,
                                            c.gpu_aux)
                if choix.startswith("cuda") and torch.device(choix).index>=torch.cuda.device_count():
                    raise ValueError("GPU de calibration indisponible. Choisis CPU ou Automatique.")
                def executer(device):
                    options["appareil_calibration"]=device
                    return collectif.calibrer(f,mode,options,texte=c.texte,
                        progression=lambda msg: job.update(progression=f"{device} · {msg}"))
                try:
                    if choix=="cpu":return executer(choix)
                    with torch.cuda.device(choix):
                        return executer(choix)
                except torch.cuda.OutOfMemoryError:
                    if not auto or choix=="cpu":
                        raise ValueError("VRAM insuffisante pour la calibration. Choisis CPU.")
                torch.cuda.empty_cache()
                return executer("cpu")
        return soumettre("Calibration de l’arbitre",travail,f.parent)

    @app.post("/api/competences")
    def competences(c: dict[str,str]):
        from atelier_corpus import evaluer
        from collectif import lire as lire_jury
        modele=c.get("modele","")
        f=index_int4(modele)
        chemin,mode=(f.parent,None) if f else modele_perm(modele)
        def sonder(model,tok,job,rev,pas):
            from collectif import revision
            cible=f or chemin_checkpoint(chemin,mode)
            if revision(cible)!=rev:
                raise ValueError("Le checkpoint a changé pendant le chargement. Relance la mesure.")
            if c.get("serie")=="progression":
                from sondes_progressives import VERSION
                jury=lire_jury(cible,rev)
                lignes=evaluer(model,tok,job,jury,parcours=True)
                for ligne in lignes:
                    ligne.update(pas=pas,protocole=VERSION,revision=str(rev[0]),memoire=bool(jury and jury.get("memoire")))
                return lignes
            if c.get("serie")=="domaines":
                from sondes_domaines import mesurer
                return [dict(x,pas=pas) for x in mesurer(model,tok,job,c.get("groupe","tous"))]
            return evaluer(model,tok,job,lire_jury(cible,rev))
        def travail(job):
            def tester(device):
                from collectif import revision
                rev=revision(f or chemin_checkpoint(chemin,mode))
                job.update(progression="Évaluation · "+device)
                if f:
                    from inference_pages import charger_pages
                    (model,tok,_),cache,pas=charger_pages(chemin,device,0,1,False)
                    try:
                        return sonder(model,tok,job,rev,pas)
                    finally:
                        cache.valeurs.clear()
                model,tok,_=charger_inference(chemin,mode,device)
                return sonder(model,tok,job,rev,model.pas_evaluation)
            with calcul:
                run=controleur.etat()
                actif=run and run["code"] is None
                device=cible_auxiliaire(ressources(racine)["gpu"],run.get("device","cuda:0") if actif else None,
                                        c.get("auxiliaire","cpu"))
                # nvidia-smi voit aussi les cartes masquées au processus PyTorch.
                if device!="cpu" and torch.device(device).index < torch.cuda.device_count():
                    try:
                        with torch.cuda.device(device):
                            return [dict(x,appareil=device) for x in tester(device)]
                    except torch.cuda.OutOfMemoryError:
                        pass
                    finally:
                        torch.cuda.empty_cache()
                return [dict(x,appareil="cpu") for x in tester("cpu")]
        return soumettre("Sondes par compétence",travail,chemin)

    @app.get("/api/controleur")
    def bilan_controleur(modele: str):
        f = index_int4(modele)
        ckpt = f or chemin_checkpoint(*modele_perm(modele))
        data = (sortie.lire if f else controleur_checkpoint)(ckpt, ckpt.stat().st_mtime_ns)
        return {"bilan": data["bilan"] if data else None}

    @app.post("/api/controleur")
    def calibrer(c: Calibration):
        if f:=index_int4(c.modele):
            def travail_int4(job):
                from construction_int4 import calibrer_pages
                with calcul:
                    return calibrer_pages(f.parent,texte=c.texte,progression=lambda msg: job.update(progression=msg))
            return soumettre("Calibration INT4",travail_int4,f.parent)
        chemin, mode = modele_perm(c.modele)
        ckpt = chemin_checkpoint(chemin, mode)
        revision = ckpt.stat().st_mtime_ns

        def travail(job):
            with calcul:
                model, tokenizer, _ = charger(str(chemin), mode, revision)
                ids = tokenizer.encode(c.texte, add_special_tokens=False).ids
                resultat = sortie.entrainer(model, ids, lambda msg: job.update(progression=msg))
                sortie.enregistrer(ckpt, revision, resultat)
                return resultat["bilan"]

        return soumettre("Calibration du contrôleur", travail, chemin)

    @app.get("/api/jobs/{identifiant}")
    def job(identifiant: str):
        if identifiant not in jobs:
            raise HTTPException(404)
        j=dict(jobs[identifiant])
        if "calculs" in j:
            j["calculs"]={k:dict(v) for k,v in list(j["calculs"].items())}
        return j

    @app.post("/api/jobs/{identifiant}/annuler-envoi")
    def annuler_envoi(identifiant: str):
        with verrou_jobs:
            signal_envoi = annulations_envoi.get(identifiant)
            if (signal_envoi is None or jobs[identifiant]["etat"] not in ("En attente", "En cours")
                    or jobs[identifiant].get("publication")):
                return {"demande": False}
            signal_envoi.set()
            jobs[identifiant]["annulation_demandee"] = True
        return {"demande": True}

    @app.post("/api/corpus/sft")
    def corpus_sft(profil: str = "fr-code", source: str = ""):
        from corpus_sft import preparer_corpus, preparer_corpus_court

        mixtes = ("fr-texte-raisonnement", "fr-code-raisonnement")
        if profil not in ("fr-code", "fr-court", "fr-texte", "fr-raisonnement", *mixtes):
            raise ValueError("Profil de corpus inconnu.")

        def preparer(job):
            datation = time.strftime("%Y-%m-%d_%H-%M-%S")
            dossier = HERE / "donnees_sft_prepares" / f"{datation}-{uuid4().hex[:8]}"

            def progression(texte):
                job["progression"] = texte

            if profil == "fr-raisonnement":
                from corpus_sft import preparer_raisonnement
                return preparer_raisonnement(dossier)
            if profil in mixtes:
                from corpus_sft import preparer_corpus_mixte
                origine = Path(source).expanduser() if source else HERE / "donnees_sft"
                if not source and not (origine / "train.txt").is_file():
                    origine = Path(dernier_corpus_sft(dossier.parent) or origine)
                if not all((origine / f"{s}.txt").is_file() for s in ("train", "validation")):
                    raise ValueError("Choisis un dossier de dialogues train/validation ou prépare d’abord le corpus FR + Code.")
                return preparer_corpus_mixte(origine.resolve(), dossier, python=profil == "fr-code-raisonnement")
            if profil in ("fr-court", "fr-texte"):
                origine = source or dernier_corpus_sft(dossier.parent)
                if not origine:
                    raise ValueError("Prépare d’abord un corpus FR + Code ou sélectionne un dossier train/validation.")
                progression("Sélection locale des échanges courts")
                return preparer_corpus_court(Path(origine).expanduser().resolve(), dossier,
                                              texte_seul=profil == "fr-texte")
            return preparer_corpus(dossier, progression=progression)

        return soumettre("Préparation du corpus SFT", preparer)

    @app.get("/api/sft/corpus/plus-grand")
    def corpus_sft_plus_grand(actuel: str = "", profil: str = ""):
        repertoire = HERE / "donnees_sft_prepares"
        courant = Path(actuel).expanduser().resolve() / "train.txt" if actuel else None

        def profil_corpus(dossier):
            try:
                bilan = json.loads((dossier / "selection.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            return bilan.get("profil") if isinstance(bilan, dict) else None

        profil_actuel = profil_corpus(courant.parent) if courant else None
        profil_requis = "fr-texte" if "fr-texte" in (profil, profil_actuel) else profil_actuel or profil
        minimum = courant.stat().st_size if courant and courant.is_file() else 0
        plus_grand, taille = None, minimum
        if repertoire.is_dir():
            for dossier in repertoire.iterdir():
                train = dossier / "train.txt"
                if not train.is_file() or not (dossier / "validation.txt").is_file():
                    continue
                if profil_requis and profil_corpus(dossier) != profil_requis:
                    continue
                octets = train.stat().st_size
                if octets > taille:
                    plus_grand, taille = dossier, octets
        if plus_grand is None:
            raise HTTPException(404, "Aucun corpus SFT plus volumineux pour ce même profil.")
        return {"dossier": str(plus_grand.resolve())}

    @app.post("/api/sft/corpus")
    def corpus_sft_mesure(c: MesureCorpusSFT):
        from donnees import mesurer_corpus_sft

        if c.mode not in ("finetune", "resume"):
            raise ValueError("Sélectionne une base pour le fine-tuning ou pour sa reprise.")
        if bool(c.data) == bool(c.train_file) or c.val_file and not c.train_file:
            raise ValueError("Sélectionne un dossier train/validation ou un fichier d’entraînement.")
        chemin, mode = modele_perm(c.base)
        ckpt = metadata_finetune(chemin, mode) if c.mode == "finetune" else metadata(chemin, mode)
        if ckpt.get("vision"):
            raise ValueError("Le comptage automatique est disponible pour les corpus texte.")
        contexte = c.contexte if c.extension and c.mode in ("resume","finetune") else ckpt["contexte"]
        if c.extension and contexte <= ckpt["contexte"]:
            raise ValueError("La fenêtre RoPE étendue doit dépasser celle de la base.")
        chemins = (Path(texte).expanduser().resolve() if texte else None
                   for texte in (c.data, c.train_file, c.val_file))
        data, train_file, val_file = chemins
        return mesurer_corpus_sft(data, train_file, val_file, c.text_field, contexte, ckpt["tokenizer"])

    @app.get("/api/audits")
    def audits():
        resultats = []
        for fiche in modeles():
            chemin, mode = Path(fiche["id"]), fiche["mode"]
            try:
                revision = str(chemin_checkpoint(chemin, mode).stat().st_mtime_ns)
            except OSError:
                continue
            profils = {cle: {k: v for k, v in rapport.items() if k != "exemples"}
                       for cle, rapport in lire_audit(chemin, mode).items() if isinstance(rapport, dict) and rapport.get("revision") == revision}
            resultats.append(dict(id=fiche["id"], nom=fiche["alias"] or f'Syncro {fiche["code"]}',
                                  date=fiche["date"], type=fiche["type"], tokens=fiche["tokens_vus"],
                                  vram_estimee=vram_audit(fiche), profils=profils))
        return dict(domaines={"general": "Général", **DOMAINES}, poids=POIDS, modeles=resultats)

    @app.get("/api/audit/detail")
    def audit_detail(modele: str, profil: str):
        chemin, mode = modele_perm(modele)
        rapport = lire_audit(chemin, mode).get(profil)
        revision = str(chemin_checkpoint(chemin, mode).stat().st_mtime_ns)
        if not isinstance(rapport, dict) or rapport.get("revision") != revision:
            raise HTTPException(404, "Aucun audit de ce type pour ce checkpoint.")
        return rapport

    @app.post("/api/audit")
    def audit(payload: AuditQualite):
        chemin, mode = modele_perm(payload.modele)
        if payload.profil not in GRAINES:
            raise ValueError("Choisis un audit express ou complet.")
        checkpoint = chemin_checkpoint(chemin, mode)
        revision = str(checkpoint.stat().st_mtime_ns)

        def travailler(j):
            etat = controleur.etat()
            if etat and etat["code"] is None:
                raise ValueError("L’audit est disponible après la fin de l’entraînement piloté par cette session.")
            fiche = decrire(chemin, mode, int(revision))
            taille = vram_audit(fiche)
            ram = ressources(racine)["ram"]["libre"]
            if taille is not None and ram is not None and taille > ram * .8:
                raise ValueError("RAM disponible insuffisante pour isoler cet audit CPU.")
            j.update(progression="Chargement CPU")
            tarif = payload.tarif_horaire
            commande = [sys.executable, "-u", str(Path(__file__).with_name("audit_qualite.py")),
                        str(chemin), mode, payload.profil, str(tarif) if tarif is not None else "", revision]
            rapport = None
            with TemporaryFile() as erreurs, subprocess.Popen(
                commande, stdout=subprocess.PIPE, stderr=erreurs, text=True, encoding="utf-8",
            ) as processus:
                for ligne in processus.stdout:
                    if not ligne.startswith("{"):
                        continue
                    message = json.loads(ligne)
                    if "progression" in message:
                        j.update(progression=message["progression"])
                    elif "resultat" in message:
                        rapport = message["resultat"]
                if processus.wait() != 0 or rapport is None:
                    erreurs.seek(max(0, erreurs.tell() - 1800))
                    raise RuntimeError(erreurs.read().decode("utf-8", errors="replace").strip()
                                       or "Le processus d’audit s’est arrêté avant de produire un rapport.")
            if str(checkpoint.stat().st_mtime_ns) != revision:
                raise RuntimeError("Le checkpoint a changé pendant l’audit. Relance sur sa nouvelle version.")
            rapport.update(revision=revision, execution="CPU")
            profils = lire_audit(chemin, mode)
            profils[payload.profil] = rapport
            destination = chemin_audit(chemin)
            temporaire = destination.with_name(f".audit-{uuid4().hex}.tmp")
            try:
                temporaire.write_text(json.dumps(dict(version=VERSION, modele=chemin.name, mode=mode,
                                                      profils=profils), ensure_ascii=False, indent=2), encoding="utf-8")
                temporaire.replace(destination)
            finally:
                temporaire.unlink(missing_ok=True)
            return rapport

        return soumettre("Audit", travailler, chemin)

    # -- Projets collaboratifs : kits fichier et serveur HTTP à jeton -------------------

    from collaboratif import (BAIL_DEFAUT, ErreurCollab, LIMITE_TELEVERSEMENT, ProjetCollab,
                              construire_contribution, importer_kit, projets_ouverts)

    racine_collab = racine / "collab"
    racine_imports = racine / "collab-import"

    def _dossiers_projets():
        if not racine_collab.is_dir():
            return []
        return [d for d in sorted(racine_collab.iterdir()) if (d / "projet_collab.json").is_file()]

    def _jeton_valide(request: Request) -> ProjetCollab:
        entete = request.headers.get("authorization", "")
        if not entete.startswith("Bearer "):
            raise HTTPException(401, "Jeton collaboratif requis.")
        jeton = entete[7:].strip()
        for dossier in _dossiers_projets():
            try:
                projet = ProjetCollab(dossier)
            except (ErreurCollab, OSError, ValueError):
                continue
            if jeton and jeton.isascii() and secrets.compare_digest(projet.jeton, jeton):
                return projet
        raise HTTPException(403, "Jeton collaboratif inconnu.")

    def _projet_de_tache(tid: str, jeton: str | None = None) -> ProjetCollab:
        for dossier in _dossiers_projets():
            projet = ProjetCollab(dossier)
            if any(t["id"] == tid for t in projet.taches()) and (jeton is None or projet.jeton == jeton):
                return projet
        raise HTTPException(404, "Lot introuvable pour ce jeton.")

    def _local(request: Request) -> None:
        if request.client.host not in ("127.0.0.1", "::1", "testclient"):
            raise HTTPException(403, "Action réservée à la machine du coordinateur.")

    import fabrique
    from publication_corpus import installer as installer_publication
    installer_publication(app, lambda: fabrique.RACINE, soumettre, environnement_run, EnvoiAnnule, _local)

    from fastapi.concurrency import run_in_threadpool

    def _cle_lot(request):
        cle = request.headers.get("x-reservation", "")
        if not re.fullmatch("[0-9a-f]{48}", cle):
            raise HTTPException(403, "Clé de réservation requise.")
        return cle

    async def _televerser(request: Request, destination: Path, plafond=LIMITE_TELEVERSEMENT) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporaire = destination.with_name(destination.name + ".televersement")
        total = 0
        try:
            with temporaire.open("xb") as fichier:
                async for bloc in request.stream():
                    total += len(bloc)
                    if total > plafond:
                        raise HTTPException(413, "Archive trop volumineuse pour un téléversement collaboratif.")
                    fichier.write(bloc)
            temporaire.replace(destination)
            return destination
        finally:
            temporaire.unlink(missing_ok=True)

    @app.post("/api/collab/projets")
    async def collab_creer_projet(request: Request):
        _local(request)
        try:
            payload = await request.json()
        except ValueError:
            raise HTTPException(400, "JSON requis.") from None
        nom = str(payload.get("nom") or "").strip()
        base = payload.get("base")
        if not nom:
            raise HTTPException(400, "Donne un nom à la collaboration.")
        dossier = racine_collab / f"projet-{secrets.token_hex(3)}"
        try:
            from fastapi.concurrency import run_in_threadpool
            projet = await run_in_threadpool(ProjetCollab.creer, dossier, nom, str(payload.get("description") or ""), base,
                                        taches=[(t.get("type"), t.get("params") or {})
                                                for t in payload.get("taches") or []])
        except (ErreurCollab, OSError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from None
        return {"projet_id": projet.manifeste["projet_id"], "jeton": projet.jeton,
                "dossier": str(dossier), "url": str(request.base_url).rstrip("/")}

    @app.get("/api/collab/projets")
    def collab_liste_projets(request: Request):
        if request.headers.get("authorization", "").startswith("Bearer "):
            return [_jeton_valide(request).tableau()]
        _local(request)
        return projets_ouverts(racine_collab)

    def _projet_local(request, projet_id):
        _local(request)
        for d in _dossiers_projets():
            projet = ProjetCollab(d)
            if projet.manifeste["projet_id"] == projet_id:
                return projet
        raise HTTPException(404, "Projet introuvable.")

    @app.post("/api/collab/projets/{projet_id}/gestion")
    async def collab_gestion(projet_id: str, request: Request):
        from fastapi.concurrency import run_in_threadpool
        projet = _projet_local(request, projet_id)
        payload = await request.json()
        if payload.get("base"):
            try:
                await run_in_threadpool(projet.attacher_base, payload["base"])
            except (OSError, ValueError, KeyError) as exc:
                raise HTTPException(400, str(exc)) from None
        return {"jeton": projet.jeton, "url": str(request.base_url).rstrip("/"),
                "vue": projet.tableau()}

    @app.post("/api/collab/taches/{tid}/liberer")
    def collab_liberer(tid: str, request: Request):
        projet = _jeton_valide(request)
        try:
            projet.verifier_reservation(tid, request.headers.get("x-reservation"), liberer=True)
        except ErreurCollab as exc:
            raise HTTPException(409, str(exc)) from None
        return {"statut": "disponible"}

    @app.post("/api/collab/projets/{projet_id}/reserver")
    async def collab_reserver(projet_id: str, request: Request):
        projet = _jeton_valide(request)
        if projet.manifeste["projet_id"] != projet_id:
            raise HTTPException(404, "Projet inconnu pour ce jeton.")
        try:
            payload = await request.json()
        except ValueError:
            raise HTTPException(400, "JSON requis.") from None
        if not isinstance(payload, dict) or not isinstance(payload.get("pseudo"), str) or len(payload["pseudo"])>80:
            raise HTTPException(400, "Pseudo invalide.")
        tid = payload.get("tache")
        if not tid:
            disponibles = [t["id"] for t in projet.taches() if t["statut"] == "disponible"]
            if not disponibles:
                raise HTTPException(409, "Aucun lot disponible.")
            tid = disponibles[0]
        try:
            cle = secrets.token_hex(24)
            tache = projet.reserver(tid, payload.get("pseudo"), payload.get("materiel"),
                                    bail=int(payload.get("bail") or BAIL_DEFAUT), cle=cle)
            tache["cle"] = cle
            for champ in ("corpus_archive", "checkpoint"):
                tache["params"].pop(champ, None)
        except ErreurCollab as exc:
            raise HTTPException(409, str(exc)) from None
        return tache

    @app.post("/api/collab/projets/{projet_id}/taches")
    async def collab_ajouter_tache(projet_id: str, request: Request):
        _local(request)
        dossier = next((d for d in _dossiers_projets()
                        if ProjetCollab(d).manifeste["projet_id"] == projet_id), None)
        if dossier is None:
            raise HTTPException(404, "Projet inconnu.")
        try:
            payload = await request.json()
            projet = ProjetCollab(dossier)
            params = payload.get("params") or {}
            type_lot = payload.get("type")
            lots = [params]
            if type_lot == "fabrique_corpus" and payload.get("preparer"):
                from collaboratif import preparer_collecte
                from fastapi.concurrency import run_in_threadpool
                lots = await run_in_threadpool(preparer_collecte, params, int(payload.get("nombre") or 1))
            ids = projet.ajouter_lots(type_lot, lots)
        except (ErreurCollab, OSError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from None
        return {"id": ids[0], "ids": ids}

    @app.get("/api/collab/taches/{tid}/kit")
    def collab_kit(tid: str, request: Request):
        projet = _projet_de_tache(tid, _jeton_valide(request).jeton)
        tache = next(t for t in projet.taches() if t["id"] == tid)
        if tache["statut"] != "reservee":
            raise HTTPException(409, "Réservez le lot avant de télécharger son kit.")
        try:
            cle = _cle_lot(request)
            projet.verifier_reservation(tid, cle)
            archive = projet.exporter_kit(tid)
            projet.verifier_reservation(tid, cle)
        except (ErreurCollab, OSError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from None
        return FileResponse(archive, media_type="application/gzip", filename=archive.name)

    @app.post("/api/collab/taches/{tid}/battement")
    async def collab_battement(tid: str, request: Request):
        projet = _projet_de_tache(tid, _jeton_valide(request).jeton)
        try:
            payload = await request.json()
        except ValueError:
            raise HTTPException(400, "JSON requis.") from None
        try:
            progression = projet.battement(tid, payload.get("pseudo"), payload.get("pas"),
                                           payload.get("perte"), payload.get("tok_s"),
                                           cle=_cle_lot(request),
                                           bail=int(payload.get("bail") or BAIL_DEFAUT))
        except ErreurCollab as exc:
            raise HTTPException(409, str(exc)) from None
        return progression

    @app.post("/api/collab/taches/{tid}/soumettre")
    async def collab_soumettre(tid: str, request: Request):
        projet = _projet_de_tache(tid, _jeton_valide(request).jeton)
        destination = racine_collab / "televersements" / f"{tid}-{secrets.token_hex(4)}.tar.gz"
        try:
            cle = _cle_lot(request)
            projet.verifier_reservation(tid, cle)
            archive = await _televerser(request, destination)
            retour = await run_in_threadpool(projet.soumettre, archive, tid_attendu=tid, cle=cle)
        except (ErreurCollab, OSError, ValueError, tarfile.TarError, EOFError, KeyError, TypeError, sqlite3.Error) as exc:
            raise HTTPException(400, str(exc)) from None
        finally:
            destination.unlink(missing_ok=True)
        return {"statut": "terminee", "archive": retour.name}

    def demarrer_relay(projet):
        # Waiting for a remote stage must never occupy the single Studio job worker.
        import relay
        pid = projet.manifeste["projet_id"]
        with verrou_jobs:
            if pid in pilotes_relay:
                raise ValueError("Relay est déjà actif.")
            identifiant, stop = uuid4().hex, threading.Event()
            pilotes_relay[pid] = identifiant,stop
            job = jobs[identifiant] = dict(nom="Relay auto "+pid,etat="En cours",phase="rotation")
        def travail():
            try:
                resultat=relay.piloter(projet,job,environnement_run(),racine,stop)
                job.update(resultat=resultat,etat="Terminé")
            except Exception as exc:
                job.update(erreur=str(exc),etat="Erreur")
            finally:
                with verrou_jobs:
                    pilotes_relay.pop(pid,None)
        threading.Thread(target=travail,name="Relay-"+pid,daemon=False).start()
        return {"id":identifiant}

    @app.post("/api/collab/projets/{projet_id}/relay")
    async def collab_relay(projet_id: str, request: Request):
        import relay, tarfile
        projet = _projet_local(request, projet_id)
        try:
            p = await request.json()
            if not isinstance(p, dict):
                raise ValueError("JSON invalide.")
            action = p.get("action")
            if action=="pause":
                with verrou_jobs:
                    if projet_id in pilotes_relay:
                        cle,stop=pilotes_relay[projet_id]
                        stop.set()
                        jobs[cle]["pause"]=True
                return {"ok":True}
            if action=="reprendre":
                with projet._conn() as db:
                    r=relay.lire(db)
                if not r or not r.get("auto") or r["tour"]!=p.get("tour") or (r.get("sortie") and r["tour"]>=r["tours"]):
                    raise ValueError("Aucun programme à reprendre.")
                relay.appareils(r["options"],r["lots"])
                return demarrer_relay(projet)
            if action=="remplacer":
                return relay.remplacer(projet,p.get("tour"),p.get("tid"),p.get("nom"))
            if action=="ouvrir" and p.get("export"):
                from publication_corpus import dossier_export
                p["archive"]=str(dossier_export(fabrique.RACINE,p["export"]))
            if action == "simuler" and projet.manifeste.get("base"):
                return relay.plan(projet.manifeste["base"], p)
            if action == "etat":
                with projet._conn() as db:
                    r = relay.lire(db) or {}
                nom="Relay auto "+projet_id if r.get("auto") else f"Relay {projet_id} · {r.get('tour')}"
                with verrou_jobs:
                    cle=next((k for k,j in reversed(list(jobs.items())) if j["nom"]==nom),None)
                return {"sortie":r.get("sortie"),"job":cle}
            if action == "ouvrir":
                plan=await run_in_threadpool(relay.ouvrir, projet, p)
                if plan.get("auto"):
                    plan.update(demarrer_relay(projet))
                return plan
            if action == "consolider":
                device = p.get("device","cpu")
                if not re.fullmatch(r"cpu|cuda:[0-9]+", str(device)) or type(p.get("tour")) is not int:
                    raise ValueError("Vérifie le tour et le périphérique.")
                return soumettre(f"Relay {projet_id} · {p['tour']}",
                    lambda job: relay.consolider(projet,p["tour"],device,job,environnement_run(),racine))
            raise ValueError("Action Relay inconnue.")
        except (ValueError,OSError,KeyError,tarfile.TarError) as exc:
            raise HTTPException(400,str(exc)) from None

    @app.post("/api/collab/projets/{projet_id}/integrer")
    async def collab_integrer(projet_id: str, request: Request):
        _local(request)
        dossier = next((d for d in _dossiers_projets()
                        if ProjetCollab(d).manifeste["projet_id"] == projet_id), None)
        if dossier is None:
            raise HTTPException(404, "Projet inconnu.")
        try:
            payload = await request.json()
        except ValueError:
            payload = {}
        try:
            return await run_in_threadpool(ProjetCollab(dossier).integrer, lancer_couture=bool(payload.get("lancer_couture")))
        except (ErreurCollab, OSError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post("/api/collab/local/importer")
    async def collab_importer_kit(request: Request):
        _local(request)
        destination = racine_imports / f"kit-{secrets.token_hex(4)}.tar.gz"
        try:
            racine_imports.mkdir(parents=True, exist_ok=True)
            plafond = min(64 * 2**30, shutil.disk_usage(racine_imports).free // 2)
            archive = await _televerser(request, destination, plafond)
            dossier = racine_imports / f"lot-{secrets.token_hex(3)}"
            lot = await run_in_threadpool(importer_kit, archive, dossier)
        except (ErreurCollab, OSError, ValueError, tarfile.TarError, EOFError, KeyError, TypeError, sqlite3.Error) as exc:
            raise HTTPException(400, str(exc)) from None
        finally:
            destination.unlink(missing_ok=True)
        return {"lot": lot, "dossier": str(dossier)}

    def _lot_local(payload):
        dossier = Path(payload.get("dossier") or "").resolve()
        if (len(dossier.parents) < 3 or dossier.parent.name != "lots" or dossier.parents[2] != racine_imports.resolve()
                or not (dossier / "lot.json").is_file()):
            raise HTTPException(404, "Lot importé introuvable. Réimporte le kit.")
        lot = json.loads((dossier / "lot.json").read_text(encoding="utf-8"))
        if dossier.name != lot["tache_id"]:
            raise HTTPException(400, "Dossier de lot incohérent.")
        return dossier, lot

    @app.post("/api/collab/local/demarrer")
    async def collab_demarrer(request: Request):
        from execution_collab import executer_lot
        _local(request)
        payload = await request.json()
        dossier, lot = _lot_local(payload)
        def travail(job):
            return executer_lot(dossier, lot, payload, job, environnement_run())
        try:
            return soumettre(f"Contribution {dossier.parent.parent.name} · {dossier.name}", travail)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/api/collab/local/contribution")
    async def collab_contribuer(request: Request):
        _local(request)
        payload = await request.json()
        dossier, lot = _lot_local(payload)
        suivi = jobs.get(payload.get("job"), {})
        resultat = suivi.get("resultat") or {}
        run = dossier if lot["type"] == "fabrique_corpus" else dossier / "resultat"
        if suivi.get("etat") != "Terminé" or resultat.get("run") != str(run):
            raise HTTPException(409, "Attends la fin du calcul de ce lot avant l’envoi.")
        try:
            archive = await run_in_threadpool(construire_contribution,
                lot, run, str(payload.get("pseudo") or "contributeur"),
                racine_imports / f"contrib_{dossier.parent.parent.name}_{dossier.name}.tar.gz",
                materiel=str(payload.get("materiel") or ""), metriques=payload.get("metriques") or {})
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from None
        retour = {"archive": str(archive)}
        url, jeton = payload.get("url"), payload.get("jeton")
        if url and jeton and url.rstrip("/") == str(request.base_url).rstrip("/"):
            projet = _projet_local(request, lot["projet_id"])
            if not secrets.compare_digest(projet.jeton, jeton):
                raise HTTPException(403, "Invitation invalide.")
            try:
                if not payload.get("cle"):
                    raise ErreurCollab("Clé de réservation requise.")
                await run_in_threadpool(projet.soumettre, archive, tid_attendu=lot["tache_id"], cle=payload["cle"])
            except ErreurCollab as exc:
                raise HTTPException(409, str(exc)) from None
            retour["envoye"] = 200
        elif url and jeton:
            from urllib.parse import urlsplit
            import requests
            dest = urlsplit(url)
            if (dest.scheme not in ("https", "http") or not dest.hostname or dest.username or dest.password
                    or dest.path not in ("", "/") or dest.query or dest.fragment
                    or (dest.scheme == "http" and dest.hostname not in ("127.0.0.1", "localhost", "::1"))):
                raise HTTPException(400, "Utilise un tunnel local ou une adresse HTTPS.")

            def livrer():
                with archive.open("rb") as flux:
                    rep = requests.post(f"{url.rstrip('/')}/api/collab/taches/{lot['tache_id']}/soumettre",
                        data=flux, allow_redirects=False, timeout=(10, 600),
                        headers={"Authorization": f"Bearer {jeton}", "X-Reservation": payload.get("cle") or "",
                                 "Content-Type": "application/gzip"})
                    if rep.status_code != 200 or rep.json().get("statut") != "terminee":
                        raise ValueError(f"Remise non confirmée (HTTP {rep.status_code}).")
                    return rep.status_code
            try:
                retour["envoye"] = await run_in_threadpool(livrer)
            except (OSError, ValueError) as exc:
                retour["erreur"] = str(exc)
        return retour

    @app.get("/api/collab/local/contributions")
    def collab_contributions(request: Request):
        _local(request)
        if not racine_imports.is_dir():
            return []
        return sorted(str(p) for p in racine_imports.glob("contrib_*.tar.gz"))

    @app.get("/api/collab/local/telecharger/{nom}")
    def collab_telecharger(nom: str, request: Request):
        _local(request)
        if "/" in nom or ".." in nom:
            raise HTTPException(400, "Nom de fichier invalide.")
        if not nom.startswith("contrib_") or not nom.endswith(".tar.gz"):
            raise HTTPException(404, "Archive de retour introuvable.")
        archive = racine_imports / nom
        if archive is None or not archive.is_file():
            raise HTTPException(404, "Archive de retour introuvable.")
        return FileResponse(archive, media_type="application/gzip", filename=nom)

    @app.post("/api/hf/fiche")
    def fiche(payload: dict):
        chemin, mode = modele_perm(payload.get("modele"))
        repo_id = payload.get("repo_id") or None
        format_export = payload.get("format", "bf16")
        if format_export == "gguf":
            from export_hf import configuration
            from ollama_local.gguf_syncro import fiche_gguf, verifier_profil_gguf
            config = configuration(metadata(chemin, mode))
            verifier_profil_gguf(config)
            return {"markdown": fiche_gguf(titre_public(repo_id), config["contexte"],payload.get("quantification","F32"))}
        if format_export != "bf16":
            raise ValueError("Choisis un aperçu GGUF ou BF16.")
        return {"markdown": previsualiser_hf(chemin, repo_id)}

    @app.post("/api/hf/space/{action}")
    def demo_space(action: Literal["test", "publish"], c: OptionsSpace):
        from huggingface_hub import HfApi
        from publication_corpus import verifier_depot
        if distant:
            raise ValueError("Publie le Space depuis le Studio local.")
        if index_int4(c.modele):
            raise ValueError("Le Space exige un checkpoint standard et un export BF16.")
        chemin = modele_perm(c.modele)[0]
        for nom in (c.repo_id,c.space_id):
            verifier_depot(nom)
        token = environnement_run().get("HF_TOKEN")
        if action == "publish" and not token:
            raise ValueError("Configure un jeton Hugging Face autorisé en écriture.")
        def travail(j):
            try:
                if action == "test":
                    _, count = preparer_space(chemin,c,j)
                    return dict(tensors=count)
                return publier_space(chemin,c,HfApi(endpoint="https://huggingface.co",token=token),j)
            except Exception as exc:
                code = getattr(getattr(exc,"response",None),"status_code",None)
                if code == 409:
                    raise ValueError("Space existant ou modifié. Vérifie le nom et le mode de publication.") from None
                if code in (401,403,404):
                    raise ValueError("Vérifie le dépôt public du modèle, le Space et les droits du jeton.") from None
                if isinstance(exc, ValueError):
                    raise
                raise ValueError("Échec du Space. Vérifie la connexion et les dépendances.") from None
        return soumettre("Space Gradio",travail,chemin)

    @app.post("/api/hf/publier")
    def publier_sur_hub(c: PublicationModele):
        from huggingface_hub import HfApi
        from publication_corpus import verifier_depot
        from ollama_local.gguf_syncro import preparer_publication_gguf
        verifier_depot(c.repo_id)
        titre_public(c.repo_id)
        token = environnement_run().get("HF_TOKEN")
        if not token:
            raise ValueError("Configure un jeton Hugging Face autorisé en écriture.")
        index = index_int4(c.modele)
        if index and c.format == "bf16":
            raise ValueError("Choisis un export GGUF pour ce checkpoint INT4.")
        chemin = index.parent if index else modele_perm(c.modele)[0]
        dossier = racine.parent / "exports" / ("hub-" + uuid4().hex)
        def travail(j):
            j.update(phase="prepare")
            if c.format == "bf16":
                exporter_hf(chemin, dossier, c.repo_id)
            else:
                preparer_publication_gguf(chemin, dossier, c.repo_id, c.format)
            return publier_modele(HfApi(endpoint="https://huggingface.co", token=token), dossier, c, j)
        return soumettre("Publication Hugging Face", travail, chemin)

    @app.post("/api/hf/export")
    def export(payload: dict):
        chemin, _ = modele_perm(payload.get("modele"))
        dossier = racine.parent / "exports" / f"{chemin.stem}-{uuid4().hex[:6]}"
        def travailler(j):
            j.update(progression="Écriture des poids BF16")
            exporter_hf(chemin, dossier, payload.get("repo_id") or None)
            j.update(progression="Contrôle des fichiers et SHA-256")
            return verifier_export(dossier)
        return soumettre("Export", travailler, chemin)

    @app.post("/api/hf/gguf")
    def exporter_gguf_public(payload: dict):
        from ollama_local.gguf_syncro import preparer_publication_gguf

        identifiant=payload.get("modele") or ""
        index=index_int4(identifiant)
        chemin=index.parent if index else modele_perm(identifiant)[0]
        quantification=payload.get("quantification","F32")
        if quantification not in ("F32","Q8_0"):raise ValueError("Choisis Q8_0 ou F32.")
        dossier = racine.parent / "exports" / f"syncro-gguf-{uuid4().hex}"
        def travailler(j):
            j.update(progression="Conversion du checkpoint en GGUF "+quantification)
            fichiers = preparer_publication_gguf(chemin, dossier, payload.get("repo_id") or None,quantification)
            return dict(dossier=str(dossier), fichiers=fichiers)
        return soumettre("Export GGUF public", travailler, chemin)

    @app.get("/api/jobs/{identifiant}/fichiers/{nom}")
    def telecharger_export(identifiant: str, nom: str):
        from ollama_local.gguf_syncro import FICHIERS_GGUF_PUBLICS

        job = jobs.get(identifiant, {})
        if job.get("nom") != "Export GGUF public" or job.get("etat") != "Terminé" or nom not in FICHIERS_GGUF_PUBLICS:
            raise HTTPException(404, "Fichier d’export introuvable.")
        resultat = job["resultat"]
        fichier = Path(resultat["dossier"]) / nom
        if nom not in resultat["fichiers"] or not fichier.is_file() or fichier.is_symlink():
            raise HTTPException(404, "Fichier d’export introuvable.")
        return FileResponse(fichier, filename=nom)

    return ajouter_api_inference(app, MoteurInference(racine, autre, device_api))


def lancer_studio(dossier, port, script_app, device_api="cpu", distant=False):
    import uvicorn

    torch.set_num_threads(4)
    uvicorn.run(creer_studio(ESSAIS, dossier.resolve(), script_app, device_api, distant), host="127.0.0.1", port=port)

def creer_relais_collab(racine=ESSAIS):
    """Expose only the invitation protocol, including behind a loopback tunnel."""
    app = creer_studio(racine)
    autorisees = {
        ("GET", "/api/collab/projets"),
        ("POST", "/api/collab/projets/{projet_id}/reserver"),
        ("GET", "/api/collab/taches/{tid}/kit"),
        *(("POST", "/api/collab/taches/{tid}/" + action)
          for action in ("battement", "liberer", "soumettre")),
    }
    app.router.routes[:] = [route for route in app.router.routes
                            if any((method, route.path) in autorisees for method in getattr(route, "methods", ()))]
    app.router.redirect_slashes = False

    @app.middleware("http")
    async def invitation(request: Request, call_next):
        from fastapi.responses import JSONResponse
        if request.method != "OPTIONS" and not request.headers.get("authorization", "").startswith("Bearer "):
            return JSONResponse({"detail": "Jeton collaboratif requis."}, status_code=401)
        return await call_next(request)
    return app
