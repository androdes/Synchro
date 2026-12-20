"""Extraction des patchs SigLIP et préparation du marqueur image."""
from collections import OrderedDict
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
from pickle import UnpicklingError
from tempfile import NamedTemporaryFile
from threading import Lock

import torch
from torch import nn

from config import IMG

ENCODEUR = "google/siglip-base-patch16-224"
REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
NB_PATCHS = (224 // 16) ** 2
DIM_PATCHS = 768
CAPACITE_CACHE = 128
_cache_patchs = OrderedDict()
_verrou_cache = Lock()


def projecteur(dim_vision, width):
    return nn.Sequential(nn.Linear(dim_vision, width), nn.GELU(), nn.Linear(width, width))


@lru_cache(maxsize=2)
def charger_encodeur(device):
    # Le cache est extérieur au LLM : seuls les poids du projecteur sont sauvegardés.
    try:
        from transformers import AutoImageProcessor, SiglipVisionModel
    except ImportError as exc:
        raise RuntimeError("La vision nécessite transformers et Pillow (voir requirements-vision.txt).") from exc
    processeur = AutoImageProcessor.from_pretrained(ENCODEUR, revision=REVISION, backend="pil")
    encodeur = SiglipVisionModel.from_pretrained(ENCODEUR, revision=REVISION)
    return processeur, encodeur.requires_grad_(False).eval().to(device)


def _encoder_images(images, device):
    processeur, encodeur = charger_encodeur(device)
    pixels = processeur(images=images, return_tensors="pt").pixel_values
    return encodeur(pixel_values=pixels.to(device)).last_hidden_state


@lru_cache(maxsize=1)
def _version_cache():
    try:
        return (ENCODEUR, REVISION, "RGB/pil/v1", version("transformers"), version("Pillow"), torch.__version__)
    except PackageNotFoundError as exc:
        raise RuntimeError("La vision nécessite transformers et Pillow (voir requirements-vision.txt).") from exc


def _lire_patchs(chemin):
    try:
        patchs = torch.load(chemin, map_location="cpu", weights_only=True)
    except (OSError, EOFError, RuntimeError, UnpicklingError):
        return None
    if isinstance(patchs, torch.Tensor) and patchs.shape == (NB_PATCHS, DIM_PATCHS) and patchs.is_floating_point():
        return patchs
    return None


def _ecrire_patchs(chemin, patchs):
    # Le fichier final apparaît seulement après une écriture complète.
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=chemin.parent, delete=False) as fichier:
        temporaire = Path(fichier.name)
    try:
        torch.save(patchs, temporaire)
        temporaire.replace(chemin)
    finally:
        temporaire.unlink(missing_ok=True)


@torch.no_grad()
def extraire_patchs(images, device):
    if not images:
        raise ValueError("Le lot visuel doit contenir au moins une image.")
    images = [image.convert("RGB") for image in images]
    dossier = os.environ.get("SYNCRO_CACHE_VISION")
    if dossier == "0":
        return _encoder_images(images, device)

    autocast = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else None
    materiel = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    signature = (_version_cache(), materiel, autocast, torch.get_float32_matmul_precision())
    cles = [sha256(repr((signature, image.size)).encode() + image.tobytes()).hexdigest() for image in images]
    patchs, manquants = {}, {}
    racine = Path(dossier).expanduser() if dossier else None

    for cle, image in zip(cles, images, strict=True):
        if cle in patchs or cle in manquants:
            continue
        with _verrou_cache:
            memorise = _cache_patchs.get(cle)
            if memorise is not None:
                _cache_patchs.move_to_end(cle)
        if memorise is None and racine is not None:
            memorise = _lire_patchs(racine / f"{cle}.pt")
        if memorise is None:
            manquants[cle] = image
        else:
            patchs[cle] = memorise

    if manquants:
        # Un tenseur mis en cache lors d'une validation doit aussi servir au backward.
        with torch.inference_mode(False):
            nouveaux = _encoder_images(list(manquants.values()), device)
            for cle, t in zip(manquants, nouveaux.to("cpu"), strict=True):
                patchs[cle] = t.clone()
        if racine is not None:
            for cle in manquants:
                _ecrire_patchs(racine / f"{cle}.pt", patchs[cle])

    with _verrou_cache:
        for cle, t in patchs.items():
            _cache_patchs[cle] = t
            _cache_patchs.move_to_end(cle)
        while len(_cache_patchs) > CAPACITE_CACHE:
            _cache_patchs.popitem(last=False)
    if len(manquants) == len(cles):
        return nouveaux
    return torch.stack([patchs[cle] for cle in cles]).to(device)


def preparer_prompt_image(prompt):
    """Place un marqueur dans le premier tour humain, puis réserve les patchs."""
    if IMG not in prompt:
        if prompt.startswith("\n\nHuman: "):
            prefixe = "\n\nHuman: "
            prompt = prefixe + IMG + "\n" + prompt[len(prefixe):]
        else:
            prompt = IMG + "\n" + prompt
    bloc = IMG * NB_PATCHS
    nombre = prompt.count(IMG)
    if nombre == 1:
        return prompt.replace(IMG, bloc, 1)
    if nombre == NB_PATCHS and bloc in prompt:
        return prompt
    raise ValueError("Un seul bloc [IMG] est accepté par image.")
