"""Génération de texte avec KV-cache, lecture des métriques et tracé des courbes."""
from datetime import datetime
import json
import re
from functools import lru_cache
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import torch
from tokenizers import Tokenizer

from config import ESSAIS, MODE_GUI, MODES, TITRES
from modeling_syncro import ARRETS_CHAT, construire_modele, generer
from sauvegarde import chemin_checkpoint, etat_eclate, etat_rope, lire_manifest, metadata


def mode_modele(chemin, prefere=MODE_GUI):
    if chemin.is_file():
        if chemin.suffix == ".json":
            return lire_manifest(chemin)["mode"]
        return prefere if chemin.suffix == ".pt" else None
    if chemin.is_dir():
        modes = (prefere, *(mode for mode in MODES if mode != prefere))
        return next((mode for mode in modes if chemin_checkpoint(chemin, mode).is_file()), None)
    return None


def runs_essais(racine=ESSAIS):
    if not racine.is_dir():
        return []
    runs = []
    for chemin in racine.iterdir():
        if not (chemin.is_dir() or chemin.suffix == ".pt"):
            continue
        try:
            mode = mode_modele(chemin)
        except (OSError, KeyError, ValueError):
            continue
        if mode is not None:
            runs.append((chemin, mode))
    return sorted(runs, key=lambda run: chemin_checkpoint(*run).stat().st_mtime_ns, reverse=True)


def fiche_modele(chemin, mode):
    checkpoint = chemin_checkpoint(chemin, mode)
    ckpt = metadata(checkpoint, mode)
    nombre = ckpt.get("params_generation")
    if nombre is None and "state" in ckpt:
        nombre = sum(t.numel() for t in ckpt["state"].values() if isinstance(t, torch.Tensor))
    if nombre is None:
        taille = "paramètres inconnus"
    elif nombre >= 10**9:
        taille = f"~{nombre / 10**9:.2f} Md de paramètres"
    else:
        taille = f"~{nombre / 10**6:.1f} M de paramètres"
    nom = chemin.name
    if not re.match(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}", nom):
        date = datetime.fromtimestamp(checkpoint.stat().st_mtime, ZoneInfo("Europe/Paris"))
        nom = f"{nom} · {date:%Y-%m-%d %H:%M}"
    experts = ckpt.get("experts", 0)
    architecture = f"{ckpt.get('layers', 4)} couches / {ckpt.get('etages', 2)} étages / d{ckpt['width']}"
    architecture += f" / MoE {experts} experts" if experts else " / dense"
    if ckpt.get("vision"):
        architecture += " / vision"
    pas = f"{ckpt.get('step', 0):,}".replace(",", " ")
    return f"{nom} · {architecture} · {taille} · {pas} pas"


def lire_resultats(dossier):
    resultats = {}
    for mode in MODES:
        checkpoint = chemin_checkpoint(dossier, mode)
        if checkpoint.suffix == ".json" and checkpoint.is_file():
            resultats[mode] = metadata(checkpoint, mode)
        elif checkpoint.is_file() and (fiche := dossier / f"{mode}.json").is_file():
            resultats[mode] = json.loads(fiche.read_text())
    return resultats


def tracer_courbes(dossier):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    resultats = lire_resultats(dossier)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    fig.suptitle("Atelier français BPE · Validation", fontsize=15, fontweight="bold")
    for mode, couleur in (("sans", "#5368a6"), ("avec", "#087864")):
        if mode not in resultats:
            continue
        lignes = resultats[mode]["history"]
        xs = [r["octets"] / 1e6 for r in lignes]
        a.plot(xs, [r["validation_bpb"] for r in lignes], color=couleur, label=TITRES[mode])
        b.plot(xs, [r["bloc_a_bpb"] for r in lignes], color=couleur, linestyle="--", label=f"Étage 1 · {TITRES[mode]}")
        b.plot(xs, [r["validation_bpb"] for r in lignes], color=couleur, label=f"Final · {TITRES[mode]}")
    for ax, titre in ((a, "Validation de la tête finale"), (b, "Pertes locales (1er vs dernier étage)")):
        ax.set_title(titre)
        ax.set_xlabel("Texte vu (millions d’octets UTF-8)")
        ax.set_ylabel("Bits par octet")
        ax.grid(axis="y", alpha=0.24)
        if ax.lines:
            ax.legend(frameon=False, fontsize=8)
    fig.savefig(dossier / "loss.png", dpi=180)
    plt.close(fig)


def charger_inference(dossier, nom, device="cpu"):
    device = torch.device(device)
    chemin = chemin_checkpoint(dossier, nom)
    ckpt = metadata(chemin, nom)
    model = construire_modele(ckpt)
    model.pas_evaluation = int(ckpt.get("step", 0))
    if chemin.suffix == ".json":
        with TemporaryDirectory(prefix="syncro-inference-") as tmp:
            model.load_state_dict(etat_eclate(chemin, ckpt, Path(tmp)), assign=True)
    else:
        model.load_state_dict(etat_rope(ckpt), assign=True)
    if ckpt.get("etage_actif", -1) >= 0:
        model.bfloat16()
    from pilotage import installer
    installer(model,ckpt.get("recette_run",{}).get("kernels"),device)
    model.eval()
    tokenizer = Tokenizer.from_str(ckpt["tokenizer"]["json"])
    return model.to(device), tokenizer, device


@lru_cache(maxsize=2)
def charger(dossier, nom, revision):
    return charger_inference(dossier, nom)


def continuer(dossier, nom, prompt, maximum, temperature, seed, image=None, brut=False, *, charge=None, **options):
    if charge is None:
        charge = charger(str(dossier), nom, chemin_checkpoint(dossier, nom).stat().st_mtime_ns)
    model, tokenizer, _ = charge
    return generer(model, tokenizer, prompt, maximum, temperature, seed, image=image, brut=brut, **options)


def repondre_conversation(dossier, mode, message, historique, maximum, temperature, seed, image=None, *, charge=None, **options):
    tours = [f"\n\n{'Human' if tour['role'] == 'user' else 'Assistant'}: {tour['content']}"
             for tour in historique]
    if charge is None:
        charge = charger(str(dossier), mode, chemin_checkpoint(dossier, mode).stat().st_mtime_ns)
    model, tokenizer, _ = charge
    if image is not None:
        from vision import preparer_prompt_image

        if not model.vision:
            raise ValueError("Choisis un checkpoint multimodal pour générer avec une image.")

    def taille_prompt(texte):
        if image is not None:
            texte = preparer_prompt_image(texte)
        return 1 + len(tokenizer.encode(texte, add_special_tokens=image is None).ids)

    prompt = f"\n\nHuman: {message}\n\nAssistant:"
    if taille_prompt(prompt) > model.contexte:
        raise ValueError(f"Le message dépasse le contexte de {model.contexte} jetons.")
    # Ajoute les tours récents, tout en conservant l'historique complet dans la session.
    for i in range(len(tours) - 2, -1, -2):
        candidat = "".join(tours[i:i + 2]) + prompt
        if taille_prompt(candidat) > model.contexte:
            break
        prompt = candidat
    options.setdefault("arrets", ARRETS_CHAT)
    return continuer(dossier, mode, prompt, maximum, temperature, seed, image=image, charge=charge, **options)[len(prompt):].strip()


def choisir_modele(racine):
    runs = []
    for chemin, mode in runs_essais(racine):
        try:
            fiche = fiche_modele(chemin, mode)
        except (OSError, KeyError, ValueError, RuntimeError, EOFError, UnpicklingError) as exc:
            print(f"{chemin.name} · checkpoint illisible ({exc})")
            continue
        runs.append((chemin, mode))
        print(f"  {len(runs)}. {fiche}")
    if not runs:
        print(f"Aucun checkpoint disponible dans {racine}.")
        return None
    while True:
        choix = input("Numéro du modèle (/quit pour annuler) > ").strip()
        if choix == "/quit":
            return None
        try:
            index = int(choix) - 1
        except ValueError:
            index = -1
        if 0 <= index < len(runs):
            return runs[index]
        print("Choisis un numéro de la liste.")


def chat_terminal(run=None, image=None, maximum=800, temperature=.65, seed=123, racine=ESSAIS):
    historique = []
    brut = False
    try:
        if run is None:
            choix = choisir_modele(racine)
        else:
            chemin = Path(run).expanduser()
            if not chemin.exists():
                chemin = racine / chemin
            mode = mode_modele(chemin)
            if mode is None:
                raise ValueError(f"Aucun checkpoint Syncro dans {chemin}.")
            choix = chemin, mode
        if choix is None:
            return

        chemin, mode = choix
        vision = metadata(chemin, mode).get("vision", False) if image is not None else False
        if image is not None and not vision:
            print("Ce modèle est texte. L’image sera utilisée avec un modèle multimodal.")
        print(f"Modèle actif · {chemin.name} ({mode})")
        print("/reset · vider le contexte   /modele · changer de modèle   /brut · complétion   /quit · quitter")
        while True:
            saisie = input("Brut > " if brut else "Human > ")
            commande = saisie.strip()
            if not commande:
                continue
            if commande == "/quit":
                return
            if commande == "/reset":
                historique.clear()
                print("Contexte vidé.")
                continue
            if commande == "/brut":
                brut = not brut
                print("Complétion directe." if brut else "Mode conversationnel.")
                continue
            if commande == "/modele":
                choix = choisir_modele(racine)
                if choix is not None:
                    chemin, mode = choix
                    vision = metadata(chemin, mode).get("vision", False) if image is not None else False
                    charger.cache_clear()
                    historique.clear()
                    print(f"Modèle actif · {chemin.name} ({mode})")
                    if image is not None and not vision:
                        print("Ce modèle est texte. L’image sera utilisée avec un modèle multimodal.")
                continue
            try:
                image_active = image if vision else None
                if brut:
                    reponse = continuer(chemin, mode, saisie, maximum, temperature, seed,
                                        image=image_active, brut=True)[len(saisie):]
                else:
                    reponse = repondre_conversation(chemin, mode, saisie.strip(), historique,
                                                    maximum, temperature, seed, image_active)
                    historique.extend([{"role": "user", "content": saisie.strip()},
                                       {"role": "assistant", "content": reponse}])
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"Génération impossible · {exc}")
                continue
            print(f"\n{chemin.name} · {'Complétion' if brut else 'Assistant'}\n{reponse}\n")
    except (EOFError, KeyboardInterrupt):
        print()
