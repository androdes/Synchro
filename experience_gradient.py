"""Corpus commun aux trois reprises du 60 M. Aucun lancement d'entraînement."""

from pathlib import Path
import hashlib, json, threading
from types import SimpleNamespace
import torch

DOSSIER = Path(__file__).resolve().parent / "essais" / ".gradient-v1"
RECETTE = "Thomslionel/french_stories:default:text=37, btecsec/tinystories-fr:default:text=2.9, Thomslionel/burkina_stories:default:Histoire=0.1, rayml/french_gutenberg:default:content=15, HuggingFaceFW/fineweb-2:fra_Latn:text=30, wikimedia/wikipedia:20231101.fr:text=15"
PAS = 1832


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def preparer():
    from tokenizers import Tokenizer
    from atelier_corpus import Lecture

    (base,) = DOSSIER.parent.glob("*0788c")
    bpe = Tokenizer.from_file(str(base / "tokenizer_bpe.json"))
    args = SimpleNamespace(
        hf_dataset=RECETTE,
        hf_config=None,
        text_field="text",
        hf_split="train",
        seed=19,
        atelier_corpus=dict(
            packing=True,
            recycler=True,
            unite="tokens",
            dedup=True,
            langue="toutes",
            qualite=False,
        ),
    )
    DOSSIER.mkdir(exist_ok=True)
    if (DOSSIER / "manifest.json").exists():
        raise ValueError("Corpus déjà figé.")
    meta = dict(
        base=sha(base / "avec.pt"),
        recette=RECETTE,
        tokenizer=hashlib.sha256(bpe.to_str().encode()).hexdigest(),
    )
    for nom, n in [("train", PAS * 16), ("validation", 128)]:
        lecture = Lecture(args, bpe, threading.Event(), validation=nom == "validation")
        t = torch.empty(n, 1025, dtype=torch.int32)
        octets = []
        for i in range(n):
            ids, o, _ = lecture.ligne(1024)
            t[i] = torch.tensor(ids, dtype=torch.int32)
            octets.append(o)
            if i % 1024 == 0:
                print(nom, i, flush=True)
        fichier = DOSSIER / (nom + ".pt")
        torch.save((t, torch.full((n,), 1024), torch.tensor(octets)), fichier)
        meta[nom] = dict(sha=sha(fichier), stats=lecture.stats)
    (DOSSIER / "manifest.json").write_text(json.dumps(meta))
    print(meta)


def charger(args, bpe):
    from donnees import indices_validation
    from flux_donnees import FluxHF
    from sauvegarde import chemin_checkpoint

    if not (DOSSIER / "manifest.json").exists():
        raise ValueError(
            "Corpus commun absent. Copie le dossier essais/.gradient-v1 de la machine d’origine."
        )
    meta = json.loads((DOSSIER / "manifest.json").read_text())
    if (
        not args.atelier_corpus
        or not args.atelier_corpus.get("packing")
        or args.atelier_corpus.get("etages")
    ):
        raise ValueError(
            "Le protocole figé exige les fenêtres pleines et un mélange commun."
        )
    if (
        not args.resume
        or hashlib.sha256(bpe.to_str().encode()).hexdigest() != meta["tokenizer"]
    ):
        raise ValueError(
            "Le checkpoint ou son vocabulaire diffère du 60 M du pas 18 311."
        )
    args.depart_experience = 0
    args.temps_experience = 0.0
    if sha(chemin_checkpoint(args.resume, "avec")) != meta["base"]:
        from sauvegarde import metadata

        ckpt = metadata(args.resume, "avec")
        g = (ckpt.get("history") or [{}])[-1].get("gradient", {})
        pas = ckpt["step"] - 18311
        flux = ckpt.get("progression_flux") or {}
        if not (
            0 < pas < PAS
            and g.get("pas") == pas
            and g.get("experience") == args.experience
            and g.get("base") == meta["base"]
            and g.get("sha") == meta["train"]["sha"]
            and g.get("validation") == meta["validation"]["sha"]
            and flux.get("fenetres") == pas * 16
            and flux.get("corpus", {}).get("fige") == g["sha"]
        ):
            raise ValueError(
                "Choisis 0788c ou une sauvegarde intermédiaire de cette même expérience."
            )
        args.depart_experience = pas
        args.temps_experience = g["secondes"]
    args.base_experience = meta["base"]
    if (
        (args.batch_size, args.context, args.steps, args.seed, args.profondeur)
        != (
            16,
            1024,
            PAS - args.depart_experience,
            19,
            dict(A=1, B=0, C=2)[args.experience],
        )
        or args.collectif
        or args.auxiliaire
        or args.rotation
        or args.refresh != 10
        or args.hf_dataset != meta["recette"]
        or not args.lr_auto
        or args.report != 250
        or not args.gradient_checkpointing
        or args.controleur_auto
        or args.objectif_tokens
        or args.moteur != "adamw"
        or args.adam8bit
        or args.compile
        or args.offload
        or args.worker
        or args.etage_actif != -1
        or args.cycle_etages
        or args.modes != ["avec"]
    ):
        raise ValueError(
            "Le protocole A/B/C a changé. Réapplique le profil ou quitte la comparaison."
        )

    def lire(nom, n):
        fichier = DOSSIER / (nom + ".pt")
        if sha(fichier) != meta[nom]["sha"]:
            raise ValueError("Corpus figé modifié · " + nom)
        data = torch.load(fichier, weights_only=True, map_location="cpu")
        if data[0].shape != (n, 1025):
            raise ValueError("Dimensions incorrectes du corpus figé.")
        return data

    flux = FluxHF(args, bpe)
    flux.fige = lire("train", PAS * 16)
    val = lire("validation", 128)
    from atelier_corpus import cache_atelier
    from sauvegarde import ecrire_atomique

    nom = cache_atelier(
        args.hf_dataset,
        args.hf_config,
        args.hf_split,
        args.text_field,
        args.hf_rows,
        args.seed,
        args.context,
        bpe,
        args.atelier_corpus,
    )
    ecrire_atomique(args.out / nom, val)
    args.empreinte_experience = meta["train"]["sha"]
    args.validation_experience = meta["validation"]["sha"]
    print(
        "Expérience",
        args.experience,
        "· lots figés SHA-256",
        args.empreinte_experience,
        flush=True,
    )
    return (
        ((flux, None, None), val),
        bpe.get_vocab_size(),
        {"type": "bpe", "json": bpe.to_str()},
        None,
        indices_validation(len(val[1]), 16),
    )


if __name__ == "__main__":
    preparer()
