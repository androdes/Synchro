"""Constitution hors ligne du corpus de reprise du modèle B."""

from pathlib import Path
import json, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent / "essais"
OUT = ROOT / ".recits-v1"
PAS = 12818
N = PAS * 16
SOURCES = [
    ("Thomslionel/french_stories", "default", "text", 55, 13205),
    ("rayml/french_gutenberg", "default", "content", 15, 53),
    ("HuggingFaceFW/fineweb-2", "fra_Latn", "text", 20, 157986),
    ("wikimedia/wikipedia", "20231101.fr", "text", 10, 31542),
]


def base():
    (d,) = ROOT.glob("*3edf6")
    return d


def naturel(i):
    from atelier_corpus import empreinte, diagnostic
    from donnees import flux_huggingface
    from tokenizers import Tokenizer
    from config import EOS, UNK, PAD
    from sauvegarde import metadata

    tok = Tokenizer.from_str(metadata(base(), "avec")["tokenizer"]["json"])
    repo, conf, col, pct, skip = SOURCES[i]
    cible = int(N * 1024 * pct / 100) + 2048
    OUT.mkdir(exist_ok=True)
    dest = OUT / f"source{i}.bin"
    if dest.exists() and dest.stat().st_size >= cible * 2:
        return
    total = 0
    vus = set()
    with dest.with_suffix(".tmp").open("wb") as f:
        textes = []

        def vider():
            nonlocal total
            for enc in tok.encode_batch(textes, add_special_tokens=False):
                ids = enc.ids
                if ids and UNK not in ids and PAD not in ids:
                    f.write(np.asarray(ids + [EOS], dtype="<u2").tobytes())
                    total += len(ids) + 1
            textes.clear()

        for row in flux_huggingface(repo, conf, "train", col):
            texte = row["texte"]
            if not texte:
                continue
            cle = empreinte(texte)
            if int(cle[:12], 16) % 10 == 0 or cle in vus:
                continue
            vus.add(cle)
            if len(vus) <= skip:
                continue
            langue, motif = diagnostic(texte)
            if motif or langue not in ("fr", "?"):
                continue
            textes.append(texte)
            if len(textes) >= (2 if i == 1 else 128):
                vider()
                if total >= cible:
                    break
            if len(vus) % 10000 == 0:
                print(repo, len(vus), total, flush=True)
        vider()
    print("fin", repo, total, cible, flush=True)
    dest.with_suffix(".tmp").replace(dest)


NOMS = [
    "French Stories",
    "Gutenberg français",
    "FineWeb français",
    "Wikipédia FR",
    "Scènes contrastées",
]


def fichiers():
    return [OUT / f"source{i}.bin" for i in range(5)]


def figer():
    from experience_gradient import sha, DOSSIER
    from sauvegarde import metadata
    from tokenizers import Tokenizer

    tok = Tokenizer.from_str(metadata(base(), "avec")["tokenizer"]["json"])
    sources = []
    for f, pct in zip(fichiers(), [55, 15, 20, 10, 5]):
        a = np.memmap(f, dtype="<u2", mode="r")
        if len(a) // 1024 < round(N * pct / 100) + 1 or a.max() >= tok.get_vocab_size():
            raise ValueError(f)
        sources.append(sha(f))
    meta = dict(
        base=sha(base() / "avec.pt"),
        tokenizer=hashlib.sha256(tok.to_str().encode()).hexdigest(),
        sources=sources,
        validation=sha(DOSSIER / "validation.pt"),
        pas=PAS,
    )
    (OUT / "manifest.json").write_text(json.dumps(meta))
    print(meta)


def ordre(pct):
    parts = [55, 15, 20 - pct, 10, pct]
    ns = [round(N * v / 100) for v in parts]
    ns[0] += N - sum(ns)
    # Intercaler proportionnellement, sans mélanger les mots d’une fenêtre.
    plan = sorted(((k + 0.5) / n, i, k) for i, n in enumerate(ns) for k in range(n))
    return np.array([(i, k) for _, i, k in plan], dtype=np.int32), parts


def lots(args, arret, debut, avec_etat):
    import torch
    from config import EOS, BOS

    sources = [np.memmap(f, dtype="<u2", mode="r") for f in fichiers()]
    plan, parts = ordre(args.recits)
    comptes = np.bincount(plan[:debut, 0], minlength=5)
    fins = np.array(
        [np.count_nonzero(s[: k * 1024] == EOS) for s, k in zip(sources, comptes)]
    )
    for i in range(debut, N, args.batch_size):
        if arret.is_set():
            return
        bloc = plan[i : i + args.batch_size]
        t = np.empty((len(bloc), 1025), dtype=np.int64)
        for ligne, (src, k) in zip(t, bloc):
            pos = int(k) * 1024
            s = sources[src]
            ligne[0] = s[pos - 1] if pos else BOS
            ligne[1:] = s[pos : pos + 1024]
            comptes[src] += 1
            fins[src] += np.count_nonzero(ligne[1:] == EOS)
        table = torch.from_numpy(t)
        lot = (
            table[:, :-1],
            table[:, 1:],
            int(args.octets_recits[t[:, 1:]].sum()),
            len(t) * 1024,
        )
        stats = dict(
            sources=NOMS,
            tokens=(comptes * 1024).tolist(),
            documents=fins.tolist(),
            separateurs=int(fins.sum()),
            places=int(comptes.sum()) * 1024,
            cibles=[p / 100 for p in parts],
            unite="tokens",
            etage=-1,
            recits=True,
            relectures=[0] * 5,
            langues={},
            rejets={},
        )
        yield (*lot, None, dict(corpus=stats)) if avec_etat else lot


def charger(args, bpe):
    import torch
    from experience_gradient import sha, DOSSIER
    from donnees import indices_validation
    from flux_donnees import FluxHF
    from sauvegarde import metadata, chemin_checkpoint, ecrire_atomique
    from atelier_corpus import cache_atelier

    if not (OUT / "manifest.json").exists():
        raise ValueError("Corpus narratif absent sur cette machine.")
    meta = json.loads((OUT / "manifest.json").read_text())
    if (
        not args.resume
        or args.profondeur != 0
        or args.batch_size != 16
        or args.context != 1024
        or args.experience
        or args.etage_actif != -1
        or not args.atelier_corpus
        or args.recits not in (0, 2, 5)
        or args.stockage != "standard"
        or args.auxiliaire
        or args.collectif
        or args.cycle_etages
        or args.objectif_tokens
        or args.modes != ["avec"]
    ):
        raise ValueError(
            "Réapplique le profil Récits B · reprise globale, batch 16 et contexte 1 024, sans arbitre."
        )
    if (
        hashlib.sha256(bpe.to_str().encode()).hexdigest() != meta["tokenizer"]
        or any(sha(f) != h for f, h in zip(fichiers(), meta["sources"]))
        or sha(DOSSIER / "validation.pt") != meta["validation"]
    ):
        raise ValueError("Corpus, validation ou tokenizer modifié.")
    args.empreinte_experience = hashlib.sha256(
        (json.dumps(meta, sort_keys=True) + str(args.recits)).encode()
    ).hexdigest()
    depart = 0
    if sha(chemin_checkpoint(args.resume, "avec")) != meta["base"]:
        ckpt = metadata(args.resume, "avec")
        flux = ckpt.get("progression_flux", {})
        depart = ckpt["step"] - 20143
        if not (
            0 < depart < PAS
            and flux.get("fenetres") == depart * 16
            and flux.get("corpus", {}).get("fige") == args.empreinte_experience
        ):
            raise ValueError(
                "Sélectionne B au pas 20 143 ou une reprise narrative avec la même proportion de scènes."
            )
    if args.steps > PAS - depart:
        raise ValueError("Le budget dépasse les lots narratifs disponibles.")
    args.octets_recits = np.array(
        [len(bpe.id_to_token(i)) if i >= 4 else 0 for i in range(bpe.get_vocab_size())],
        dtype=np.int32,
    )
    args.tokenizer_recits = bpe
    print(
        f"Récits B · {args.recits} % de scènes construites · reprise au lot {depart} · empreinte {args.empreinte_experience}",
        flush=True,
    )
    val = torch.load(DOSSIER / "validation.pt", map_location="cpu", weights_only=True)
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
    return (
        ((FluxHF(args, bpe), None, None), val),
        bpe.get_vocab_size(),
        {"type": "bpe", "json": bpe.to_str()},
        None,
        indices_validation(len(val[1]), 16),
    )


if __name__ == "__main__":
    for i in range(4):
        naturel(i)
    if not fichiers()[4].exists():
        from recits_synthetiques import construire

        construire()
    figer()
