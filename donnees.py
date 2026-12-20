"""Chargement de corpus, tokenisation BPE et préparation mémoire légère."""
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby, islice
from pathlib import Path

import torch
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from config import CHAMPS_LARGEURS
from config import BOS, EOS, IMG, PAD, UNK, CHAMPS_REPARTITION, champs_repartition, repartition_etages
from sauvegarde import chemin_checkpoint, etat_rope, extraire_etage0, metadata, metadata_finetune, profil_extension_etages, recette_run

def morceaux(texte, contexte):
    return [texte[start:start + contexte] for start in range(0, len(texte) - contexte + 1, contexte)]

def fenetres_encodees(fenetres, bpe, contexte, filtrer_unk=True):
    source = iter(fenetres)
    idx = 0
    while paquet := list(islice(source, 2048)):
        for texte, enc in zip(paquet, bpe.encode_batch(paquet), strict=True):
            ids = enc.ids
            if ids and len(ids) <= contexte and UNK not in ids:
                yield ids, len(texte.encode("utf-8"))
                idx += 1
            elif not filtrer_unk:
                raise ValueError(f"Fraction non représentable sans perte à l'index {idx}")


def encoder_corpus(fenetres, bpe, contexte, filtrer_unk=True):
    n = len(fenetres)
    lignes = torch.full((n, contexte + 1), PAD, dtype=torch.int32)
    lignes[:, 0] = BOS
    tailles = torch.empty(n, dtype=torch.long)
    octets = torch.empty(n, dtype=torch.long)
    idx = 0
    for ids, octet in fenetres_encodees(fenetres, bpe, contexte, filtrer_unk):
        lignes[idx, 1:len(ids) + 1] = torch.tensor(ids, dtype=torch.int32)
        tailles[idx] = len(ids)
        octets[idx] = octet
        idx += 1
    return lignes[:idx], tailles[:idx], octets[:idx]


def construire_lot(table, indices, largeur):
    if isinstance(table, CorpusSupervise):
        largeur = min(largeur, table.tokens.size(1) - 1)
        return table.tokens[indices, :largeur].long(), table.cibles[indices, 1:largeur + 1].long()
    seqs = table[indices, :largeur + 1].long()
    return seqs[:, :-1], seqs[:, 1:]

def plan(tailles, indices, device, contexte):
    maximums = (tailles[indices].amax(dim=1) if isinstance(indices, torch.Tensor)
                else torch.stack([tailles[lot].max() for lot in indices]))
    largeurs = (((maximums + 7) // 8) * 8).clamp_max(contexte).tolist()
    return [(lot.to(device), largeur) for lot, largeur in zip(indices, largeurs, strict=True)]


def indices_validation(nombre, batch_size):
    echantillon = torch.linspace(0, nombre - 1, min(nombre, 16 * batch_size), dtype=torch.float64).long()
    return echantillon.split(batch_size)

def documents(chemin, champ):
    if chemin.stat().st_size >= 256 * 1024**2:
        raise ValueError("Fichier trop grand pour la lecture intégrale. Pour le pré-entraînement, utilise un dossier train.txt et validation.txt en flux.")
    if chemin.suffix.lower() == ".txt":
        return [chemin.read_text(encoding="utf-8-sig")]
    if chemin.suffix.lower() != ".jsonl":
        raise ValueError(f"{chemin.name} : fichier .txt ou .jsonl attendu.")
    textes = []
    with chemin.open(encoding="utf-8-sig") as fichier:
        for i, ligne in enumerate(fichier, 1):
            if not ligne.strip():
                continue
            try:
                enregistrement = json.loads(ligne)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{chemin.name}, ligne {i} : JSON invalide.") from exc
            texte = enregistrement.get(champ) if isinstance(enregistrement, dict) else None
            if isinstance(texte, list):
                texte = texte_conversation(texte)
            if not isinstance(texte, str):
                raise ValueError(f"{chemin.name}, ligne {i} : champ texte « {champ} » absent.")
            if texte.strip():
                textes.append(texte)
    return textes

def sources_huggingface(spec, config=None, colonne="text"):
    from huggingface_hub.utils import validate_repo_id

    morceaux = spec.split(",")
    pondere = len(morceaux) > 1 or "=" in spec
    sources = []
    for morceau in morceaux:
        partie, sep, poids = morceau.strip().partition("=")
        champs = [champ.strip() for champ in partie.split(":")]
        if len(champs) > 3 or (len(champs) > 1 and not pondere) or (pondere and not sep):
            raise ValueError("Format attendu : dataset[:config[:colonne]]=poids, …")
        identifiant, nom, champ = (champs + [None] * 2)[:3]
        validate_repo_id(identifiant)
        try:
            poids = float(poids) if pondere else 1.0
        except ValueError as exc:
            raise ValueError(f"{identifiant} : poids Hugging Face invalide.") from exc
        if not math.isfinite(poids) or poids <= 0:
            raise ValueError(f"{identifiant} : le poids doit être fini et strictement positif.")
        sources.append((identifiant, nom or config or None, champ or colonne or "text", poids))
    return sources


def texte_huggingface(ligne, colonne):
    if colonne == "correction":
        avant, apres = ligne.get("old_contents"), ligne.get("new_contents")
        if not avant or not apres or avant==apres:
            return ""
        return f"Change: {ligne.get('subject','')}\nBefore:\n{avant}\nAfter:\n{apres}"
    if colonne == "code+tests":
        return "\n".join([ligne["text"],ligne["code"],*ligne["test_list"]])
    if colonne == "question+choices":
        choix=ligne["choices"]
        if ligne.get("answerKey") not in choix["label"]:
            return ""
        return ligne["question"]+"\n"+choix["text"][choix["label"].index(ligne["answerKey"])]
    valeur = ligne.get(colonne)
    if colonne in ("question+answer", "problem+generated_solution"):
        question, solution = colonne.split("+")
        champs = [ligne.get(c) for c in (question, solution)]
        if all(isinstance(champ, str) and champ.strip() for champ in champs):
            return f"Problem: {champs[0].strip()}\n\nSolution: {champs[1].strip()}"
        if question in ligne and solution in ligne:
            return ""
        raise ValueError(f"Colonnes de raisonnement attendues : {question}, {solution}.")
    if isinstance(valeur, list):
        return texte_conversation(valeur)
    for question, reponse in (("problem", "solution"), ("instruction", "output")):
        if all(isinstance(ligne.get(c), str) and ligne[c].strip() for c in (question, reponse)):
            demande = ligne[question]
            if question == "instruction" and isinstance(ligne.get("input"), str) and ligne["input"].strip():
                demande += "\n\n" + ligne["input"]
            return texte_conversation([{"role": "user", "content": demande},
                                       {"role": "assistant", "content": ligne[reponse]}])
    if colonne not in ligne:
        raise ValueError(f"Colonne « {colonne} » introuvable. Colonnes : {', '.join(ligne)}.")
    return texte_conversation(valeur)


def conversations_oasst(config, split):
    """Reconstruit une branche par arbre contigu dans le corpus OASST1."""
    from datasets import load_dataset

    flux = load_dataset("OpenAssistant/oasst1", name=config, split=split, streaming=True)
    for _, groupe in groupby(flux, key=lambda ligne: ligne["message_tree_id"]):
        messages = {m["message_id"]: m for m in groupe if m["lang"] == "fr" and not m.get("deleted")}
        meilleure = []
        for message in messages.values():
            if message["role"] != "assistant":
                continue
            branche, visites = [], set()
            while message is not None and message["message_id"] not in visites:
                branche.append({"role": message["role"], "content": message["text"]})
                visites.add(message["message_id"])
                parent = message["parent_id"]
                if parent is None:
                    if message["role"] == "prompter" and len(branche) > len(meilleure):
                        meilleure = branche[::-1]
                    break
                message = messages.get(parent)
        if meilleure:
            yield {"texte": texte_conversation(meilleure)}


@lru_cache(maxsize=12)
def flux_huggingface(dataset, config, split, colonne):
    from datasets import Features, IterableDataset, Value, load_dataset

    schema = Features({"texte": Value("string")})
    if dataset == "bigcode/commitpackft" and colonne=="correction":
        if config not in ("python","rust") or split!="train":
            raise ValueError("Corrections CommitPackFT · choisis python ou rust et le split train.")
        fichier=f"hf://datasets/{dataset}/data/{config}/data.jsonl"
        flux=load_dataset("text",data_files={"train":fichier},split="train",streaming=True)
        return flux.map(lambda row: {"texte": texte_huggingface(json.loads(row["text"]),colonne)},
                        remove_columns=["text"],features=schema)
    if dataset == "bigcode/the-stack-smol-xl":
        if not config or not re.fullmatch(r"[a-z0-9+-]+",config) or split!="train" or colonne!="content":
            raise ValueError("The Stack Smol XL demande un langage, le split train et le champ content.")
        # Chaque langage est un fichier JSONL indépendant. Le schéma des métadonnées varie.
        fichier=f"hf://datasets/{dataset}/data/{config}/data.json"
        flux=load_dataset("text", data_files={"train":fichier},split="train",streaming=True)
        return flux.map(lambda row: {"texte": json.loads(row["text"])["content"]},
                        remove_columns=["text"],features=schema)
    if dataset == "OpenAssistant/oasst1" and colonne == "conversations":
        return IterableDataset.from_generator(conversations_oasst, gen_kwargs={"config": config, "split": split},
                                              features=schema)
    if dataset == "codeparrot/github-code-clean" and config in (None, "all-all", "Python-all") and split == "train":
        # Filtre le véritable corpus Parquet, sans exécuter son ancien script de dataset.
        filtres = [("language", "=", "Python")] if config == "Python-all" else None
        flux = load_dataset("parquet", data_files="hf://datasets/codeparrot/github-code-clean/data/train-*.parquet",
                            split="train", streaming=True, filters=filtres)
    else:
        flux = load_dataset(dataset, name=config, split=split, streaming=True)
    return flux.map(lambda ligne: {"texte": texte_huggingface(ligne, colonne)},
                    remove_columns=flux.column_names).select_columns(["texte"]).cast(schema)


def construire_flux_huggingface(dataset, config, split, colonne, seed=19, validation=None, *, provenance=False):
    from datasets import interleave_datasets

    sources = sources_huggingface(dataset, config, colonne)
    flux = []
    for identifiant, nom, champ, _ in sources:
        print(f"Hugging Face · {identifiant} · {nom or 'configuration par défaut'} · {split}.{champ}", flush=True)
        courant = flux_huggingface(identifiant, nom, split, champ).filter(lambda ligne: bool(ligne["texte"]))
        if validation is not None:
            courant = courant.filter(lambda _, i: (i % 10 == 0) == validation, with_indices=True)
        if provenance:
            from datasets import Features, Value
            schema = Features({"texte": Value("string"), "source": Value("string")})
            libelle = identifiant + (f" · {nom}" if nom else "") + f" · {champ}"
            courant = courant.map(lambda ligne, source=libelle: {"source": source}, features=schema)
        flux.append(courant)
    if len(flux) > 1:
        maximum = max(source[-1] for source in sources)
        poids = [source[-1] / maximum for source in sources]
        total = sum(poids)
        probabilites = [p / total for p in poids]
        if not all(probabilites):
            raise ValueError("Écart trop grand entre les poids Hugging Face.")
        courant = interleave_datasets(flux, probabilities=probabilites, seed=seed, stopping_strategy="all_exhausted")
    else:
        courant = flux[0]
    return courant


def iterer_huggingface(dataset, config, split, colonne, lignes, seed=19, validation=None):
    courant = construire_flux_huggingface(dataset, config, split, colonne, seed, validation)
    for i, ligne in enumerate(islice(courant, lignes)):
        yield i, ligne["texte"]


def texte_conversation(valeur):
    if isinstance(valeur, str):
        return valeur if valeur.strip() else ""
    if not isinstance(valeur, list):
        return ""
    tours = []
    for tour in valeur:
        if not isinstance(tour, dict):
            continue
        role = str(tour.get("from") or tour.get("role") or "").lower()
        msg = tour.get("value") or tour.get("content")
        if isinstance(msg, str) and msg.strip() and role in ("human", "user", "prompter", "assistant", "gpt", "bot", "system"):
            prefixe = "Human" if role in ("human", "user", "prompter") else "System" if role == "system" else "Assistant"
            tours.append(f"\n\n{prefixe}: {msg}")
    texte = "".join(tours)
    return texte + "[EOS]" if texte and not texte.endswith("[EOS]") else texte


def ouvrir_huggingface(dataset, config, split, colonne, lignes, seed=19):
    textes = [texte for _, texte in iterer_huggingface(dataset, config, split, colonne, lignes, seed)]
    print(f"Hugging Face : {len(textes):,} textes chargés.", flush=True)
    return textes


ROLE_SFT = re.compile(r"(?:\A|\n\n)(Human|Assistant|System):")


def est_conversation(texte):
    tours = ROLE_SFT.finditer(texte.strip())
    premier = next(tours, None)
    if premier is None or premier.start() != 0 or premier[1] not in ("Human", "System"):
        return False
    humain = premier[1] == "Human"
    for tour in tours:
        humain |= tour[1] == "Human"
        if humain and tour[1] == "Assistant":
            return True
    return False


def exemples_sft(texte):
    for exemple in texte.split("[EOS]"):
        exemple = exemple.strip()
        if exemple:
            yield exemple


def encoder_echange(exemple, bpe, contexte):
    """Conserve le prompt entier. Seule la fin d’une réponse peut être tronquée."""
    tours = list(ROLE_SFT.finditer(exemple))
    if not tours or tours[0].start() != 0 or tours[0][1] not in ("Human", "System"):
        return None
    ids, cibles = [], []
    prompt = ""
    a_un_humain = False
    octets = 0
    tronque = False
    for i, tour in enumerate(tours):
        role = tour[1]
        contenu = exemple[tour.end():tours[i+1].start() if i+1 < len(tours) else len(exemple)]
        en_tete = f"\n\n{role}:"
        if role != "Assistant":
            a_un_humain |= role == "Human" and bool(contenu.strip())
            prompt += en_tete + contenu
            continue
        if not a_un_humain or not contenu.strip():
            return None
        entree, reponse = bpe.encode_batch([prompt+en_tete, contenu], add_special_tokens=False)
        places = contexte - len(ids) - len(entree.ids) - 1
        if places < 1:
            tronque = True
            break
        if any(t in (PAD, BOS, UNK, EOS) for t in entree.ids + reponse.ids):
            return None
        retenus = reponse.ids[:places]
        if not retenus:
            return None
        tronque = len(retenus) != len(reponse.ids)
        # Ne jamais apprendre [EOS] au milieu d’une réflexion ou avant sa réponse.
        if "<think>" in contenu and (tronque or not contenu.partition("</think>")[2].strip()):
            return None
        texte_retenu = bpe.decode(retenus) if tronque else contenu
        if not texte_retenu.strip():
            break
        ids.extend(entree.ids)
        cibles.extend([PAD] * len(entree.ids))
        ids.extend([*retenus, EOS])
        cibles.extend([*retenus, EOS])
        octets += len(texte_retenu.encode("utf-8"))
        prompt = ""
        a_un_humain = False
        if tronque:
            break
    return (ids, cibles, octets, tronque) if octets else None


def fenetres_sft(exemples, bpe, contexte, bilan):
    ids, cibles, octets = [BOS], [PAD], 0
    for exemple in exemples:
        echange = encoder_echange(exemple, bpe, contexte)
        if echange is None:
            bilan["ignorees"] += 1
            continue
        x, y, taille, tronque = echange
        if len(ids) + len(x) > contexte+1:
            yield ids, cibles, octets
            ids, cibles, octets = [BOS], [PAD], 0
        ids.extend(x)
        cibles.extend(y)
        octets += taille
        bilan["exemples"] += 1
        bilan["tronques"] += int(tronque)
    if octets:
        yield ids, cibles, octets


def bilan_sft_vide():
    return dict(exemples=0, ignorees=0, tronques=0)


def encoder_sft(exemples, bpe, contexte):
    ids, cibles, tailles, octets = [], [], [], []
    bilan = bilan_sft_vide()
    for x, y, n in fenetres_sft(exemples, bpe, contexte, bilan):
        ids.append(torch.tensor(x, dtype=torch.int32))
        cibles.append(torch.tensor(y, dtype=torch.int32))
        tailles.append(len(x)-1)
        octets.append(n)
    pad = torch.nn.utils.rnn.pad_sequence
    if ids:
        table = CorpusSupervise(pad(ids, batch_first=True, padding_value=PAD),
                                pad(cibles, batch_first=True, padding_value=PAD))
    else:
        vide = torch.empty((0, contexte+1), dtype=torch.int32)
        table = CorpusSupervise(vide, vide)
    return (table, torch.tensor(tailles, dtype=torch.long), torch.tensor(octets, dtype=torch.long)), bilan


def separer_corpus(textes, conversations=False):
    if conversations and textes and est_conversation(textes[0]):
        exemples = [e+"[EOS]" for texte in textes for e in exemples_sft(texte)]
        if len(exemples) < 2:
            raise ValueError("Le SFT nécessite au moins deux exemples ou une validation séparée.")
        seuil = max(1, int(0.9*len(exemples)))
        return "\n\n".join(exemples[:seuil]), "\n\n".join(exemples[seuil:])

    if len(textes) >= 2:
        seuil = max(1, int(0.9 * len(textes)))
        return "\n\n".join(textes[:seuil]), "\n\n".join(textes[seuil:])
    texte = textes[0] if textes else ""
    seuil = int(0.9 * len(texte))
    return texte[:seuil], texte[seuil:]

def gros_dossier(args):
    return (not args.hf_dataset and getattr(args, "train_file", None) is None
            and getattr(args, "data", None) and
            sum((Path(args.data) / f"{nom}.txt").stat().st_size
                for nom in ("train", "validation")) >= 256 * 1024**2)


def charger_corpus(args):
    if gros_dossier(args):
        raise ValueError("Ce corpus nécessite une lecture en flux. Active l’atelier de pré-entraînement ou utilise des lots plus petits.")

    conversations = getattr(args, "sft", None) is not False and (
        getattr(args, "sft", None) or getattr(args, "finetune", None) or getattr(args, "resume_sft", False))
    if args.hf_dataset:
        textes = ouvrir_huggingface(args.hf_dataset, args.hf_config, args.hf_split, args.text_field, args.hf_rows, args.seed)
        train, val = separer_corpus(textes, conversations)
        textes.clear()
        dossier_corpus = args.out / "corpus"
        dossier_corpus.mkdir(exist_ok=True)
        for nom, texte in (("train", train), ("validation", val)):
            (dossier_corpus / f"{nom}.txt").write_text(texte, encoding="utf-8")
        return train, val
    if args.train_file is None:
        return tuple((args.data / f"{split}.txt").read_text(encoding="utf-8") for split in ("train", "validation"))
    train = documents(args.train_file, args.text_field)
    if args.val_file is not None:
        return "\n\n".join(train), "\n\n".join(documents(args.val_file, args.text_field))
    return separer_corpus(train, conversations)

def mesurer_corpus_sft(data, train_file, val_file, text_field, contexte, tokenizer):
    """Compte les fenêtres retenues avec les mêmes bornes et le même BPE que le run."""
    if data:
        if not (data / "validation.txt").is_file():
            raise ValueError("Le dossier doit contenir train.txt et validation.txt.")
        if (data / "train.txt").stat().st_size >= 256 * 1024**2:
            raise ValueError("Mesure SFT en mémoire indisponible pour ce volume. Utilise un échantillon.")
        train = (data / "train.txt").read_text(encoding="utf-8")
    else:
        if train_file.stat().st_size >= 256 * 1024**2:
            raise ValueError("Mesure SFT en mémoire indisponible pour ce volume. Utilise un échantillon.")
        textes = documents(train_file, text_field)
        if val_file is not None:
            if not val_file.is_file():
                raise ValueError("Le fichier de validation est introuvable.")
            train = "\n\n".join(textes)
        else:
            train, _ = separer_corpus(textes, conversations=True)
    bpe = Tokenizer.from_str(tokenizer["json"])
    verifier_bpe(bpe)
    valides = tokens = 0
    if est_conversation(train):
        bilan = bilan_sft_vide()
        bilan["tokens_supervises"] = 0
        for ids, cibles, _ in fenetres_sft(exemples_sft(train), bpe, contexte, bilan):
            bilan["tokens_supervises"] += len(cibles) - cibles.count(PAD)
            valides += 1
            tokens += len(ids)-1
    else:
        fenetres = morceaux(train, contexte)
        for ids, _ in fenetres_encodees(fenetres, bpe, contexte):
            valides += 1
            tokens += len(ids)
        bilan = dict(ignorees=len(fenetres)-valides)
    if not valides:
        raise ValueError("Aucune fenêtre d’entraînement encodable avec ce tokenizer et ce contexte.")
    if data and (data / "selection.json").is_file():
        try:
            selection = json.loads((data / "selection.json").read_text(encoding="utf-8"))
            if isinstance(selection, dict) and isinstance(selection.get("profil"), str):
                bilan["profil"] = selection["profil"]
        except (OSError, ValueError):
            pass
    return dict(fenetres=valides, tokens=tokens, contexte=contexte, **bilan)


def apprendre_bpe(train, dossier, vocab_size=512, vision=False, octets=False):
    alphabet = pre_tokenizers.ByteLevel.alphabet() if octets else sorted({caractere for texte in train for caractere in texte})
    echantillon = train if octets else train[:25000]
    speciaux = [AddedToken(t, special=True) for t in ("[PAD]", "[BOS]", "[UNK]", "[EOS]")]
    if vision:
        speciaux.append(AddedToken(IMG, special=True))
    vocab_cible = max(int(vocab_size), len(alphabet) + len(speciaux))
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(
        Regex(r" ?\p{L}+| ?\p{N}+|[^\s\p{L}\p{N}]+|\s+"), behavior="isolated"
    )
    tokenizer.decoder = decoders.Fuse()
    if octets:
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(echantillon, trainers.BpeTrainer(
        vocab_size=vocab_cible, special_tokens=speciaux,
        initial_alphabet=alphabet, show_progress=False,
    ))
    tokenizer.save(str(dossier / "tokenizer_bpe.json"))
    return tokenizer

@dataclass
class CorpusSupervise:
    tokens: torch.Tensor
    cibles: torch.Tensor

    @property
    def device(self):
        return self.tokens.device


@dataclass
class CorpusImages(CorpusSupervise):
    images: list


def images_lot(table, indices):
    if not isinstance(table, CorpusImages):
        return None
    from PIL import Image
    images = []
    for i in indices.tolist():
        image = table.images[i]
        if isinstance(image, Path):
            with Image.open(image) as fichier:
                image = fichier.convert("RGB")
        images.append(image)
    return images


def lire_images(lignes, champ, racine=None):
    from PIL import Image
    from vision import preparer_prompt_image

    exemples = []
    for ligne in lignes:
        texte = texte_conversation(ligne.get(champ))
        if not texte:
            raise ValueError(f"Champ texte multimodal « {champ} » vide ou absent.")
        image = ligne.get("image")
        if racine is not None and isinstance(image, str):
            image = racine / image
        elif not isinstance(image, Image.Image):
            raise ValueError("Le champ « image » doit contenir une image PIL ou un chemin en JSONL.")
        texte = texte.strip().replace("<image>", IMG)
        if not texte.startswith("Human:"):
            legende = texte.removeprefix(IMG).lstrip()
            texte = f"Human: {IMG}\nDécris cette image.\n\nAssistant: {legende}"
        if not texte.endswith("[EOS]"):
            texte += "[EOS]"
        exemples.append((preparer_prompt_image("\n\n" + texte), image))
    return exemples


def charger_jsonl_images(chemin, champ):
    if chemin.suffix.lower() != ".jsonl":
        raise ValueError("Le corpus multimodal local doit être un fichier .jsonl.")
    with chemin.open(encoding="utf-8-sig") as fichier:
        return lire_images((json.loads(ligne) for ligne in fichier if ligne.strip()), champ, chemin.parent)


def encoder_images(exemples, bpe, contexte):
    from vision import NB_PATCHS

    tokens, cibles, images, tailles, octets = [], [], [], [], []
    img_id = bpe.token_to_id(IMG)
    for texte, image in exemples:
        ids = [BOS]
        labels = [PAD]
        assistant = False
        for partie in re.split(r"(\n\n(?:Human|Assistant):)", texte):
            if partie.startswith(("\n\nHuman:", "\n\nAssistant:")):
                assistant = partie.startswith("\n\nAssistant:")
                cible = False
            else:
                cible = assistant
            segment = bpe.encode(partie, add_special_tokens=False).ids
            ids.extend(segment)
            labels.extend(segment if cible else [PAD] * len(segment))
        ids, labels = ids[:contexte + 1], labels[:contexte + 1]
        reponse = bpe.decode(labels)
        if ids[:-1].count(img_id) != NB_PATCHS or not reponse.strip():
            continue
        labels = [PAD if t == img_id else t for t in labels]
        tailles.append(len(ids) - 1)
        octets.append(len(reponse.encode("utf-8")))
        tokens.append(torch.tensor(ids))
        cibles.append(torch.tensor(labels))
        images.append(image)
    if not images:
        raise ValueError("Aucun exemple image avec ses patchs et une réponse dans le contexte.")
    pad = torch.nn.utils.rnn.pad_sequence
    return (CorpusImages(pad(tokens, batch_first=True, padding_value=PAD),
                         pad(cibles, batch_first=True, padding_value=PAD), images),
            torch.tensor(tailles), torch.tensor(octets))


def preparer_images(args, bpe):
    from vision import NB_PATCHS

    if args.hf_dataset:
        if "=" in args.hf_dataset or "," in args.hf_dataset:
            raise ValueError("Les mélanges Hugging Face sont réservés au corpus texte.")
        from datasets import load_dataset
        if not args.hf_rows:
            raise ValueError("Indique un nombre positif de lignes Hugging Face pour le corpus multimodal.")
        flux = load_dataset(args.hf_dataset, name=args.hf_config or None, split=args.hf_split, streaming=True)
        exemples = lire_images(islice(flux, args.hf_rows), args.text_field)
    elif args.train_file:
        exemples = charger_jsonl_images(args.train_file, args.text_field)
    else:
        raise ValueError("--vision nécessite un corpus Hugging Face ou un fichier JSONL.")
    seuil = max(1, int(0.9 * len(exemples)))
    train, val = (exemples, charger_jsonl_images(args.val_file, args.text_field)) if args.val_file else (
        exemples[:seuil], exemples[seuil:])
    if bpe is None:
        chemin = getattr(args, "tokenizer", None)
        if chemin and chemin.is_file() and not args.train_tokenizer and not args.hf_dataset:
            bpe = Tokenizer.from_file(str(chemin))
        else:
            bpe = apprendre_bpe([t for t, _ in train], args.out, args.vocab_size, vision=True)
    verifier_bpe(bpe)
    bpe.add_special_tokens([AddedToken(IMG, normalized=False, special=True)])
    if bpe.encode(IMG * NB_PATCHS, add_special_tokens=False).ids != [bpe.token_to_id(IMG)] * NB_PATCHS:
        raise ValueError("Le tokenizer doit produire un jeton distinct par marqueur [IMG].")
    args.img_id = bpe.token_to_id(IMG)
    donnees = tuple(encoder_images(split, bpe, args.context) for split in (train, val))
    return finaliser_donnees(*donnees, bpe, args)


def verifier_bpe(bpe):
    if [bpe.token_to_id(t) for t in ("[PAD]", "[BOS]", "[UNK]", "[EOS]")] != [PAD, BOS, UNK, EOS]:
        raise ValueError("Le tokenizer doit contenir les quatre symboles réservés de l'atelier.")


def preparer_greffe_etage0(args):
    greffe = extraire_etage0(args.greffer_etage0, args.modes[0])
    if args.etages < 2:
        raise ValueError("La greffe nécessite au moins deux étages dans le nouveau modèle.")
    if getattr(args, "etage_actif", -1) > 1:
        raise ValueError("La greffe initialise uniquement l’étage 0. Commence par l’étage 0 ou 1.")
    if args.vision or args.geler_llm:
        raise ValueError("La greffe de l’étage 0 est réservée aux modèles texte.")
    if args.train_tokenizer:
        raise ValueError("La greffe réutilise le tokenizer de l’étage 0.")
    args.width = greffe["width"]
    args.top_k, args.partage = greffe["top_k"], greffe["partage"]
    args.context = max(args.context, greffe["contexte"])
    if args.extension_contexte is not None:
        if args.extension_contexte <= greffe["contexte"]:
            raise ValueError("La fenêtre RoPE demandée doit dépasser celle de la source.")
        args.context = args.extension_contexte
    for cle, taille in zip(CHAMPS_REPARTITION, (greffe["couches"], greffe["experts"], greffe["top_k"]), strict=True):
        repartition = getattr(args, cle, None)
        if repartition is not None and (len(repartition) != args.etages or repartition[0] != taille):
            raise ValueError(f"{cle} doit commencer par {taille}, la valeur de l’étage 0 source.")
    couches, experts, seuils = repartition_etages(args.layers, args.etages, args.experts, args.top_k,
                                         **champs_repartition(args))
    args.couches_etages = (greffe["couches"], *couches[1:])
    args.experts_etages = (greffe["experts"], *experts[1:])
    args.top_k_etages = (greffe["top_k"], *seuils[1:])
    args.layers, args.experts = sum(args.couches_etages), max(args.experts_etages)
    for cle in CHAMPS_LARGEURS:
        valeurs = getattr(args, cle, None) or [0]
        if len(valeurs) == 1: valeurs = list(valeurs)*args.etages
        setattr(args, cle, [(greffe.get(cle) or [0])[0], *valeurs[1:]])
    args.initialisation_etage0 = greffe
    args.provenance_greffe = greffe["origine"]
    bpe = Tokenizer.from_str(greffe["tokenizer"]["json"])
    if bpe.get_vocab_size() != greffe["vocab"]:
        raise ValueError("Le vocabulaire du tokenizer source ne correspond pas au checkpoint.")
    return bpe


def preparer_extension_etages(args):
    source = args.ajouter_etage
    mode, = args.modes
    ckpt = metadata(source, mode)
    if args.train_tokenizer or args.cycle_etages:
        raise ValueError("L’ajout conserve le tokenizer et entraîne uniquement le nouvel étage.")
    couches, experts, seuils = profil_extension_etages(ckpt, args.couches_etages, args.experts_etages,
                                                       getattr(args, "top_k_etages", None))
    nouvel_etage = len(couches) - 1
    if args.etage_actif not in (-1, nouvel_etage):
        raise ValueError("Sélectionne le nouvel étage pour l’extension.")
    args.etage_actif, args.etages = nouvel_etage, len(couches)
    args.width, args.context = ckpt["width"], ckpt["contexte"]
    args.top_k, args.partage = ckpt.get("top_k", 2), ckpt.get("partage", False)
    args.couches_etages, args.experts_etages = couches, experts
    args.top_k_etages = seuils
    for cle in CHAMPS_LARGEURS:
        avant = ckpt.get(cle) or [0]
        if len(avant)==1: avant = list(avant)*nouvel_etage
        setattr(args, cle, [*avant, (getattr(args, cle, None) or avant)[-1]])
    args.layers, args.experts = sum(couches), max(experts)
    args.porte_contexte = ckpt.get("porte_contexte", False)
    args.initialisation_extension = dict(contexte_direct=ckpt["contexte_direct"], attention_config=ckpt.get("attention_config"), state=etat_rope(ckpt))
    args.provenance_extension_etages = dict(checkpoint=str(chemin_checkpoint(source, mode).resolve()),
                                            pas=ckpt.get("step"), etages=nouvel_etage)
    bpe = Tokenizer.from_str(ckpt["tokenizer"]["json"])
    if bpe.get_vocab_size() != ckpt["vocab"]:
        raise ValueError("Le vocabulaire source ne correspond pas au tokenizer.")
    return bpe


def preparer_donnees(args):
    bpe = None
    base_sft = False
    args.fenetres_locales_depart = getattr(args,"debut_pages",0)
    if getattr(args,"tokenizer_pages",None):
        bpe=Tokenizer.from_str(args.tokenizer_pages["json"])
    contexte_demande = args.context
    finetune = getattr(args, "finetune", None)
    if getattr(args, "ajouter_etage", None):
        bpe = preparer_extension_etages(args)
    elif getattr(args, "greffer_etage0", None):
        bpe = preparer_greffe_etage0(args)
    elif args.resume or finetune:
        ckpt = metadata_finetune(finetune, args.modes[0]) if finetune else metadata(args.resume, args.modes[0])
        args.provenance_greffe = ckpt.get("greffe_etage0")
        args.provenance_extension_etages = ckpt.get("extension_etages")
        from optimiseurs import checkpoint_sft
        base_sft = ckpt.get("base_deja_sft", False) or checkpoint_sft(ckpt)
        args.resume_sft = bool(args.resume and base_sft)
        if args.resume and not args.resume_sft and not ckpt.get("vision"):
            ancienne = ckpt.get("recette_run") or {}
            actuelle = recette_run(args, 0)
            champs = ("data", "train_file", "val_file", "hf_dataset", "hf_config",
                      "hf_split", "hf_rows", "text_field", "seed", "streaming")
            if all(ancienne.get(cle) == actuelle[cle] for cle in champs):
                args.fenetres_locales_depart = ckpt.get(
                    "fenetres_locales_vues", ckpt["step"] * ancienne["batch"])
        if args.resume and ckpt.get("sft_masque"):
            args.sft_depart = ckpt.get("fenetres_sft_vues", 0)
            if getattr(args, "sft", None) is None:
                args.sft = True
        args.width, args.context = ckpt["width"], ckpt["contexte"]
        args.layers, args.etages = ckpt.get("layers", 4), ckpt.get("etages", 2)
        args.experts, args.top_k = ckpt.get("experts", 0), ckpt.get("top_k", 2)
        profil = repartition_etages(args.layers, args.etages, args.experts, args.top_k, **champs_repartition(ckpt))
        for cle, valeurs in zip(CHAMPS_REPARTITION, profil, strict=True):
            demande = getattr(args, cle, None)
            if demande is not None and tuple(demande) != valeurs:
                raise ValueError(f"La répartition {cle} doit correspondre au checkpoint de base.")
            setattr(args, cle, ckpt.get(cle))

        for cle in CHAMPS_LARGEURS:
            setattr(args, cle, ckpt.get(cle))
        args.porte_contexte = ckpt.get("porte_contexte", False) or getattr(args, "porte_contexte", False)
        args.partage = ckpt.get("partage", False)
        bpe = Tokenizer.from_str(ckpt["tokenizer"]["json"])
        args.vision = getattr(args, "vision", False) or ckpt.get("vision", False)
        if args.vision:
            args.context = max(args.context, contexte_demande)
        extension = getattr(args, "extension_contexte", None)
        if extension is not None:
            if extension <= ckpt["contexte"]:
                raise ValueError("La nouvelle fenêtre RoPE doit dépasser celle du checkpoint de base.")
            args.context = extension
    if getattr(args, "lr_auto", False) or getattr(args, "lr", None) in (None, 0):
        from optimiseurs import recommander_lr

        args.lr_auto = True
        strategie = "finetune" if finetune else "resume" if args.resume else "nouveau"
        estimation = recommander_lr(args.width, args.batch_size, strategie, base_sft)
        args.lr = estimation["lr"]
        print(f"LR automatique · {estimation['strategie']} · d{args.width} · batch {args.batch_size} · {args.lr:.8g}",
              flush=True)
    if getattr(args, "etage_actif", -1) >= 0:
        from modele import verifier_phase
        verifier_phase(args)
    if getattr(args, "vision", False):
        from vision import NB_PATCHS
        if args.context <= NB_PATCHS:
            args.context = 512
            print("Contexte multimodal porté à 512 jetons pour les 196 patchs SigLIP.", flush=True)
        return preparer_images(args, bpe)
    if getattr(args, "geler_llm", False):
        raise ValueError("--geler-llm nécessite --vision ou un checkpoint multimodal.")
    if getattr(args,"recits",None) is not None:
        from corpus_recits import charger
        return charger(args,bpe)
    if getattr(args,"experience",None):
        from experience_gradient import charger
        return charger(args,bpe)
    if bpe is None and getattr(args,"enseignant",None):
        bpe=args.enseignant[1]
        args.vocab_size=bpe.get_vocab_size()
    if (not getattr(args, "atelier_corpus", None) and not finetune
            and not getattr(args, "sft", False) and not getattr(args, "resume_sft", False)
            and gros_dossier(args)):
        print("Grand corpus local · lecture en flux avec remplissage des fenêtres", flush=True)
        args.atelier_corpus = dict(packing=True, recycler=True, unite="tokens", dedup=False,
                                  qualite=False, langue="toutes", etages={}, proches=False,
                                  pedagogie="non", seuil=0)
    if getattr(args,"atelier_corpus",None):
        from atelier_corpus import preparer
        return preparer(args,bpe)
    if args.streaming or (args.hf_dataset and ("=" in args.hf_dataset or "," in args.hf_dataset)):
        from flux_donnees import preparer_flux
        return preparer_flux(args, bpe)
    train, val = charger_corpus(args)
    sft = getattr(args, "sft", None)
    if sft is None:
        sft = bool((finetune or getattr(args, "resume_sft", False)) and est_conversation(train))
    args.sft_masque = sft
    decouper = exemples_sft if sft else lambda texte: iter(morceaux(texte, args.context))
    if bpe is None:
        bpe = (apprendre_bpe(list(islice(decouper(train), 25000)), args.out, args.vocab_size)
               if args.train_tokenizer or args.hf_dataset else Tokenizer.from_file(str(args.tokenizer)))
    verifier_bpe(bpe)
    if sft:
        donnees_train, stats_train = encoder_sft(decouper(train), bpe, args.context)
        donnees_val, stats_val = encoder_sft(decouper(val), bpe, args.context)
        for nom, stats in (("train", stats_train), ("validation", stats_val)):
            print(f"SFT {nom} · {stats['exemples']:,} échanges retenus · "
                  f"{stats['ignorees']:,} ignorés · {stats['tronques']:,} réponses tronquées", flush=True)
    else:
        donnees_train = encoder_corpus(list(decouper(train)), bpe, args.context)
        donnees_val = encoder_corpus(list(decouper(val)), bpe, args.context)
    nb_train, nb_val = len(donnees_train[1]), len(donnees_val[1])
    if not nb_train or not nb_val:
        raise ValueError("Il faut des fenêtres encodables dans train et validation.")
    if sft:
        print(f"SFT · {nb_train:,} fenêtres · batch {args.batch_size} · "
              f"{args.steps * args.batch_size / nb_train:.2f} passage(s) planifié(s) · perte Assistant + [EOS]", flush=True)
    print(f"Corpus : {nb_train:,} fenêtres, {nb_val:,} val · "
          f"BPE {bpe.get_vocab_size():,} · d{args.width} · {args.layers}L/{args.etages}E · {args.device}", flush=True)
    return finaliser_donnees(donnees_train, donnees_val, bpe, args)


def indices_sft(nombre, taille, seed, debut=0):
    """Chaque passage parcourt une permutation complète avant de remélanger."""
    passage, reste = divmod(debut, nombre)
    indices = []
    while taille:
        ordre = torch.randperm(nombre, generator=torch.Generator().manual_seed(seed+passage))
        lot = ordre[reste:reste+taille]
        indices.append(lot)
        taille -= len(lot)
        passage += 1
        reste = 0
    return torch.cat(indices)


def finaliser_donnees(donnees_train, donnees_val, bpe, args):
    nb_train, nb_val = len(donnees_train[1]), len(donnees_val[1])
    if getattr(args, "sft_masque", False):
        indices = indices_sft(nb_train, args.steps*args.batch_size, args.seed+22,
                              getattr(args, "sft_depart", 0)).view(args.steps, args.batch_size)
    else:
        rng = torch.Generator().manual_seed(args.seed + 22)
        restant = getattr(args, "fenetres_locales_depart", 0)
        while restant:
            taille = min(restant, 1_000_000)
            torch.randint(nb_train, (taille,), generator=rng)
            restant -= taille
        indices = torch.randint(nb_train, (args.steps, args.batch_size), generator=rng)
    val_idx = indices_validation(nb_val, args.batch_size)
    return (donnees_train, donnees_val), bpe.get_vocab_size(), {"type": "bpe", "json": bpe.to_str()}, indices, val_idx
