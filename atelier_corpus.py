"""Lecture après tokenisation, objectifs de mélange et compteurs au dernier lot consommé."""

import hashlib
import json
import random
import re
from collections import Counter, OrderedDict
from copy import deepcopy
from itertools import islice
from threading import Event
from pathlib import Path

import torch

from config import BOS, EOS, PAD, UNK

MOTS = {
    "fr": set(
        "le la les une des du dans pour sur et est sont avec qui que vous nous elle mais aux au pas comme cette ses il leur par plus".split()
    ),
    "en": set(
        "the an and in of is that are you for with from they he she his was were this not as her it at on to by their but".split()
    ),
    "es": set(
        "el los las una del para que con por como sus más pero entre también desde está este sobre esta son se al".split()
    ),
}


def diagnostic(texte):
    extrait = texte[:12000]
    mots = re.findall(r"[^\W\d_]+", extrait.casefold())
    freq = Counter(mots)
    scores = sorted(
        ((sum(freq[m] for m in lex), k) for k, lex in MOTS.items()), reverse=True
    )
    langue = (
        scores[0][1] if scores[0][0] >= 3 and scores[0][0] > scores[1][0] * 1.3 else "?"
    )
    code = bool(
        re.search(
            r"(?m)^\s*(?:from \w+ import |import \w+|def \w+\(|class \w+[:(])", extrait
        )
    )
    if code:
        langue = "code"
    motif = None
    if len(texte.strip()) < 40:
        motif = "court"
    elif (
        extrait.count("�") > len(extrait) * 0.005
        or not code
        and sum(map(str.isalpha, extrait)) < len(extrait) * 0.32
    ):
        motif = "bruit"
    elif len(mots) > 40 and (
        len(freq) < len(mots) * 0.06 or max(freq.values()) > len(mots) * 0.35
    ):
        motif = "répétition"
    return langue, motif


def score_document(texte, cible):
    """Indice linguistique explicable, jamais une note de vérité."""
    mots = re.findall(r"[^\W_]+", texte[:12000].casefold())
    if not mots:
        return 0
    phrases = len(re.findall(r"[.!?]+", texte[:12000]))
    indice = min(20, len(mots)//3) + min(20, 5*phrases)
    indice += int(20*len(set(mots[:150]))/min(len(mots),150))
    indices = ({"puis","alors","soudain","enfin","lorsque","pendant","ensuite","mais","quand","après","avant"}
               if cible=="recit" else
               {"car","donc","parce","ainsi","exemple","pourquoi","comment","puisque","conséquence","si","alors","étape"})
    return indice + min(40, 10*len(indices.intersection(mots)))


def signature_document(texte):
    # Échantillon déterministe des 32 plus petites empreintes de groupes de 5 mots.
    mots = re.findall(r"[^\W_]+", texte[:12000].casefold())
    if len(mots)<40:
        return []
    groupes = {hashlib.blake2s(" ".join(mots[i:i+5]).encode(),digest_size=4).hexdigest()
               for i in range(len(mots)-4)}
    return sorted(groupes)[:32]


def type_source(src):
    depot, config, colonne = src[:3]
    if depot in ("bigcode/the-stack-smol-xl","codeparrot/github-code-clean") or colonne in ("code","code+tests","correction"):
        return "code"
    if depot in ("nvidia/OpenMathInstruct-2","openai/gsm8k") or config in ("auto_math_text","numina-cot-100k"):
        return "maths"
    if colonne in ("messages","conversations","question+choices"):
        return "dialogue"
    if config in ("khanacademy","stanford","openstax"):
        return "sciences"
    return "texte"


def score_adapte(texte,src):
    t = texte[:12000].strip()
    if not t or t.count("�") > len(t)*.005 or chr(0) in t:
        return 0
    genre = type_source(src)
    lignes = [l.strip() for l in t.splitlines() if l.strip()]
    ratio = len(set(lignes))/len(lignes)
    # Les caractères et les lignes évitent de pénaliser les écritures sans espaces.
    base = min(25,len(t)//5)+int(15*ratio)+min(15,len(set(t))//2)
    if genre=="code":
        bonus = min(20,4*len(lignes))+min(25,5*len(set(t)&set("(){}[];:=<>#$.")))
    elif genre=="maths":
        bonus = min(25,5*len(set(t)&set("0123456789=+-*/^∑")))+20*int(len(lignes)>1)
    elif genre=="dialogue":
        bonus = 25*int("Assistant:" in t and "Human:" in t)+min(20,5*len(lignes))
    else:
        bonus = min(25,len(t)//16)+min(20,4*len(re.findall(r"[.!?。！？؟]",t)))
        if genre=="sciences":
            bonus=max(bonus,min(45,len(t)//10))
    return min(100,base+bonus) if ratio>=.15 else 0


def selection(texte,opt,signatures,src=None):
    score = None
    if opt.get("pedagogie","non")!="non":
        score=score_adapte(texte,src) if opt["pedagogie"]=="domaine" and src else score_document(texte,opt["pedagogie"])
        if score<opt.get("seuil",45):
            return "score",score,[]
    sig=signature_document(texte) if opt.get("proches") else []
    if len(sig)>=12:
        ensemble=set(sig)
        if any(len(ensemble.intersection(s))>=.8*max(len(sig),len(s)) for _,s in signatures):
            return "quasi-doublon",score,[]
    return None,score,sig


def empreinte(texte):
    return hashlib.sha256(" ".join(texte.casefold().split()).encode()).hexdigest()


def etage(args):
    return (getattr(args, "construction_int4", None) or {}).get(
        "actif", getattr(args, "etage_actif", -1)
    )


def specification(args, validation=False):
    opt = args.atelier_corpus
    if not validation and not getattr(args, "cycle_memes_lots", False):
        return opt.get("etages", {}).get(str(etage(args))) or args.hf_dataset
    return args.hf_dataset


def sources(args, validation=False):
    from donnees import sources_huggingface

    if not args.hf_dataset:
        return [("Local", None, "texte", 1.0)]
    return sources_huggingface(
        specification(args, validation), args.hf_config, args.text_field
    )


def libelle(src):
    return ":".join([src[0], src[1] or "", src[2]])


def ouvrir_local(args):
    """Les dossiers exportés restent sur disque, y compris pour la validation."""
    if getattr(args, "train_file", None) is None:
        return tuple(Path(args.data) / f"{nom}.txt" for nom in ("train", "validation"))
    from donnees import charger_corpus
    return charger_corpus(args)


def blocs_locaux(texte):
    if isinstance(texte, Path):
        with texte.open(encoding="utf-8") as fichier:
            yield from iter(lambda: fichier.read(256 * 1024), "")
    else:
        yield texte


def empreinte_locale(texte):
    # Même normalisation des fins de ligne et mêmes octets que read_text().encode().
    h = hashlib.sha256()
    for bloc in blocs_locaux(texte):
        h.update(bloc.encode())
    return h.hexdigest()


def documents_locaux(texte):
    reste = ""
    for bloc in blocs_locaux(texte):
        morceaux = (reste + bloc).split("\n\n")
        reste = morceaux.pop()
        if len(reste) > 8 * 1024 * 1024:
            raise ValueError("Document trop long. Sépare les documents par une ligne vide.")
        yield from (t for t in morceaux if t.strip())
    if reste.strip():
        yield reste


def documents(args, src, validation, depart=0):
    from donnees import flux_huggingface

    if not args.hf_dataset:
        texte = args.textes_locaux[int(validation)]
        yield from islice(documents_locaux(texte), depart, None)
        return
    flux = flux_huggingface(src[0], src[1], args.hf_split, src[2])
    if depart:
        flux = flux.skip(depart)
    for ligne in flux:
        yield ligne["texte"]


class Lecture:
    """Un document ouvert par source. Un curseur ne contient jamais le texte."""

    def __init__(self, args, bpe, stop, etat=None, validation=False):
        self.args, self.bpe, self.stop, self.val = args, bpe, stop, validation
        self.opt = args.atelier_corpus
        self.src = sources(args, validation)
        self.noms = [libelle(s) for s in self.src]
        if len(set(self.noms)) != len(self.noms):
            raise ValueError(
                "Une source apparaît deux fois. Regroupe ses poids sur une seule ligne."
            )
        self.n = len(self.src)
        self.poids = [s[3] / sum(r[3] for r in self.src) for s in self.src]
        self.ordre = list(range(self.n))
        random.Random(args.seed).shuffle(self.ordre)
        self.flux = [None] * self.n
        self.ouverts = [None] * self.n
        etat = etat or {}
        self.signatures = list(etat.get("signatures", []))
        self.fin = set(etat.get("fin", []))
        self.offset = deepcopy(etat.get("offset", [[0, 0, None] for _ in self.src]))
        self.vus = OrderedDict(
            zip(
                etat.get("vus", []),
                etat.get("proprietaires", [-1] * len(etat.get("vus", []))),
                strict=True,
            )
        )
        self.stats = deepcopy(
            etat.get(
                "corpus",
                dict(
                    sources=self.noms,
                    cibles=self.poids,
                    tokens=[0] * self.n,
                    documents=[0] * self.n,
                    langues={},
                    rejets={},
                    cycles=0,
                    places=0,
                    fenetres=0,
                    etage=etage(args),
                    unite=self.opt["unite"],
                    packing=self.opt["packing"],
                    separateurs=0,
                ),
            )
        )
        self.stats["etage"] = etage(args)
        self.lignes = etat.get("lignes", 0)
        self.limite = getattr(args, "hf_rows", 0) if args.hf_dataset else 0
        self.tour = etat.get("tour", 0)
        self.independant = not self.val and self.opt.get("recycler", True)
        self.stats["recycler"] = self.independant
        ancien = "relectures" not in self.stats
        self.relectures = self.stats.setdefault(
            "relectures", [self.stats["cycles"]] * self.n
        )
        self.departs = list(etat.get("departs", [0] * self.n))
        self.base = list(etat.get("base", [0] * self.n))
        if self.independant and ancien and self.fin:
            # Ancien checkpoint déséquilibré. Ne jamais compenser des millions
            # de tokens manquants par une longue rafale d'une seule source.
            self.base = list(self.stats[self.opt["unite"]])
            self.vus.clear()
            for i in list(self.fin):
                if self.stats["documents"][i]:
                    self.fin.remove(i)
                    self.recommencer(i)
        self.stats["base_melange"] = self.base
        self.stats["indisponibles"] = sorted(self.fin)

    def recommencer(self, i):
        self.flux[i] = None
        self.offset[i] = [0, 0, None]
        self.signatures=[x for x in self.signatures if x[0]!=i]
        self.departs[i] = self.stats["documents"][i]
        self.relectures[i] += 1
        self.vus = OrderedDict((cle, j) for cle, j in self.vus.items() if j != i)

    def etat(self):
        return dict(
            signatures=self.signatures.copy(),
            fin=sorted(self.fin),
            offset=deepcopy(self.offset),
            vus=list(self.vus),
            proprietaires=list(self.vus.values()),
            departs=list(self.departs),
            base=list(self.base),
            corpus=deepcopy(self.stats),
            lignes=self.lignes,
            tour=self.tour,
        )

    def rejeter(self, raison):
        r = self.stats["rejets"]
        r[raison] = r.get(raison, 0) + 1

    def ouvrir(self, i):
        pos, _, attendu = self.offset[i]
        if self.flux[i] is None:
            self.flux[i] = iter(documents(self.args, self.src[i], self.val, pos))
        for _ in range(4096):
            if self.stop.is_set():
                return False
            if not attendu and self.limite and self.lignes >= self.limite:
                return False
            texte = next(self.flux[i], None)
            if texte is None:
                if attendu:
                    raise ValueError("La source a changé depuis la sauvegarde.")
                return False
            cle = empreinte(texte)
            if attendu and cle != attendu:
                raise ValueError(
                    "Document différent à la reprise. Vérifie la révision du corpus."
                )
            if not attendu:
                self.offset[i][0] += 1
                if self.args.hf_dataset and (int(cle[:12], 16) % 10 == 0) != self.val:
                    continue
                self.lignes += 1
                if self.opt["dedup"] and cle in self.vus:
                    self.rejeter("doublon")
                    continue
            langue, motif = diagnostic(texte)
            if type_source(self.src[i])=="code":
                langue="code"
            if not attendu:
                if self.opt["qualite"] and motif:
                    self.rejeter(motif)
                    continue
                if self.opt["langue"] != "toutes" and langue != self.opt["langue"]:
                    self.rejeter("langue")
                    continue
            score,sig=None,[]
            if not attendu and not self.val:
                raison,score,sig=selection(texte,self.opt,self.signatures,self.src[i])
                if raison:
                    self.rejeter(raison)
                    continue
            ids = self.bpe.encode(texte, add_special_tokens=False).ids
            if not ids or UNK in ids or PAD in ids:
                self.rejeter("non encodable")
                continue
            if not attendu:
                self.offset[i][0] -= 1
                if self.opt["dedup"]:
                    self.vus[cle] = i
                    if len(self.vus) > 2048:
                        self.vus.popitem(last=False)
                if sig:
                    self.signatures.append([i,sig])
                    self.signatures=self.signatures[-512:]
                if score is not None:
                    self.stats["score_total"]=self.stats.get("score_total",0)+score
                    self.stats["notes"]=self.stats.get("notes",0)+1
                self.stats["documents"][i] += 1
                self.tour += 1
            self.offset[i][2] = cle
            self.ouverts[i] = (ids + [EOS], langue, len(texte.encode()))
            return True
        print(
            f"{self.noms[i]} · 4 096 lignes sans texte retenu. Source ignorée pour ce passage.",
            flush=True,
        )
        return False

    def choisir(self, debut):
        while not self.stop.is_set():
            if len(self.fin) == self.n:
                if self.val:
                    return None
                if not self.tour:
                    raise ValueError(
                        "Aucun document retenu. Augmente la limite de lignes ou assouplis les filtres."
                    )
                self.stats["cycles"] += 1
                for i, nb in enumerate(self.stats["documents"]):
                    if nb > self.departs[i]:
                        self.relectures[i] += 1
                        self.departs[i] = nb
                self.stats["indisponibles"] = []
                self.flux = [None] * self.n
                self.offset = [[0, 0, None] for _ in self.src]
                self.fin.clear()
                self.vus.clear()
                self.signatures.clear()
                self.tour = self.lignes = 0
            disponibles = [j for j in self.ordre if j not in self.fin]
            if self.opt["unite"] == "documents":
                # Terminer le document avant de créditer le suivant.
                disponibles = [
                    j for j in disponibles if self.offset[j][1]
                ] or disponibles
            elif not debut and not self.independant:
                # Favoriser un vrai début de document immédiatement après EOS.
                disponibles = [
                    j for j in disponibles if not self.offset[j][1]
                ] or disponibles
            valeurs = self.stats[self.opt["unite"]]
            # Si un filtre exclut entièrement une source, conserver le rapport
            # entre les poids restants sans rattraper les tokens impossibles.
            if self.independant and self.fin:
                actifs = [j for j in self.ordre if j not in self.fin]
                total = sum(valeurs[j] - self.base[j] for j in actifs)
                masse = sum(self.poids[j] for j in actifs)
            else:
                total, masse = sum(valeurs) - sum(self.base), 1
            i = max(
                disponibles,
                key=lambda j: (
                    (total + 1) * self.poids[j] / masse - (valeurs[j] - self.base[j])
                ),
            )
            if self.ouverts[i] is not None or self.ouvrir(i):
                return i
            if self.stop.is_set():
                return None
            if (
                self.independant
                and self.stats["documents"][i] > self.departs[i]
                and not (self.limite and self.lignes >= self.limite)
            ):
                self.recommencer(i)
                continue
            self.fin.add(i)
            self.stats["indisponibles"] = sorted(self.fin)
        return None

    def ligne(self, taille):
        ids, plages = [], []
        octets = 0
        premier = BOS
        while len(ids) < taille:
            i = self.choisir(not ids)
            if i is None:
                break
            doc, langue, octet = self.ouverts[i]
            offset = self.offset[i][1]
            if not ids and offset:
                premier = doc[offset - 1]
            fin = min(len(doc), offset + taille - len(ids))
            ids.extend(doc[offset:fin])
            nb = fin - offset
            octets += octet * fin // len(doc) - octet * offset // len(doc)
            self.stats["tokens"][i] += nb
            langues = self.stats["langues"]
            langues[langue] = langues.get(langue, 0) + nb
            plages.append((len(ids) - nb, len(ids), i, langue))
            self.offset[i][1] = fin
            if fin == len(doc):
                self.stats["separateurs"] += 1
                self.offset[i] = [self.offset[i][0] + 1, 0, None]
                self.ouverts[i] = None
                if not self.opt["packing"]:
                    break
        if not ids:
            return None
        self.stats["places"] += taille
        self.stats["fenetres"] += 1
        return [premier, *ids], octets, plages


def lots(args, bpe, stop, debut, etat, avec_etat):
    lecture = Lecture(args, bpe, stop, etat)
    if not etat:
        for _ in range(debut):
            if lecture.ligne(args.context) is None:
                return
    while not stop.is_set():
        lignes = []
        for _ in range(args.batch_size):
            ligne = lecture.ligne(args.context)
            if ligne is None:
                return
            lignes.append(ligne)
        n = max(len(l[0]) - 1 for l in lignes)
        table = torch.full((len(lignes), n + 1), PAD, dtype=torch.long)
        for i, (ids, _, _) in enumerate(lignes):
            table[i, : len(ids)] = torch.tensor(ids)
        lot = (
            table[:, :-1],
            table[:, 1:],
            sum(l[1] for l in lignes),
            sum(len(l[0]) - 1 for l in lignes),
        )
        yield (*lot, None, lecture.etat()) if avec_etat else lot


def cache_atelier(spec, config, split, champ, lignes, seed, contexte, bpe, opt):
    filtres = {k: v for k, v in opt.items() if k not in ("etages", "recycler")}
    cle = [
        1,
        spec,
        config or "",
        split,
        champ,
        lignes,
        seed,
        contexte,
        bpe.to_str(),
        filtres,
    ]
    return (
        ".validation-atelier-"
        + hashlib.sha256(json.dumps(cle, sort_keys=True).encode()).hexdigest()
        + ".pt"
    )


def preparer(args, bpe):
    from donnees import apprendre_bpe, indices_validation, verifier_bpe
    from flux_donnees import FluxHF

    if (
        getattr(args, "sft", False)
        or getattr(args, "resume_sft", False)
        or args.finetune
        or args.vision
    ):
        raise ValueError(
            "L’atelier de textes est réservé au pré-entraînement. Le SFT conserve son masque Assistant."
        )
    args.sft_masque = False
    if not args.hf_dataset:
        args.textes_locaux = ouvrir_local(args)
    if bpe is None:
        exemples = []
        melange = sources(args)
        divers = args.atelier_corpus.get("pedagogie")=="domaine"
        if divers and args.hf_dataset:
            from donnees import sources_huggingface
            uniques = {libelle(s):s for s in sources(args, True)}
            for spec in args.atelier_corpus.get("etages",{}).values():
                for s in sources_huggingface(spec,args.hf_config,args.text_field):
                    uniques.setdefault(libelle(s),s)
            melange = list(uniques.values())
        for src in melange:
            limite = (8_000_000 if divers else 2_000_000) // len(melange)
            avant = len(exemples)
            for texte in islice(documents(args, src, False), 512):
                if args.hf_dataset and int(empreinte(texte)[:12], 16) % 10 == 0:
                    continue
                extrait = texte[: min(limite, 4096)]
                exemples.append(extrait)
                limite -= len(extrait)
                if limite <= 0:
                    break
            if divers and len(exemples)==avant:
                raise ValueError(f"Aucun texte pour entraîner le tokenizer sur {libelle(src)}.")
        if not exemples:
            raise ValueError("Aucun texte pour préparer le tokenizer.")
        bpe = apprendre_bpe(exemples, args.out, args.vocab_size, octets=True)
    verifier_bpe(bpe)
    cache = None
    if args.hf_dataset:
        from pathlib import Path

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
        cache = args.out / nom
        origine = Path(
            getattr(args, "resume", None)
            or getattr(args, "base_construction", None)
            or args.out
        )
        for chemin in (cache, (origine if origine.is_dir() else origine.parent) / nom):
            if chemin.is_file() and not chemin.is_symlink():
                try:
                    val = torch.load(chemin, map_location="cpu", weights_only=True)
                    if chemin != cache:
                        from sauvegarde import ecrire_atomique

                        ecrire_atomique(cache, val)
                    return (
                        ((FluxHF(args, bpe), None, None), val),
                        bpe.get_vocab_size(),
                        {"type": "bpe", "json": bpe.to_str()},
                        None,
                        indices_validation(len(val[1]), args.batch_size),
                    )
                except (OSError, RuntimeError, EOFError):
                    continue
    lecture = Lecture(args, bpe, Event(), validation=True)
    lignes = []
    for _ in range(min(128, max(1, 262144 // args.context))):
        ligne = lecture.ligne(args.context)
        if ligne is None:
            break
        lignes.append(ligne)
    if not lignes:
        raise ValueError("Validation vide. Vérifie les filtres et la taille du corpus.")
    table = torch.full((len(lignes), args.context + 1), PAD, dtype=torch.int32)
    for i, (ids, _, _) in enumerate(lignes):
        table[i, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
    val = (
        table,
        torch.tensor([len(l[0]) - 1 for l in lignes]),
        torch.tensor([l[1] for l in lignes]),
    )
    if cache:
        from sauvegarde import ecrire_atomique

        try:
            ecrire_atomique(cache, val)
        except OSError as exc:
            print("Cache de validation indisponible", exc, flush=True)
    print(
        "Atelier · validation commune",
        json.dumps(lecture.stats, ensure_ascii=False),
        flush=True,
    )
    return (
        ((FluxHF(args, bpe), None, None), val),
        bpe.get_vocab_size(),
        {"type": "bpe", "json": bpe.to_str()},
        None,
        indices_validation(len(lignes), args.batch_size),
    )


def bilan_segment(lecture, lignes, fin, taille):
    """Retirer les cibles préchargées au-delà du dernier segment traité."""
    bilan = deepcopy(lecture.stats)
    bilan["places"] -= len(lignes) * (taille - fin)
    for ids, _, plages in lignes:
        # Chaque plage complète finit par EOS, sauf la dernière si le texte continue.
        bilan["separateurs"] -= sum(
            borne > fin and ids[borne] == EOS for _, borne, _, _ in plages
        )
        for debut, borne, i, lang in plages:
            reste = max(0, borne - max(fin, debut))
            bilan["tokens"][i] -= reste
            bilan["langues"][lang] -= reste
    return {"corpus": bilan}


def apercu(options):
    from types import SimpleNamespace

    args = SimpleNamespace(**options)
    src = sources(args)
    opt = args.atelier_corpus
    rng = (
        random.SystemRandom()
        if getattr(args, "tirage", False)
        else random.Random(args.seed)
    )
    flux = [iter(documents(args, s, False)) for s in src]
    vus = set()
    candidats = []
    signatures=[]
    rejets = Counter()
    for _ in range(512):
        if not any(flux):
            break
        i = rng.choices(
            range(len(src)), weights=[s[3] if f else 0 for s, f in zip(src, flux)]
        )[0]
        t = next(flux[i], None)
        if t is None:
            flux[i] = None
            continue
        cle = empreinte(t)
        if int(cle[:12], 16) % 10 == 0:
            continue
        langue, motif = diagnostic(t)
        if type_source(src[i])=="code":
            langue="code"
        raison = (
            "doublon"
            if opt["dedup"] and cle in vus
            else "langue"
            if opt["langue"] not in ("toutes", langue)
            else motif
            if opt["qualite"]
            else None
        )
        if not raison:
            raison,score,sig=selection(t,opt,signatures,src[i])
        if raison:
            rejets[raison] += 1
        else:
            vus.add(cle)
            if sig:
                signatures.append([i,sig])
            candidats.append(
                dict(
                    source=libelle(src[i]),
                    texte=t[:480],score=score,
                    taille=len(t),
                    langue=langue,
                    motif=motif,
                    sha256=hashlib.sha256(t.encode()).hexdigest(),
                )
            )
        if (
            len(candidats) >= (64 if args.tirage else 5)
            or args.hf_rows
            and len(candidats) + sum(rejets.values()) >= args.hf_rows
        ):
            break
    if args.tirage:
        rng.shuffle(candidats)
    return dict(
        extraits=candidats[:5],
        flux=True,
        seed=args.seed,
        rejets=dict(rejets),
        retenus=len(candidats),
    )


@torch.inference_mode()
def evaluer(model, tok, job, jury=None, *, parcours=False):
    import math
    from collectif import EXCLUS, cible as proba_cible, reclasser, signaux, tete

    device = model.token.weight.device
    if jury and jury.get("memoire"):
        jury = None  # Les états sans réinjection ne sont pas comparables.
    labels = [f"E{i}" for i in range(model.nb_etages)]
    if jury:
        params = [torch.tensor(t, device=device) for t in jury["params"]]
        labels.append("Statistique")
        if jury.get("attention"):
            attention = [torch.tensor(t, device=device) for t in jury["attention"]]
            labels.append("Contextuel")
    questions = [
        (
            "Récit",
            "Lina ne voulait pas réveiller son frère. Elle ouvrit la porte",
            " sans faire de bruit.",
            " en criant très fort.",
        ),
        ("Accord", "Les maisons du village sont", " blanches.", " blanche."),
        (
            "Cause",
            "Le verre est tombé sur le carrelage et il s’est",
            " brisé.",
            " envolé.",
        ),
        ("Calcul", "Sept moins deux font", " cinq.", " neuf."),
        ("Python", "def double(x):\n    return x * 2\n# double(3) =", " 6", " 8"),
        (
            "Sciences",
            "À pression normale, l’eau pure gèle à",
            " zéro degré Celsius.",
            " cent degrés Celsius.",
        ),
    ]
    # Inversion du seul indice pertinent, avec exactement les mêmes deux fins.
    histoires = [
        (
            "Lieu",
            "La clé est dans {}.",
            "La clé se trouve toujours dans",
            "le tiroir",
            "le panier",
        ),
        (
            "Lieu",
            "Le train termine son trajet à {}.",
            "Son terminus est à",
            "Lyon",
            "Paris",
        ),
        (
            "Lieu",
            "Le colis a été livré chez {}.",
            "Le livreur a déposé le colis chez",
            "Julie",
            "Marc",
        ),
        (
            "Personnage",
            "{} a remporté la course.",
            "La médaille du vainqueur revient à",
            "Lina",
            "Paul",
        ),
        (
            "Personnage",
            "Le seul témoin est {}.",
            "La police interroge donc le témoin nommé",
            "Hugo",
            "Louis",
        ),
        (
            "Personnage",
            "{} a signé la lettre.",
            "La signature au bas de la lettre est celle de",
            "Marie",
            "Luc",
        ),
        (
            "Objet",
            "Le sac contient uniquement {}.",
            "En vidant le sac, on trouve",
            "un livre",
            "une pomme",
        ),
        (
            "Objet",
            "Nora a choisi de porter {}.",
            "Sur la photo de ce jour, elle porte",
            "une robe",
            "un pantalon",
        ),
        (
            "Objet",
            "Le seul animal de la maison est {}.",
            "L’animal de la maison est donc",
            "un chien",
            "un chat",
        ),
        (
            "Intention",
            "Lina veut {} son frère.",
            "Pour cela, elle entre",
            "réveiller",
            "laisser dormir",
            "en criant",
            "sans bruit",
        ),
        (
            "Intention",
            "Paul veut que la pièce soit {}.",
            "Il décide donc",
            "lumineuse",
            "sombre",
            "d’allumer la lampe",
            "d’éteindre la lampe",
        ),
        (
            "Intention",
            "Zoé veut {} la pièce.",
            "Arrivée au seuil, elle fait un pas",
            "entrer dans",
            "quitter",
            "vers l’intérieur",
            "vers l’extérieur",
        ),
    ]
    for numero, (theme, debut, fin, a, b, *suites) in enumerate(histoires, 1):
        sa, sb = [" " + x + "." for x in (suites or [a, b])]
        for distance, incise in (
            ("court", " "),
            (
                "long",
                " La matinée avait été calme. Dehors, les nuages passaient lentement au-dessus des toits. Au loin, une cloche sonnait et le vent agitait les branches des arbres. ",
            ),
        ):
            nom = f"{theme} {numero} · {distance}"
            questions.extend(
                [
                    (nom + " A", debut.format(a) + incise + fin, sa, sb),
                    (nom + " B", debut.format(b) + incise + fin, sb, sa),
                ]
            )
    from sondes_recits import questions as contrastes
    questions.extend(contrastes())
    if parcours:
        from sondes_progressives import questions as progressives
        questions = list(progressives())
    resultats = []
    model.eval()
    for nom, amorce, oui, non in questions:
        job["progression"] = nom
        prefixe = [BOS] + tok.encode(amorce, add_special_tokens=False).ids
        scores = []
        for suite in (oui, non):
            cible = tok.encode(suite, add_special_tokens=False).ids
            ids = prefixe + cible
            if (
                UNK in ids
                or not cible
                or len(ids) - 1 > getattr(model, "contexte", 1024)
            ):
                break
            x = torch.tensor([ids], device=model.token.weight.device)
            direct = h = model.entree(x[:, :-1])
            valeurs, avis, etats = [], [], []
            y = x[0, -len(cible) :]
            for i in range(model.nb_etages):
                h = model.executer_etage(i, h, direct)
                logits = model.projeter_vocab(i, h[:, -len(cible) :]).float()
                logits[..., list(EXCLUS)] = -torch.inf
                logp = logits[0].log_softmax(-1)
                vrai = logp.gather(1, y[:, None]).squeeze(1)
                valeurs.append(float(-vrai.sum()))
                if jury:
                    p = logp.exp()
                    v, ids_top = p.topk(min(jury["k"], p.size(-1) - len(EXCLUS)), -1)
                    avis.append(
                        (ids_top.int(), v, torch.special.entr(p).sum(-1), vrai.exp())
                    )
                    etats.append(h[0, -len(cible) :].bfloat16().clone())
            if jury:
                ids_top, v, e, vrai = [torch.stack(t, 1) for t in zip(*avis)]
                w = tete(signaux(ids_top, v, e, model.nb_etages), params).softmax(-1)

                def perte(q):
                    return float(-(w * q).sum(-1).clamp_min(1e-38).log().sum())

                valeurs.append(perte(vrai))
                if jury.get("attention"):
                    v2 = reclasser(
                        ids_top, v, torch.stack(etats, 1), model.token.weight, attention
                    )
                    valeurs.append(perte(proba_cible(ids_top, v2, y, vrai)))
            scores.append(valeurs)
        if len(scores) == 2:
            if parcours and (tok.encode(oui, add_special_tokens=False).ids == tok.encode(non, add_special_tokens=False).ids
                             or not all(math.isfinite(z) for ligne in scores for z in ligne)):
                continue
            resultats.append(
                dict(
                    nom=nom,
                    labels=labels,
                    total=len(questions),
                    version=2,
                    amorce=amorce,
                    attendu=oui,
                    alternative=non,
                    marges=[b - a for a, b in zip(*scores)],
                )
            )
    return resultats
