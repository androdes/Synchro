"""Corpus Hugging Face en flux, validation bornée et prélecture en arrière-plan."""
from contextlib import closing, contextmanager, nullcontext
from itertools import islice, takewhile
import pickle
import hashlib
import json
from pathlib import Path
from queue import Empty, Full, Queue
import random
from threading import Event, Thread

import torch

from config import BOS, EOS, PAD, UNK, memoire_disponible
from donnees import (apprendre_bpe, construire_flux_huggingface, encoder_corpus, encoder_sft, est_conversation, exemples_sft,
                     indices_validation, iterer_huggingface, sources_huggingface)
from sauvegarde import ecrire_atomique


def documents_flux(args, validation):
    limite = args.hf_rows or None
    if limite is not None:
        nb_val = (limite + 9) // 10
        limite = nb_val if validation else limite - nb_val
    for _, texte in iterer_huggingface(args.hf_dataset, args.hf_config, args.hf_split,
                                     args.text_field, limite, args.seed, validation):
        yield texte


def fenetres_document(args, texte):
    if getattr(args, "sft_masque", False):
        yield from exemples_sft(texte)
    else:
        for pos in range(0, len(texte), args.context):
            yield texte[pos:pos + args.context]


def fenetres(args, validation):
    for texte in documents_flux(args, validation):
        yield from fenetres_document(args, texte)


class FenetresHF:
    """Position avant le document courant, plus le nombre de fenêtres déjà lues dans ce document."""

    def __init__(self, args, etat=None):
        self.args = args
        self.limite = args.hf_rows - (args.hf_rows + 9) // 10 if args.hf_rows else None
        self.dataset = construire_flux_huggingface(args.hf_dataset, args.hf_config, args.hf_split,
                                                   args.text_field, args.seed, False)
        self.document = self.prochain_document = etat["document"] if etat else 0
        self.fenetre = 0
        self.courantes = iter(())
        if etat:
            self.dataset.load_state_dict(etat["dataset"])
        self.source = iter(self.dataset)
        self.ancre = self.prochaine_ancre = etat["dataset"] if etat else self.dataset.state_dict()
        if etat and etat["fenetre"]:
            self._document_suivant()
            for _ in range(etat["fenetre"]):
                next(self.courantes)
                self.fenetre += 1

    def _document_suivant(self):
        suivant = self.prochain_document
        if self.limite is not None and suivant >= self.limite:
            raise StopIteration
        texte = next(self.source)["texte"]
        self.document, self.fenetre, self.ancre = suivant, 0, self.prochaine_ancre
        self.prochain_document += 1
        self.prochaine_ancre = self.dataset.state_dict()
        self.courantes = iter(fenetres_document(self.args, texte))

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            try:
                texte = next(self.courantes)
            except StopIteration:
                self._document_suivant()
            else:
                self.fenetre += 1
                return texte

    def etat(self):
        return dict(dataset=self.ancre, document=self.document, fenetre=self.fenetre)


class FluxHF:
    def __init__(self, args, bpe):
        self.args, self.bpe = args, bpe

    def identite_melange(self, *, forcer=False):
        args = self.args
        if hasattr(self,"fige") or getattr(args,"recits",None) is not None:
            return dict(fige=args.empreinte_experience,batch=args.batch_size)
        sft = getattr(args, "sft_masque", False)
        if getattr(args,"atelier_corpus",None):
            from atelier_corpus import sources as selection, empreinte_locale
            if not args.hf_dataset and not hasattr(self, "_empreinte_locale"):
                print("Corpus local · vérification de l’empreinte par blocs", flush=True)
                self._empreinte_locale = empreinte_locale(args.textes_locaux[0])
            return dict(sources=[list(s) for s in selection(args)],split=args.hf_split,
                        lignes=args.hf_rows,seed=args.seed,contexte=args.context,batch=args.batch_size,
                        atelier={k:v for k,v in args.atelier_corpus.items() if k!="etages" and not (k=="recycler" and v is True)},
                        local=None if args.hf_dataset else self._empreinte_locale)
        if "=" not in args.hf_dataset and not sft and not forcer:
            return None
        sources = sources_huggingface(args.hf_dataset, args.hf_config, args.text_field)
        return dict(sources=[list(source) for source in sources], split=args.hf_split,
                    lignes=args.hf_rows, seed=args.seed, contexte=args.context, batch=args.batch_size,
                    **({"sft_masque": True} if sft else {}))

    def lots(self, arret, debut_fenetres=0, etat_hf=None, *, avec_etat=False, pas_rejeu=None):
        args = self.args
        if getattr(args,"recits",None) is not None:
            from corpus_recits import lots
            yield from lots(args,arret,debut_fenetres,avec_etat)
            return
        if hasattr(self,"fige"):
            table,_,octets=self.fige
            for i in range(debut_fenetres,len(table),args.batch_size):
                if arret.is_set():
                    return
                t=table[i:i+args.batch_size].long()
                lot=(t[:,:-1],t[:,1:],int(octets[i:i+len(t)].sum()),len(t)*args.context)
                yield (*lot,None,None) if avec_etat else lot
            return
        if getattr(args,"atelier_corpus",None):
            from atelier_corpus import lots
            yield from lots(args,self.bpe,arret,debut_fenetres,etat_hf,avec_etat)
            return
        rng = random.Random(args.seed + 22)
        taille = min(2048, max(1, (32 * 1024**2) // (4 * (args.context + 1))))
        en_attente = []
        from datasets import __version__ as version_datasets
        if etat_hf and etat_hf.get("version_datasets") != version_datasets:
            print("Version de datasets différente · reprise Hugging Face par compteur.", flush=True)
            etat_hf = None
        while not arret.is_set():
            curseur = None
            source = fenetres(args, validation=False)
            trouves = 0
            if avec_etat:
                try:
                    curseur = FenetresHF(args, etat_hf["source"] if etat_hf else None)
                    if etat_hf:
                        v, sequence, dernier = etat_hf["rng"]
                        trouves, reste = etat_hf["trouves"], etat_hf["dans_bloc"]
                        rng.setstate((v, tuple(sequence), dernier))
                        debut_fenetres = reste
                        print(f"Offset Hugging Face restauré · document {curseur.document:,}.", flush=True)
                    source = curseur
                except (AttributeError, KeyError, TypeError, ValueError, StopIteration) as exc:
                    curseur = None
                    print(f"Offset Hugging Face indisponible · reprise par compteur ({exc}).", flush=True)
            etat_hf = None
            source = takewhile(lambda _: not arret.is_set(), source)
            while not arret.is_set():
                ancre = (dict(source=curseur.etat(), rng=rng.getstate(), trouves=trouves,
                              version_datasets=version_datasets) if curseur is not None else None)
                if ancre is not None:
                    try:
                        json.dumps(ancre)
                    except (TypeError, ValueError):
                        ancre = None
                textes = list(islice(source, taille))
                if not textes:
                    break
                rng.shuffle(textes)
                sft = getattr(args, "sft_masque", False)
                if sft:
                    (table, longueurs, octets), _ = encoder_sft(textes, self.bpe, args.context)
                    entrees, cibles = table.tokens, table.cibles
                else:
                    entrees, longueurs, octets = encoder_corpus(textes, self.bpe, args.context)
                    cibles = None
                trouves += len(entrees)
                for i, (seq, n, o) in enumerate(zip(entrees, longueurs.tolist(), octets.tolist(), strict=True)):
                    if debut_fenetres:
                        debut_fenetres -= 1
                        continue
                    en_attente.append((seq.clone(), cibles[i].clone() if sft else None, n, o))
                    # En rejeu, le curseur HF est consommé uniquement en fin de cycle.
                    # Ne jamais lire au-delà du dernier lot demandé.
                    groupe = min(10, pas_rejeu) if pas_rejeu is not None else 1
                    if len(en_attente) < groupe * args.batch_size:
                        continue
                    if groupe > 1:
                        en_attente.sort(key=lambda ligne: ligne[2])
                    departs = list(range(0, len(en_attente), args.batch_size))
                    if groupe > 1:
                        # RNG indépendant pour préserver le mélange du flux à la reprise.
                        random.Random(args.seed + pas_rejeu).shuffle(departs)
                    for debut in departs:
                        seqs, ys, ns, os = zip(*en_attente[debut:debut + args.batch_size], strict=True)
                        largeur = min(args.context, ((max(ns) + 7) // 8) * 8)
                        if sft:
                            pad = torch.nn.utils.rnn.pad_sequence
                            x = pad([seq[:min(largeur, n)] for seq, n in zip(seqs, ns, strict=True)],
                                    batch_first=True, padding_value=PAD).long()
                            y = pad([seq[1:min(largeur, n)+1] for seq, n in zip(ys, ns, strict=True)],
                                    batch_first=True, padding_value=PAD).long()
                        else:
                            lots = torch.stack(seqs)[:, :largeur + 1].long()
                            x, y = lots[:, :largeur], lots[:, 1:largeur+1]
                        lot = (x, y, sum(os), sum(ns))
                        if avec_etat:
                            etat = dict(ancre, dans_bloc=i+1) if ancre is not None else None
                            yield *lot, None, etat
                        else:
                            yield lot
                    en_attente.clear()
                    if pas_rejeu is not None:
                        pas_rejeu -= groupe
                        if not pas_rejeu:
                            return
                    if arret.is_set():
                        return
            if not trouves and not arret.is_set():
                raise ValueError("Aucune fenêtre d’entraînement encodable dans le flux Hugging Face.")

    def ouvrir(self, debut_fenetres, nombre=None, transfert=None, etat_hf=None, **options):
        return ouvrir_lots(lambda arret: islice(
            self.lots(arret, debut_fenetres, etat_hf, avec_etat=True), nombre), transfert, **options)


def meme_flux(ancien, courant):
    return {k: v for k, v in ancien.items() if k != "batch"} == {k: v for k, v in courant.items() if k != "batch"}


def curseur_flux(flux, progression, pas):
    if progression:
        ancien = progression["corpus"]
        courant = flux.identite_melange(forcer=True)
        if meme_flux(ancien, courant):
            return progression["fenetres"] if "fenetres" in progression else progression["lots"] * ancien["batch"]
        return 0
    return 0 if flux.identite_melange() is not None else pas * flux.args.batch_size


class RejeuLots:
    """Un bloc de lots encodés, réutilisable indépendamment du processus."""

    def __init__(self, dossier, plan):
        self.dossier = Path(dossier)
        self.plan = plan

    @classmethod
    def lire(cls, dossier):
        fichier = Path(dossier) / "plan.json"
        if fichier.is_file():
            return cls(dossier, json.loads(fichier.read_text(encoding="utf-8")))
        return None

    def fichier_lot(self, indice):
        return self.dossier / f"{indice:08d}.pt"

    def materialiser(self, flux, arret):
        if "debut_fenetres" in self.plan:
            debut = self.plan["debut_fenetres"]
            self.materialiser_lots(flux.identite_melange(forcer=True), lambda stop:
                flux.lots(stop, debut, self.plan.get("etat_hf"), avec_etat=True,
                          pas_rejeu=self.plan["pas"] if self.plan.get("tri_longueurs") else None), arret)
        else:
            self.materialiser_lots(flux.identite_melange(forcer=True), flux.lots, arret)

    def materialiser_lots(self, corpus, produire, arret):
        plan = self.plan
        if corpus != plan["corpus"]:
            raise ValueError("Le corpus, le contexte et le batch doivent correspondre au cycle interrompu.")
        if "tokens" in plan:
            return
        ecrire_atomique(self.dossier / "plan.json", plan, json_format=True)
        indice, tokens = 0, 0
        while indice < plan["pas"] and self.fichier_lot(indice).is_file():
            tokens += self.lire_lot(indice)[3]
            indice += 1
        if indice < plan["pas"] and not arret.is_set():
            depart = plan.get("debut_flux", 0)
            with closing(produire(arret)) as lots:
                for lot in islice(lots, depart + indice, depart + plan["pas"]):
                    ecrire_atomique(self.fichier_lot(indice), lot)
                    tokens += lot[3]
                    indice += 1
        if arret.is_set():
            return
        if indice != plan["pas"]:
            raise ValueError("Le bloc de rejeu est incomplet.")
        plan["tokens"] = tokens
        ecrire_atomique(self.dossier / "plan.json", plan, json_format=True)

    def lire_lot(self, indice):
        return torch.load(self.fichier_lot(indice), map_location="cpu", weights_only=True)

    def ouvrir(self, indice, nombre, transfert, **options):
        return ouvrir_lots(lambda arret: (
            self.lire_lot(i) for i in takewhile(lambda _: not arret.is_set(), range(indice, indice + nombre))
        ), transfert, **options)


def capacite_prefetch(args):
    # Trois paquets, plafonnés à 48 lots et ~256 Mio pour les entrées/cibles.
    taille = max(1, args.batch_size * (args.context + 1) * 16)
    libre = memoire_disponible()["libre"]
    budget = min(256 << 20, libre // 32 if libre is not None else 32 << 20)
    return max(1, min(48, 3 * args.refresh, budget // taille))


@contextmanager
def ouvrir_lots(produire_lots, transfert=None, *, capacite=2, suivi=None, annulation=None, signer=False):
    """Réserve CPU indépendante des deux copies CUDA anticipées."""
    arret, fin = Event(), object()
    ram = Queue(maxsize=max(1, capacite))
    sortie = Queue(maxsize=2) if transfert is not None else ram

    def publier(file, valeur):
        while not arret.is_set():
            try:
                file.put(valeur, timeout=.1)
                return
            except Full:
                continue

    def lire(file):
        while not arret.is_set():
            if annulation is not None and annulation.is_set():
                arret.set()
                return
            try:
                lot = file.get(timeout=.1)
            except Empty:
                continue
            if lot is fin:
                return
            if isinstance(lot, BaseException):
                raise lot
            yield lot

    def alimenter(file, source):
        try:
            for lot in source():
                if arret.is_set():
                    break
                publier(file, signer_lot(lot) if signer and file is ram else lot)
        except BaseException as exc:
            publier(file, exc)
        finally:
            publier(file, fin)

    def transferer():
        source=lire(ram)
        for lot in source:
            if arret.is_set():
                break
            if getattr(transfert,"adaptatif",False):
                # Sans attendre le prochain lot. Une seule file a accès à cette source.
                supplement=min(ram.qsize(),max(0,sortie.maxsize-1))
                groupe=[lot,*islice(source,supplement)]
                yield from transfert.preparer_groupe(groupe,suivi)
            else:
                yield transfert.preparer(lot)

    def consommer():
        for lot in lire(sortie):
            yield transfert.attendre(lot) if transfert is not None else lot

    if suivi is not None:
        suivi.file = ram
        if transfert is not None:
            suivi.file_cuda=sortie
    producteur = Thread(target=alimenter, args=(ram, lambda: produire_lots(arret)),
                        name="syncro-prefetch", daemon=True)
    copie = Thread(target=alimenter, args=(sortie, transferer), name="syncro-cuda", daemon=True)
    with transfert if transfert is not None else nullcontext():
        producteur.start()
        if transfert is not None:
            copie.start()
        try:
            yield consommer()
        finally:
            arret.set()
            if transfert is not None:
                copie.join()
            # Une requête réseau bloquée ne doit pas retarder la sauvegarde finale.
            producteur.join(timeout=1 if annulation is not None and annulation.is_set() else None)
            if suivi is not None:
                suivi.file = None
                if hasattr(suivi,"file_cuda"):
                    del suivi.file_cuda


class TransfertLotsCUDA:
    def __init__(self, device, transferer_entrees=True):
        self.device = device
        self.transferer_entrees = transferer_entrees
        self.actif = True

    def __enter__(self):
        self.flux = torch.cuda.Stream(device=self.device)
        return self

    def __exit__(self, *_):
        self.flux.synchronize()

    def preparer_groupe(self,lots,suivi):
        """Une copie par colonne de tenseurs, même si les longueurs varient."""
        if not self.actif:
            return [(lot,None) for lot in lots]
        try:
            with torch.cuda.device(self.device),torch.cuda.stream(self.flux):
                colonnes=[]
                for j in range(0 if self.transferer_entrees else 1,2):
                    ts=[lot[j] for lot in lots]
                    tailles=[t.numel() for t in ts]
                    tampon=torch.empty(sum(tailles),dtype=ts[0].dtype,pin_memory=True)
                    for tranche,t in zip(tampon.split(tailles),ts,strict=True):
                        tranche.view_as(t).copy_(t)
                    colonnes.append((j,tampon,tailles))
                if hasattr(self,"derniere_copie") and self.derniere_copie[1].query() and suivi:
                    avant,apres,n=self.derniere_copie
                    suivi.etat.update(copie_cuda_ms=round(avant.elapsed_time(apres),3),lots_copie=n)
                debut,pret=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                debut.record(self.flux)
                resultat=[list(lot) for lot in lots]
                for j,tampon,tailles in colonnes:
                    copie=tampon.to(self.device,non_blocking=True)
                    for lot,tranche in zip(resultat,copie.split(tailles),strict=True):
                        lot[j]=tranche.view_as(lot[j])
                pret.record(self.flux)
                self.derniere_copie=debut,pret,len(lots)
                return [(tuple(lot),pret) for lot in resultat]
        except torch.OutOfMemoryError:
            self.actif=False
            print("Transfert groupé suspendu, VRAM insuffisante.",flush=True)
            return [(lot,None) for lot in lots]

    def preparer(self, lot):
        if not self.actif:
            return lot, None
        x, y, *metriques = lot
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(self.flux):
                if self.transferer_entrees:
                    x = x.contiguous().pin_memory().to(self.device, non_blocking=True)
                y = y.contiguous().pin_memory().to(self.device, non_blocking=True)
                pret = torch.cuda.Event()
                pret.record(self.flux)
            return (x, y, *metriques), pret
        except torch.OutOfMemoryError:
            self.actif = False
            print("Préchargement CUDA suspendu : VRAM insuffisante. Transferts synchrones.", flush=True)
            return lot, None

    def attendre(self, paquet):
        lot, pret = paquet
        if pret is not None:
            flux_calcul = torch.cuda.current_stream(self.device)
            flux_calcul.wait_event(pret)
            for tenseur in lot[:2]:
                if tenseur.is_cuda:
                    tenseur.record_stream(flux_calcul)
        return lot


def cache_validation(dataset, config, split, colonne, lignes, seed, contexte, batch, sft, bpe):
    limite = min(max(128, 16 * batch), max(1, 4_000_000 // (contexte + 1)))
    cle = (1, dataset, config, split, colonne, lignes, seed, contexte, limite, sft, bpe.to_str())
    return limite, ".validation-" + hashlib.sha256(json.dumps(cle).encode()).hexdigest() + ".pt"


def preparer_flux(args, bpe):
    sft = getattr(args, "sft", None)
    if sft is None and (getattr(args, "finetune", None) or getattr(args, "resume_sft", False)):
        with closing(documents_flux(args, False)) as source:
            sft = any(est_conversation(texte) for texte in islice(source, 8))
    args.sft_masque = bool(sft)
    if bpe is None:
        taille_echantillon = min(4096, max(1, 2_000_000 // args.context))
        pondere = "=" in args.hf_dataset
        if pondere:
            # Un article long ne doit pas prendre la place de nombreux documents courts.
            echantillon = [texte[:args.context] for texte in islice(documents_flux(args, False), taille_echantillon)]
        else:
            echantillon = list(islice(fenetres(args, validation=False), taille_echantillon))
        if not echantillon:
            raise ValueError("Le flux doit contenir au moins deux lignes de texte utilisables.")
        bpe = apprendre_bpe(echantillon, args.out, args.vocab_size, octets=pondere)
    if [bpe.token_to_id(t) for t in ("[PAD]", "[BOS]", "[UNK]", "[EOS]")] != [PAD, BOS, UNK, EOS]:
        raise ValueError("Le tokenizer doit contenir les quatre symboles réservés.")
    limite, nom = cache_validation(args.hf_dataset, args.hf_config, args.hf_split, args.text_field,
                                   args.hf_rows, args.seed, args.context, args.batch_size, args.sft_masque, bpe)
    cache = args.out / nom
    origine = Path(args.resume) if getattr(args, "resume", None) else args.out
    precedent = (origine if origine.is_dir() else origine.parent) / nom
    val = None
    for fichier in dict.fromkeys((cache, precedent)):
        if not fichier.is_file():
            continue
        try:
            table, tailles, octets = torch.load(fichier, map_location="cpu", weights_only=True)
            if args.sft_masque:
                from donnees import CorpusSupervise
                table = CorpusSupervise(*table)
            val = table, tailles, octets
            print("Validation Hugging Face chargée depuis le cache local.", flush=True)
            break
        except (OSError, RuntimeError, ValueError, TypeError, EOFError, pickle.UnpicklingError):
            continue
    cache_valide = val is not None and fichier == cache
    if val is None:
        exemples = list(islice(fenetres(args, validation=True), limite))
        if args.sft_masque:
            val, stats = encoder_sft(exemples, bpe, args.context)
            print(f"SFT en flux · perte Assistant + [EOS] · {stats['exemples']} échanges de validation", flush=True)
        else:
            val = encoder_corpus(exemples, bpe, args.context)
        if not len(val[1]):
            raise ValueError("Aucune fenêtre de validation encodable dans le flux.")
    if not cache_valide:
        table, tailles, octets = val
        if args.sft_masque:
            table = (table.tokens, table.cibles)
        try:
            ecrire_atomique(cache, (table, tailles, octets))
        except OSError as exc:
            print(f"Cache de validation indisponible : {exc}", flush=True)
    idx = indices_validation(len(val[1]), args.batch_size)
    return ((FluxHF(args, bpe), None, None), val), bpe.get_vocab_size(), {"type": "bpe", "json": bpe.to_str()}, None, idx

def empreinte_lot(x, y):
    """Entrées et cibles ordonnées, y compris le masquage SFT et les limites de lot."""
    h = hashlib.sha256()
    for tenseur in (x, y):
        h.update(str(tuple(tenseur.shape)).encode())
        h.update(memoryview(tenseur.contiguous().numpy().astype("<i8", copy=False)).cast("B"))
    return h.digest()


def signer_lot(lot):
    # Avant toute copie CUDA. Conserver les emplacements des images et de l'état HF.
    return (*lot, *([None] * (6 - len(lot))), empreinte_lot(*lot[:2]))


def apercu_hf(options):
    if options.get("atelier_corpus"):
        from atelier_corpus import apercu
        return apercu(options)
    flux = options["streaming"] or "=" in options["hf_dataset"] or "," in options["hf_dataset"]
    limite = options["hf_rows"]
    if flux and limite:
        limite -= (limite + 9) // 10
    source = construire_flux_huggingface(options["hf_dataset"], options["hf_config"] or None,
        options["hf_split"], options["text_field"], options["seed"], False if flux else None, provenance=True)
    extraits = []
    for ligne in islice(source, min(5, limite) if options["hf_rows"] else 5):
        texte = ligne["texte"]
        extraits.append(dict(source=ligne["source"], texte=texte[:480], taille=len(texte),
                             sha256=hashlib.sha256(texte.encode()).hexdigest()))
    return dict(extraits=extraits, flux=bool(flux), seed=options["seed"])


if __name__ == "__main__":
    # Isoler le token de la machine et la lecture HF du processus Studio.
    import sys
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):
        resultat = apercu_hf(json.load(sys.stdin))
    print(json.dumps(resultat))
