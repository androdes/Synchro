"""Sauvegarde atomique, reprise de checkpoints et préparation du corpus."""
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from time import perf_counter
from pathlib import Path
import os
import torch

from config import champs_largeurs, CHAMPS_LARGEURS
from config import memoire_disponible, CHAMPS_REPARTITION, MODES, champs_repartition, repartition_etages
from optimiseurs import checkpoint_sft, type_optim, verifier_optim


def charger_token_reprise(model, poids):
    cible = model.token.weight
    if poids.shape == cible.shape:
        model.token.load_state_dict({"weight": poids})
    elif model.vision and poids.shape == (cible.size(0) - 1, cible.size(1)) and model.img_id == poids.size(0):
        with torch.no_grad():
            cible[:poids.size(0)].copy_(poids)
    else:
        raise ValueError(f"Vocabulaire de reprise incompatible : {tuple(poids.shape)} / {tuple(cible.shape)}.")


def greffe_vision(model, checkpoint):
    return model.vision and not checkpoint.get("vision", False)


def etat_rope(checkpoint):
    etat = dict(checkpoint["state"])
    position = etat.get("position.weight")
    if position is not None and position.shape == (checkpoint["contexte"], checkpoint["width"]):
        # Les anciens essais stockaient des positions absolues. Les blocs actuels utilisent RoPE.
        del etat["position.weight"]
    return etat


def charger_poids(model, checkpoint):
    greffe = greffe_vision(model, checkpoint)
    etat = etat_rope(checkpoint)
    if model.porte_contexte and not checkpoint.get("porte_contexte"):
        for nom, p in model.named_parameters():
            if nom.endswith(".porte"):
                etat[nom] = torch.zeros_like(p)
    if not greffe:
        model.load_state_dict(etat)
        return
    charger_token_reprise(model, etat.pop("token.weight"))
    manquants, inattendus = model.load_state_dict(etat, strict=False)
    attendus = {"token.weight", *(f"projecteur_vision.{nom}" for nom in model.projecteur_vision.state_dict())}
    if set(manquants) != attendus or inattendus:
        raise ValueError(f"Poids incompatibles à la reprise : {manquants}, {inattendus}.")


def metadata_finetune(source, mode):
    source = Path(source)
    meilleur = source / "meilleur.pt"
    base = chemin_checkpoint(source, mode)
    chemin = meilleur if meilleur.is_file() else base
    checkpoint = metadata(chemin, mode)
    champs = CHAMPS_INFERENCE[:-1] + CHAMPS_VISION
    config = {k: checkpoint[k] for k in champs if k in checkpoint}
    config["base_deja_sft"] = checkpoint_sft(checkpoint)
    if checkpoint.get("format"):
        return {**config, **{k: checkpoint[k] for k in ("format", "step", "eclats")}}
    if "state" in checkpoint:
        poids = checkpoint["state"]
    elif checkpoint and all(isinstance(t, torch.Tensor) for t in checkpoint.values()):
        poids = checkpoint
    else:
        raise ValueError(f"Aucun poids de modèle dans {chemin}.")
    originale = metadata(base, mode) if chemin != base and base.is_file() else None
    if not {"tokenizer", "vocab", "width", "contexte", "contexte_direct"} <= config.keys():
        if originale is None:
            raise ValueError("Le fine-tuning nécessite le tokenizer et la configuration du modèle de base.")
        config = {**{k: originale[k] for k in champs if k in originale}, **config}
    if originale is not None:
        config["base_deja_sft"] |= checkpoint_sft(originale)
    return dict(config, state=poids)


def extraire_etage0(source, mode):
    """Lit seulement les poids du premier étage, avec sa table et sa norme."""
    source = Path(source)
    candidats = (chemin_checkpoint(source, nom) for nom in dict.fromkeys((mode, *MODES)))
    chemin = next((p for p in candidats if p.is_file()), None)
    if chemin is None:
        raise ValueError(f"Aucun checkpoint dans {source}.")
    ckpt = metadata(chemin, mode)
    if ckpt.get("vision"):
        raise ValueError("La greffe de l’étage 0 prend en charge les checkpoints texte.")
    if not {"tokenizer", "vocab", "width", "contexte", "contexte_direct"} <= ckpt.keys():
        raise ValueError("La greffe nécessite un checkpoint Syncro complet avec tokenizer.")
    couches, experts, seuils = repartition_etages(ckpt.get("layers", 4), ckpt.get("etages", 2),
        ckpt.get("experts", 0), ckpt.get("top_k", 2), **champs_repartition(ckpt))
    if ckpt.get("format"):
        poids = lire_eclat(chemin, ckpt["eclats"][0], 0, None)
        etat = poids_etage(poids, 0)
    else:
        etat = {k: v for k, v in ckpt["state"].items()
                if k.startswith(("token.", "etages.0.", "normes_sortie.0."))}
    config = {k: ckpt[k] for k in ("tokenizer", "vocab", "width", "contexte", "contexte_direct")}
    return dict(config, **champs_largeurs(ckpt), attention_config=ckpt.get("attention_config"), couches=couches[0], experts=experts[0], top_k=seuils[0],
                partage=ckpt.get("partage", False), state=etat,
                origine=dict(checkpoint=str(chemin.resolve()), pas=ckpt.get("step")))


def profil_extension_etages(ckpt, couches=None, experts=None, seuils=None):
    etages = ckpt.get("etages", 2)
    if ckpt.get("vision") or ckpt.get("format") or etages >= 32:
        raise ValueError("L’ajout nécessite un checkpoint texte monolithique de moins de 32 étages.")
    prefixe = repartition_etages(ckpt.get("layers", 4), etages, ckpt.get("experts", 0),
                                  ckpt.get("top_k", 2), **champs_repartition(ckpt))
    profils = []
    for origine, demande in zip(prefixe, (couches, experts, seuils), strict=True):
        profil = (*origine, origine[-1]) if demande is None else tuple(demande)
        if len(profil) != etages + 1 or profil[:-1] != origine:
            raise ValueError("Ajoute exactement un étage en conservant la répartition des étages existants.")
        profils.append(profil)
    couches, experts, seuils = profils
    if sum(couches) > 128 or max(experts) > 128:
        raise ValueError("L’extension accepte jusqu’à 128 couches au total et 128 experts par étage.")
    return repartition_etages(sum(couches), etages + 1, max(experts), ckpt.get("top_k", 2), couches, experts, seuils)


def charger_extension_etages(model, etat, etage):
    prefixes = (f"etages.{etage}.", f"normes_sortie.{etage}.")
    nouveaux = {k for k in model.state_dict() if k.startswith(prefixes)}
    if set(etat) != set(model.state_dict()) - nouveaux:
        raise ValueError("Les poids source ne correspondent pas aux étages à conserver.")
    model.load_state_dict(etat, strict=False, assign=True)
    model.poids_prefixe_exacts = True


def charger_reprise(args, mode, model, opt):
    ckpt = metadata(args.resume, mode)
    if ckpt.get("format"):
        raise ValueError("Reprends ce manifest avec --worker.")
    greffe = greffe_vision(model, ckpt)
    etage = getattr(args, "etage_actif", -1)
    recette = ckpt.get("recette_run", {})
    if (etage > 0 and ckpt.get("etage_actif") == etage and
            recette.get("consolidation_effective", recette.get("consolidation", 0))):
        model.etages[etage-1].float()
        model.poids_prefixe_exacts = True
    if (ckpt.get("extension_etages") or getattr(args,"prefixe_bits",0)) and etage >= 0:
        model.poids_prefixe_exacts = True
        charger_poids(model, ckpt)
        etat = etat_rope(ckpt)
        if model.porte_contexte and not ckpt.get("porte_contexte"):
            etat.update({k: p.detach() for k, p in model.named_parameters() if k.endswith(".porte")})
        model.charger_modules_geles(etat)
    else:
        charger_poids(model, ckpt)
    meme_phase = ckpt.get("etage_actif", -1) == etage
    args.debut_phase = ckpt.get("debut_phase", 0) if meme_phase else ckpt.get("step", 0)
    args.calendrier_lr_repris = ckpt.get("calendrier_lr") if meme_phase else None
    args.optimiseurs_cycle = {}
    if etage >= 0 and getattr(args, "cycle_etages", False) and not greffe:
        args.optimiseurs_cycle.update(ckpt.get("optimiseurs_cycle", {}))
        etage_precedent = ckpt.get("etage_actif", -1)
        if etage_precedent >= 0 and "opt_state" in ckpt:
            args.optimiseurs_cycle[etage_precedent] = (ckpt["opt_state"], ckpt.get("optim_type", "AdamW"))
    etat_optim = ((ckpt["opt_state"], ckpt.get("optim_type", "AdamW"))
                 if meme_phase and "opt_state" in ckpt else args.optimiseurs_cycle.get(etage))
    args.optimiseurs_cycle.pop(etage, None)
    if etat_optim is not None and not greffe and len(etat_rope(ckpt)) == len(ckpt["state"]):
        verifier_optim(opt, etat_optim[1])
        # Les portes sont toujours placées après les anciens paramètres.
        etat_opt = etat_optim[0]
        if model.porte_contexte and "parts" not in etat_opt:
            ids = etat_opt["param_groups"][0]["params"]
            n = len(opt.param_groups[0]["params"])
            portes = sum(k.endswith(".porte") and p.requires_grad for k, p in model.named_parameters())
            if len(ids) + portes == n:
                ids.extend(range(len(ids), n))
        opt.load_state_dict(etat_opt)
        args.lr_optimiseur_repris = opt.param_groups[0]["lr"]
    step_dep = ckpt.get("step", 0)
    hist = list(ckpt.get("history", []))
    tok_dep = ckpt.get("train_tokens")
    jf = Path(args.resume) / f"{mode}.json"
    if (not hist or tok_dep is None) and jf.is_file():
        meta = json.loads(jf.read_text())
        if not hist:
            hist = list(meta.get("history", []))
            step_dep = step_dep or meta.get("step", 0)
        if tok_dep is None and meta.get("step", step_dep) == step_dep:
            tok_dep = meta.get("train_tokens")
    tok_dep = tok_dep or 0
    temps = hist[-1].get("seconds", 0.0) if hist else 0.0
    oct_dep = hist[-1].get("octets", 0) if hist else 0
    if hist and not step_dep:
        step_dep = hist[-1].get("step", 0)
    return step_dep, oct_dep, tok_dep, hist, temps

def tenseurs_etat(objet, vus):
    if id(objet) in vus:
        return
    if isinstance(objet, torch.Tensor):
        vus[id(objet)] = objet
    elif isinstance(objet, (list, tuple, dict)):
        for valeur in objet.values() if isinstance(objet, dict) else objet:
            tenseurs_etat(valeur, vus)


def ecrire_checkpoint(dossier, mode, checkpoint, result):
    debut = perf_counter()
    historique = checkpoint.get("history") or []
    suivi = historique[-1].get("suivi_sft") if historique else None
    if checkpoint.get("sft_masque") and suivi and suivi["pas"] == checkpoint["step"]:
        meilleur = {k:v for k,v in checkpoint.items() if k not in ("opt_state", "optimiseurs_cycle", "jury_continu")}
        ecrire_atomique(dossier / "meilleur.pt", meilleur)
    ecrire_atomique(dossier / f"{mode}.pt", checkpoint)
    ecrire_atomique(dossier / f"{mode}.json", result, json_format=True)
    from suivi_collectif import publier_checkpoint
    publier_checkpoint(dossier / f"{mode}.pt", mode, checkpoint["step"],etat=checkpoint.get("jury_continu"))
    print(f"SAUVEGARDE {mode} {checkpoint['step']}", flush=True)
    return perf_counter() - debut


class Sauvegardes:
    """Une seule image CPU en vol. Toute erreur d’écriture remonte au producteur."""
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="syncro-disque")
        self.future = None
        self.duree = None
        self.copie = None

    def verifier(self, attendre=False):
        if self.future is not None and (attendre or self.future.done()):
            future, self.future = self.future, None
            self.duree = future.result()

    def lancer(self, dossier, mode, checkpoint, result):
        self.verifier(attendre=True)
        tenseurs = {}
        tenseurs_etat(checkpoint, tenseurs)
        taille = sum(t.numel()*t.element_size() for t in tenseurs.values())
        libre = memoire_disponible()["libre"]
        if libre is None or libre < 2 * taille + (1 << 30):
            print("RAM limitée · sauvegarde synchrone", flush=True)
            self.copie = None
            self.duree = ecrire_checkpoint(dossier, mode, checkpoint, result)
            return
        debut = perf_counter()
        # deepcopy conserve l’alias entre historique et métadonnées. Aucun tenseur
        # de l’optimiseur, même déjà sur CPU, ne doit rester partagé avec le run.
        memo = {k: t.detach().to("cpu", copy=True) for k, t in tenseurs.items()}
        image, bilan = deepcopy((checkpoint, result), memo)
        self.copie = perf_counter() - debut
        self.future = self.pool.submit(ecrire_checkpoint, dossier, mode, image, bilan)

    def fermer(self):
        try:
            self.verifier(attendre=True)
        finally:
            self.pool.shutdown(wait=True)


def sauver_run(args, mode, model, opt, tokenizer_config, vocab, step, total_steps,
               octets_totaux, tokens_totaux, nb_octets_val, val_tailles, val_idx, temps, histoire, sauvegardes=None, controleur=None):
    result = metriques(args, mode, vocab, step, total_steps, octets_totaux, tokens_totaux,
                       nb_octets_val, val_tailles[val_idx].sum().item(), temps, histoire,
                       sum(p.numel() for p in model.parameters()))
    result["recette_run"]["optimiseur"] = type_optim(opt)
    checkpoint = dict(attention_config=getattr(model,"attention_config",{}), state=model.state_dict(), opt_state=opt.state_dict(), optim_type=type_optim(opt),
                calendrier_lr=getattr(args, "calendrier_lr", None),
                optimiseurs_cycle=getattr(args, "optimiseurs_cycle", {}),
                **({"fenetres_locales_vues": args.fenetres_locales_vues}
                   if hasattr(args, "fenetres_locales_vues") else {}),
                step=step, train_tokens=tokens_totaux, history=histoire,
                **{k: result[k] for k in ("recette_run", "progression_flux", "finetune", "greffe_etage0", "extension_etages", "etage_actif", "debut_phase", "sft_masque", "fenetres_sft_vues") if k in result},
                tokenizer=tokenizer_config, vocab=vocab, contexte=args.context, width=args.width,
                contexte_direct=model.contexte_direct, porte_contexte=model.porte_contexte, layers=args.layers, etages=args.etages,
                experts=args.experts, top_k=args.top_k, partage=getattr(args, "partage", False),
                **champs_largeurs(args), **champs_repartition(args), **model.configuration_vision())

    if getattr(model,"jury_continu",None):
        checkpoint["jury_continu"]=model.jury_continu.etat()
    if controleur:
        checkpoint["controleur_sortie"] = controleur
    if getattr(args, "etage_actif", -1) >= 0:
        result["params_entrainement"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    result.update(model.configuration_vision())
    result["porte_contexte"] = model.porte_contexte
    if model.porte_contexte:
        result["coefficients_contexte"] = [float(e[0].porte.detach().float().sigmoid().item()) for e in list(model.etages)[1:]]
    if sauvegardes is None:
        ecrire_checkpoint(args.out, mode, checkpoint, result)
    else:
        sauvegardes.lancer(args.out, mode, checkpoint, result)


def chemin_checkpoint(dossier, mode):
    dossier = Path(dossier)
    if dossier.is_file():
        return dossier
    for fichier in (dossier / "manifest.json", dossier / mode / "manifest.json"):
        if fichier.is_file() and lire_manifest(fichier)["mode"] == mode:
            return fichier
    return dossier / f"{mode}.pt"


def lire_manifest(chemin):
    meta = json.loads(chemin.read_text(encoding="utf-8"))
    if meta.get("format") != "syncro-etages-v1":
        raise ValueError(f"Format de manifest inconnu : {chemin}")
    if len(meta["eclats"]) != meta["etages"]:
        raise ValueError("Nombre d’éclats incohérent.")
    return meta


def metadata(dossier, mode):
    chemin = chemin_checkpoint(dossier, mode)
    if chemin.suffix == ".json":
        return lire_manifest(chemin)
    return torch.load(chemin, map_location="cpu", weights_only=True, mmap=os.name != "nt")


def ecrire_atomique(chemin, contenu, *, json_format=False):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_name(chemin.name + ".tmp")
    try:
        if json_format:
            temporaire.write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")
        else:
            torch.save(contenu, temporaire)
        temporaire.replace(chemin)
    finally:
        temporaire.unlink(missing_ok=True)


def poids_etage(eclat, i):
    poids = {f"{prefixe}.{i}.{nom}": t
             for prefixe, champ in (("etages", "bloc"), ("normes_sortie", "norme"))
             for nom, t in eclat[champ].items()}
    if i == 0:
        poids.update({f"token.{nom}": t for nom, t in eclat["token"].items()})
        poids.update({f"projecteur_vision.{nom}": t for nom, t in eclat.get("projecteur_vision", {}).items()})
    return poids


CHAMPS_INFERENCE = ("tokenizer", "vocab", "contexte", "width", "contexte_direct",
                    "layers", "etages", "experts", "top_k", "partage", "porte_contexte", *CHAMPS_REPARTITION, *CHAMPS_LARGEURS, "attention_config", "step")

CHAMPS_VISION = ("vision", "dim_vision", "img_id", "encodeur_vision", "revision_vision", "patchs_vision")


def lire_eclat(manifest, info, i, temporaire):
    chemin = manifest.parent / info["path"]
    if i > 0 and not chemin.is_file():
        from transport_etages import telecharger_eclat
        chemin = temporaire / f"distant_{i}.pt"
        telecharger_eclat(info["url"], info, chemin)
    eclat = torch.load(chemin, map_location="cpu", weights_only=True, mmap=os.name != "nt")
    if (eclat["etage"], eclat["step"]) != (i, info["step"]):
        raise ValueError(f"Éclat {i} désynchronisé.")
    return eclat


def etat_eclate(manifest, meta, temporaire):
    etat = {}
    for i, info in enumerate(meta["eclats"]):
        etat.update(poids_etage(lire_eclat(manifest, info, i, temporaire), i))
    return etat


def assembler(manifest, destination):
    from tempfile import TemporaryDirectory

    meta = lire_manifest(manifest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="syncro-", dir=destination.parent) as dossier:
        temporaire = Path(dossier)
        etat = {}
        for i, info in enumerate(meta["eclats"]):
            eclat = lire_eclat(manifest, info, i, temporaire)
            # Convertit un tenseur à la fois sur disque, puis mappe le résultat.
            for j, (nom, t) in enumerate(poids_etage(eclat, i).items()):
                if t.is_floating_point() and t.dtype != torch.bfloat16:
                    fichier = temporaire / f"bf16_{i}_{j}.bin"
                    fichier.touch()
                    with fichier.open("r+b") as flux:
                        flux.truncate(t.numel() * 2)
                    poids = torch.from_file(str(fichier), shared=True, size=t.numel(), dtype=torch.bfloat16)
                    poids.view(t.shape).copy_(t)
                    etat[nom] = poids.view(t.shape)
                else:
                    etat[nom] = t
            del eclat
        champs = dict(meta, partage=meta.get("partage", False))
        ecrire_atomique(destination, dict(state=etat, **{k: champs[k] for k in CHAMPS_INFERENCE + CHAMPS_VISION + ("controleur_sortie", "progression_flux", "sft_masque", "fenetres_sft_vues") if k in champs}))


def sauver_eclate(args, mode, model, opt, pipeline, result, tokenizer, vocab):
    if "recette_run" in result:
        result["recette_run"]["optimiseur"] = type_optim(opt)
    step = result["step"]
    dossier = args.out if len(args.modes) == 1 else args.out / mode
    distant = pipeline.sauvegarder(step)
    chemin = Path("eclats") / pipeline.run / str(step) / "etage_0.pt"
    maitre = dict(
        etage=0, step=step, token=model.token.state_dict(), bloc=model.etages[0].state_dict(),
        norme=model.normes_sortie[0].state_dict(), optim=opt.state_dict(), optim_type=type_optim(opt),
    )
    if model.vision:
        maitre["projecteur_vision"] = model.projecteur_vision.state_dict()
    ecrire_atomique(dossier / chemin, maitre)
    manifeste = dict(result, format="syncro-etages-v1", tokenizer=tokenizer, vocab=vocab,
                     contexte_direct=model.contexte_direct, **model.configuration_vision(),
                     eclats=[{"path": str(chemin), "step": step}, *distant])
    ecrire_atomique(dossier / "manifest.json", manifeste, json_format=True)


def recette_run(args, objectif):
    def chemin(nom):
        valeur = getattr(args, nom, None)
        return str(Path(valeur).resolve()) if valeur else ""

    hf = getattr(args, "hf_dataset", None) or ""
    train = chemin("train_file") if not hf else ""
    return dict(
        efficacite=getattr(args,"efficacite",None),
        batch=args.batch_size, lr=args.lr, lr_auto=bool(getattr(args, "lr_auto", False)),
        pas=getattr(args, "budget_cycle", args.steps), objectif=objectif, report=args.report, refresh=args.refresh,
        device=args.device, workers=", ".join(getattr(args, "worker", [])),
        kernels=getattr(args,"kernels",None), attention_config=getattr(args,"attention_config",None), moteur=getattr(args,"moteur","adamw"),
        prefixe_bits=getattr(args,"prefixe_bits",0), liberer=getattr(args,"liberer",False),
        adam8bit=bool(getattr(args, "adam8bit", False)),
        checkpointing=bool(getattr(args, "gradient_checkpointing", False)),
        compile=bool(getattr(args, "compile", False)), prefetch=bool(getattr(args, "prefetch", False)),
        offload=bool(getattr(args, "offload", False)), vision=bool(getattr(args, "vision", False)),
        geler_llm=bool(getattr(args, "geler_llm", False)),
        etage_actif=getattr(args, "etage_actif", -1), cycle_etages=bool(getattr(args, "cycle_etages", False)),
        porte_contexte=getattr(args, "porte_contexte", False), consolidation=getattr(args, "consolidation", None),
        controleur_auto=getattr(args, "controleur_auto", False),
        cycle_memes_lots=bool(getattr(args, "cycle_memes_lots", False)),
        cycle_sft_passages=getattr(args, "cycle_sft", None), seed=args.seed,
        data=chemin("data") if not hf and not train else "", train_file=train,
        profondeur=getattr(args,"profondeur",1), auxiliaire=getattr(args,"auxiliaire",0.), rotation=getattr(args,"rotation",False),
        recits=getattr(args,"recits",None),experience=getattr(args,"experience",None), collectif=getattr(args,"collectif",None), atelier_corpus=getattr(args,"atelier_corpus",None), val_file=chemin("val_file") if train else "", hf_dataset=hf,
        hf_config=getattr(args, "hf_config", None) or "", hf_split=getattr(args, "hf_split", "train"),
        hf_rows=getattr(args, "hf_rows", 0), text_field=getattr(args, "text_field", "text"),
        streaming=bool(hf and getattr(args, "streaming", False)),
    )


def metriques(args, mode, vocab, step, total_steps, octets_totaux, tokens_totaux,
              nb_octets_val, nb_tokens_val, temps, histoire, nb_params):
    result = dict(attention_config=getattr(args,"attention_config",None), mode=mode, refresh=args.refresh, seed=args.seed, vocab=vocab, width=args.width,
                  recette_run=recette_run(args, total_steps),
                  contexte=args.context, layers=args.layers, etages=args.etages, experts=args.experts,
                  **champs_largeurs(args), **champs_repartition(args),
                  top_k=args.top_k, partage=getattr(args, "partage", False),
                  gradient_checkpointing=getattr(args, "gradient_checkpointing", False),
                  batch_size=args.batch_size, lr=args.lr, step=step,
                  arrete=step < total_steps, resume=str(args.resume) if args.resume else None,
                  params_generation=nb_params,
                  params_entrainement=nb_params,
                  validation_octets=nb_octets_val, train_octets=octets_totaux, seconds=temps,
                  octets_par_sec=octets_totaux / temps if temps > 0 else 0.0,
                  validation_tokens=nb_tokens_val, train_tokens=tokens_totaux, history=histoire)
    if getattr(args, "debut_consolidation", None) is not None:
        result["recette_run"]["consolidation_effective"] = step >= args.debut_consolidation
    if getattr(args, "sft_masque", False):
        result.update(sft_masque=True, fenetres_sft_vues=getattr(args, "fenetres_sft_vues", 0))
    if getattr(args, "provenance_greffe", None) is not None:
        result["greffe_etage0"] = args.provenance_greffe
    if getattr(args, "provenance_extension_etages", None) is not None:
        result["extension_etages"] = args.provenance_extension_etages
    if getattr(args, "etage_actif", -1) >= 0:
        result.update(etage_actif=args.etage_actif, debut_phase=getattr(args, "debut_phase", 0))
    if getattr(args, "progression_flux", None) is not None:
        result["progression_flux"] = args.progression_flux
    if getattr(args, "finetune", None) is not None:
        result["finetune"] = str(args.finetune)
    elif getattr(args, "provenance_finetune", None):
        result["finetune"] = args.provenance_finetune
    return result
