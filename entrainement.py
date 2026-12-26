"""Boucle d'entraînement sur N étages (en VRAM ou séquentiel RAM <-> VRAM)."""
import json
import hashlib
import math
import signal
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from contextlib import nullcontext
from itertools import islice
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from uuid import uuid4
import os
import torch

from config import champs_largeurs
from config import ESSAIS, PAD, RESULTATS, champs_repartition
from donnees import CorpusSupervise, construire_lot, images_lot, indices_sft, plan, preparer_donnees
from controleur_run import SuiviDirect
import controleur_sortie as sortie
from flux_donnees import empreinte_lot, signer_lot, capacite_prefetch, FluxHF, RejeuLots, TransfertLotsCUDA, curseur_flux, meme_flux, ouvrir_lots
from modele import Modele, compiler_etages, entrainer_etage, verifier_phase
from optimiseurs import adamw, checkpoint_sft, deplacer_moments, modules_residents, verifier_optim
from sauvegarde import (
    Sauvegardes,
    charger_extension_etages, charger_poids, charger_reprise, charger_token_reprise, chemin_checkpoint, ecrire_atomique, etat_eclate, etat_rope,
    greffe_vision, metadata, metadata_finetune, metriques, sauver_eclate, sauver_run,
)
from validation import entropie_supervisee, supervision, synchroniser, valider, valider_distant

def protection_sft(args, phase):
    """Uniquement une adaptation conversationnelle locale, jamais un pré-entraînement."""
    return bool(getattr(args, "sft_masque", False)
                and (getattr(args, "finetune", None) or getattr(args, "resume_sft", False))
                and phase == -1 and not getattr(args, "worker", None)
                and not getattr(args, "vision", False) and not getattr(args, "cycle_sft_passages", None)
                and not getattr(args, "efficacite", None))


def suivre_sft(row, precedent):
    score = row["validation_bpb"]
    if not math.isfinite(score):
        raise ValueError("Validation SFT non finie, vérifie le taux d’apprentissage.")
    avant = precedent.get("suivi_sft") if precedent.get("empreintes", {}).get("validation") == row["empreintes"]["validation"] else None
    if not avant or score < avant["bpb"]:
        return dict(bpb=score, pas=row["step"], sans_gain=0, arret=False)
    attente = avant["sans_gain"] + 1
    return dict(bpb=avant["bpb"], pas=avant["pas"], sans_gain=attente, arret=attente >= 3)


def _lr(step, total_steps, lr_base):
    return lr_base * min(step / 100, 1.0) * (0.25 + 0.75 * (1 + math.cos(math.pi * step / total_steps)) / 2)

def _lr_reprise(pas, nombre, lr_precedent, lr_base):
    plafond = min(lr_precedent, lr_base)
    plancher = min(plafond, .25 * lr_base)
    avancement = (pas - 1) / max(1, nombre - 1)
    return plancher + (plafond - plancher) * (1 + math.cos(math.pi * avancement)) / 2



def pic_consolidation(model, etage, args):
    """Ordre de grandeur du pic de la paire, avec checkpointing du voisin."""
    d = args.width
    tokens = args.batch_size * args.context
    vocab = model.token.num_embeddings
    tranche = max(256, min(1024, (128 * 1024**2) // (4 * vocab)))
    pic = 6 * vocab * d + 16 * min(tranche, tokens) * vocab + tokens * (32 + 8*d)
    for i in (etage - 1, etage):
        actif = i == etage
        parametres = sum(p.numel() for p in model.etages[i].parameters()) + 2*d
        moments = (2 if args.adam8bit else 8) if actif else 0
        pic += parametres * (10 + moments)
        e, couches = model.experts_etages[i], model.couches_etages[i]
        k = min(e, model.top_k_etages[i])
        tetes = model.etages[i][0].n_heads
        mlp = 20*k*model.largeurs_experts[i]/(3*d) + (6*model.largeurs_partages[i]/d if args.partage else 0) if e else 14
        bloc = tokens * (24*d + 4*tetes + d*(12+mlp) + 12*e + 16*k)
        pic += bloc + 4*tokens*d*(couches-1) if not actif or args.gradient_checkpointing else bloc*couches
    return pic


def plan_consolidation(args, model, phase, device):
    budget = getattr(args, "budget_cycle", None)
    if phase <= 0 or budget is None:
        return 0
    manuel = getattr(args, "consolidation", None)
    if manuel is not None:
        if not 0 <= manuel <= budget:
            raise ValueError(f"Consolidation attendue entre 0 et {budget} pas par étage.")
        return min(manuel, args.steps)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        libre, _ = torch.cuda.mem_get_info(device)
        pic = pic_consolidation(model, phase, args)
        if pic > .85 * libre:
            print(f"Consolidation auto E{phase-1} + E{phase} ignorée · pic estimé {pic/2**30:.2f} Gio "
                  f"pour {libre/2**30:.2f} Gio libres (marge 15 %).", flush=True)
            return 0
    return min(args.steps, max(1, (budget + 10) // 20))


def entrainer_paquet_phase(model, paquet, etage, device, opt, args, premier_pas, lr_du_pas, suivi=None, observer_perte=None):
    debut_joint = getattr(args, "debut_consolidation", None)
    if debut_joint and premier_pas < debut_joint < premier_pas + len(paquet):
        coupure = debut_joint - premier_pas
        return (entrainer_paquet_phase(model, paquet[:coupure], etage, device, opt, args, premier_pas, lr_du_pas, suivi, observer_perte)
                + entrainer_paquet_phase(model, paquet[coupure:], etage, device, opt, args, debut_joint, lr_du_pas, suivi, observer_perte))
    joint = bool(debut_joint and premier_pas >= debut_joint and etage > 0)
    premier = etage - int(joint)
    bloc, norme = model.etages[etage], model.normes_sortie[etage]
    if suivi:
        suivi.actualiser("Calcul du préfixe", etage=premier)
    jury = getattr(model,"jury_continu",None)
    observer = (lambda i,k,h: jury.prendre(model,k,i,h,paquet[k][1])) if jury else None
    prefixe = model.prefixe_phase([lot[0] for lot in paquet], premier, device, observer=observer)
    routeurs = model.routeurs(etage)
    somme_routage = torch.zeros((), device=device)
    modules = (model.token, bloc, norme)
    if joint:
        precedent = model.etages[premier]
        precedent.float().train().requires_grad_(True)
        modules += (precedent,)
        routeurs += model.routeurs(premier)
        model.poids_prefixe_exacts = True
        if premier_pas == debut_joint:
            print(f"Consolidation E{premier} + E{etage} au pas {premier_pas}", flush=True)
    with modules_residents(modules, device, opt):
        # SGD sans moments pour le voisin, sans doubler la mémoire de l’optimiseur.
        voisin = torch.optim.SGD(precedent.parameters(), lr=0.) if joint else None
        try:
            for i, (x, y, *_) in enumerate(paquet):
                if suivi:
                    suivi.actualiser("Consolidation" if joint else "Entraînement", etage=etage,
                                     lot=i+1, taille_paquet=len(paquet))
                for groupe in opt.param_groups:
                    groupe["lr"] = lr_du_pas(premier_pas + i)
                x = x.to(device) if premier == 0 else x
                y = y.to(device)
                for r in routeurs:
                    r.actifs = (y != PAD)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    if joint:
                        voisin.zero_grad(set_to_none=True)
                        if premier == 0:
                            contexte = h = model.token(x)
                        else:
                            contexte, relais = prefixe[i]
                            contexte = contexte.to(device)
                            h = model.entree_etage(premier, relais.to(device, dtype=torch.float32), contexte)
                        h, auxiliaire = entrainer_etage(precedent, h, True)
                        if jury:
                            jury.prendre(model,i,premier,h,y)
                        h = model.entree_etage(etage, h, contexte)
                    else:
                        h = model.entree_phase(x, etage, *prefixe[i])
                    prefixe[i] = None
                    sortie, routage = entrainer_etage(bloc, h, getattr(args, "gradient_checkpointing", False))
                    loss = entropie_supervisee(sortie, supervision(y, device), norme, model.token.weight)
                if observer_perte is not None:
                    observer_perte(etage,loss)
                (loss + .01 * (routage + auxiliaire if joint else routage)).backward()
                if jury:
                    jury.prendre(model,i,etage,sortie,y)
                    jury.apprendre(model,i)
                if joint:
                    voisin.param_groups[0]["lr"] = .5 * lr_du_pas(premier_pas + i)
                    voisin.step()
                opt.step()
                somme_routage += routage.detach()
        finally:
            if joint:
                voisin.zero_grad(set_to_none=True)
                precedent.eval().requires_grad_(False)
            opt.zero_grad(set_to_none=True)
            for r in routeurs:
                r.actifs = None
    return somme_routage


def entrainer(mode, donnees, vocab, tokenizer_config, indices, val_idx, args, arret):
    device = torch.device(args.device)
    phase = verifier_phase(args)
    couture = getattr(args, "couture", False)
    if couture and (args.etages < 2 or args.vision or getattr(args, "resume_sft", False)):
        raise ValueError("Couture · choisis une base texte multi-étages avant SFT.")
    args.debut_phase = 0
    args.lr_optimiseur_repris = None
    args.calendrier_lr_repris = None
    args.optimiseurs_cycle = {}
    workers = getattr(args, "worker", [])
    offload = getattr(args, "offload", False) and not workers and device.type == "cuda"
    torch.manual_seed(args.seed)
    (train, train_tailles, train_octets), (val, val_tailles, val_octets) = donnees
    echantillon_val = torch.cat(tuple(val_idx))
    nb_octets_val = val_octets[echantillon_val].sum().item()
    sft_masque = getattr(args, "sft_masque", False)
    nb_tokens_val = int((val.cibles[echantillon_val] != PAD).sum()) if sft_masque and isinstance(val, CorpusSupervise) else val_tailles[echantillon_val].sum().item()
    val_lots = plan(val_tailles, val_idx, val.device, args.context)
    if workers and len(workers) != args.etages - 1:
        raise ValueError("Il faut une URL --worker par étage distant du modèle.")
    finetune = getattr(args, "finetune", None)
    base = metadata_finetune(finetune, mode) if finetune else None
    greffe_etage0 = getattr(args, "initialisation_etage0", None)
    extension_etages = getattr(args, "initialisation_extension", None)
    args.partage = getattr(args, "partage", not bool(args.resume or finetune))
    source_config = base or greffe_etage0 or extension_etages
    origine = metadata(args.resume,mode) if args.resume else source_config or {}
    ancien = origine.get("attention_config") or {}
    if getattr(args,"attention_config",None) is None:
        args.attention_config = ancien
    if origine and args.attention_config.get("kv_heads",0) != ancien.get("kv_heads",0):
        raise ValueError("Le nombre de têtes KV est fixé à la création du modèle.")
    del origine
    if workers and (args.attention_config or getattr(args,"moteur","adamw")!="adamw" or getattr(args,"liberer",False)):
        raise ValueError("Les options expérimentales nécessitent des étages locaux.")
    if workers and getattr(args, "porte_contexte", False):
        raise ValueError("Les portes apprises nécessitent des étages locaux.")
    with torch.device("meta" if phase >= 0 else "cpu" if offload else device):
        model = Modele(vocab, args.context, attention_config=args.attention_config, width=args.width, contexte_direct=source_config["contexte_direct"] if source_config is not None else (mode != "sans"),
                       layers=args.layers, etages=args.etages, experts=args.experts, top_k=args.top_k,
                       porte_contexte=getattr(args, "porte_contexte", False), premier_seul=bool(workers), partage=args.partage,
                       vision=getattr(args, "vision", False), img_id=getattr(args, "img_id", None),
                       **champs_repartition(args), **champs_largeurs(args))

    if phase >= 0:
        model.preparer_phase(phase)

    if extension_etages is not None:
        charger_extension_etages(model, extension_etages["state"], phase)
        del args.initialisation_extension, extension_etages, source_config
        print(f"Étages E0 à E{phase-1} conservés et gelés · entraînement de E{phase}.", flush=True)

    if greffe_etage0 is not None:
        etat = greffe_etage0["state"]
        for prefixe, module in (("token.", model.token), ("etages.0.", model.etages[0]),
                                ("normes_sortie.0.", model.normes_sortie[0])):
            module.load_state_dict({k[len(prefixe):]: v for k, v in etat.items() if k.startswith(prefixe)})
        print("Étage 0, embeddings et norme importés. Étages supérieurs initialisés, pas et optimiseur neufs.", flush=True)

    geler_llm = getattr(args, "geler_llm", False)
    if geler_llm:
        model.requires_grad_(False)
        model.projecteur_vision.requires_grad_(True)
    if offload and model.vision:
        model.projecteur_vision.to(device)

    reprise = None
    if base is not None:
        if base.get("format"):
            manifeste = chemin_checkpoint(finetune, mode)
            with TemporaryDirectory(prefix="syncro-finetune-") as tmp:
                etat = etat_eclate(manifeste, base, Path(tmp))
        else:
            etat = etat_rope(base)
        if workers:
            # La topologie distante reçoit les poids du run, avec un nouveau pas et des états vides.
            reprise = {"state": etat}
            etat_maitre = {k: v for k, v in etat.items()
                           if k.startswith(("token.", "projecteur_vision.", "etages.0.", "normes_sortie.0."))}
        else:
            etat_maitre = etat
        charger_poids(model, dict(base, state=etat_maitre))
        del base, etat, etat_maitre

    params = (p for nom, p in sorted(model.named_parameters(), key=lambda item: item[0].endswith(".porte")))
    if phase >= 0:
        params = (p for p in params if p.requires_grad)
    from optimiseurs import optimiser
    model.prefixe_bits = getattr(args,"prefixe_bits",0)
    opt = optimiser(model, params, device, args, offload)

    from pilotage import installer, ajuster_tampon, verifier_options
    kernels=getattr(args,"kernels",None) or {}
    verifier_options(kernels)
    if workers and kernels.get("mode","standard")!="standard":
        raise ValueError("Les kernels personnalisés nécessitent des étages locaux.")
    pilote=installer(model,kernels,device,opt)
    reguler=pilote is not None and kernels.get("ordonnanceur",False)
    step_dep, oct_dep, tok_dep, histoire, temps = 0, 0, 0, [], 0.0
    if args.resume and workers:
        from transport_etages import optim_legacy, poids_legacy
        reprise = metadata(args.resume, mode)
        greffe = greffe_vision(model, reprise)
        if reprise.get("format"):
            racine = chemin_checkpoint(args.resume, mode).parent
            eclat = torch.load(racine / reprise["eclats"][0]["path"], map_location="cpu",
                               weights_only=True, mmap=os.name != "nt")
            if (eclat["etage"], eclat["step"]) != (0, reprise["step"]):
                raise ValueError("Éclat maître désynchronisé.")
            charger_token_reprise(model, eclat["token"]["weight"])
            if model.vision and not greffe:
                model.projecteur_vision.load_state_dict(eclat["projecteur_vision"])
            optim = eclat["optim"]
        else:
            eclat = poids_legacy(reprise, 0)
            charger_token_reprise(model, reprise["state"]["token.weight"])
            if model.vision and not greffe:
                model.projecteur_vision.load_state_dict({
                    nom: reprise["state"][f"projecteur_vision.{nom}"]
                    for nom in model.projecteur_vision.state_dict()
                })
            optim = None if greffe else optim_legacy(
                reprise, ("token.", "etages.0.", "normes_sortie.0.", "projecteur_vision."))
        model.etages[0].load_state_dict(eclat["bloc"])
        model.normes_sortie[0].load_state_dict(eclat["norme"])
        if optim and not greffe:
            verifier_optim(opt, eclat.get("optim_type", reprise.get("optim_type", "AdamW")))
            opt.load_state_dict(optim)
            args.lr_optimiseur_repris = opt.param_groups[0]["lr"]
        step_dep = reprise.get("step", 0)
        histoire = list(reprise.get("history", []))
        tok_dep = reprise.get("train_tokens", 0)
        oct_dep = reprise.get("train_octets", histoire[-1].get("octets", 0) if histoire else 0)
        temps = histoire[-1].get("seconds", 0.0) if histoire else 0.0
        del eclat, optim
    elif args.resume:
        step_dep, oct_dep, tok_dep, histoire, temps = charger_reprise(args, mode, model, opt)

    cible_tokens = getattr(args, "objectif_tokens", None)
    if cible_tokens and tok_dep >= cible_tokens:
        print(f"Objectif déjà atteint · {tok_dep} tokens.", flush=True)
        return
    pas_conjoints = plan_consolidation(args, model, phase, device)
    args.debut_consolidation = step_dep + args.steps - pas_conjoints + 1 if pas_conjoints else None
    if pas_conjoints:
        print(f"Consolidation E{phase-1} + E{phase} · pas conjoints inclus dans la phase : {pas_conjoints}.", flush=True)
    etages_a_compiler = model.etages if phase < 0 else (model.etages[phase],)
    if pilote and getattr(args,"compile",False):
        print("Kernels CUDA actifs, compilation globale suspendue pour ce run.",flush=True)
    compiler_etages(etages_a_compiler, device, getattr(args, "compile", False) and not pilote)

    total_steps, routeurs = step_dep + args.steps, model.routeurs()
    lr_precedent = args.lr_optimiseur_repris
    calendrier = args.calendrier_lr_repris
    conserver_calendrier = not couture and calendrier and (
        calendrier["lr_base"] == args.lr or getattr(args, "lr_auto", False)
    )
    stabiliser_lr = (
        (getattr(args, "lr_auto", False) or phase >= 0)
        and lr_precedent is not None and math.isfinite(lr_precedent) and lr_precedent > 0
    )
    if not conserver_calendrier:
        depart_lr = step_dep if couture or stabiliser_lr else args.debut_phase if phase >= 0 else 0
        calendrier = dict(depart=depart_lr, objectif=total_steps, lr_base=args.lr,
                          precedent=lr_precedent if stabiliser_lr else None)
    args.calendrier_lr = calendrier

    def lr_du_pas(pas):
        depart, objectif = calendrier["depart"], calendrier["objectif"]
        position = min(pas, objectif) - depart
        duree = objectif - depart
        precedent = calendrier["precedent"]
        if precedent is not None:
            return _lr_reprise(position, duree, precedent, calendrier["lr_base"])
        return _lr(position, duree, calendrier["lr_base"])

    if stabiliser_lr and not conserver_calendrier:
        print(f"LR reprise sans remontée · dernier {lr_precedent:.8g} · premier {lr_du_pas(step_dep+1):.8g}", flush=True)
    pipeline = None
    nb_params = sum(p.numel() for p in model.parameters())
    if workers:
        from transport_etages import PipelineDistant
        pipeline = PipelineDistant(workers, uuid4().hex, args, model, step_dep, reprise=reprise)
        nb_params += pipeline.params_distants

    identite_flux = train.identite_melange(forcer=True) if isinstance(train, FluxHF) else None
    fenetres_flux = 0
    etat_hf = None
    autres_flux={}
    if identite_flux is not None:
        passe = (reprise or metadata(args.resume, mode)).get("progression_flux") if args.resume else None
        if passe and "atelier" in identite_flux and "atelier" in passe["corpus"] and not getattr(args,"cycle_memes_lots",False):
            # Un cycle peut revenir à une recette après plusieurs phases différentes.
            autres_flux=dict(passe.get("autres_flux",{}))
            if not meme_flux(passe["corpus"],identite_flux):
                ancien={k:v for k,v in passe.items() if k!="autres_flux"}
                autre=next((k for k,v in autres_flux.items() if meme_flux(v["corpus"],identite_flux)),None)
                passe=autres_flux.pop(autre,None)
                cle=hashlib.sha256(json.dumps(ancien["corpus"],sort_keys=True).encode()).hexdigest()
                autres_flux[cle]=ancien
                while len(autres_flux)>31:
                    autres_flux.pop(next(iter(autres_flux)))
        fenetres_flux = curseur_flux(train, passe, step_dep)
        if passe and meme_flux(passe["corpus"], identite_flux):
            etat_hf = passe.get("etat_hf")
    from arbitre_continu import actif, Continu, validation as validation_jury
    jury = None
    if actif(getattr(args,"collectif",None)):
        etat = (reprise or metadata(args.resume, mode)).get("jury_continu") if args.resume else None
        jury = Continu(args.collectif,args.width,device,etat)
        model.jury_continu = jury
        validation_jury(args,val,val_lots)
    del reprise

    modules_communs = [model.token, model.normes_sortie]
    if model.vision:
        modules_communs.append(model.projecteur_vision)
    etages_calcules = 1 if pipeline or geler_llm else args.etages
    from gradients import groupes, objectif as perte_groupe, bilan as bilan_gradient
    profondeur = getattr(args,"profondeur",1)
    poids_inter = getattr(args,"auxiliaire",0.)
    def decouper(pas):
        return groupes(etages_calcules,profondeur,getattr(args,"rotation",False),pas//args.refresh)
    groupes_actuels = decouper(step_dep)
    temps_initial = temps
    transmettre = bool(pipeline) or etages_calcules > 1
    octets, tokens = oct_dep, tok_dep
    rejeu = getattr(args, "rejeu_lots", None)
    etat_hf_entrainement = etat_hf
    tokens_lus_avant = histoire[-1].get("tokens_lus", tok_dep) if histoire else tok_dep
    sommes_routage = torch.zeros(args.etages, device=device)
    lots_routage = 0

    def retenir(t):
        t = t.detach()
        if pipeline:
            return t.to(device="cpu", dtype=torch.bfloat16)
        # Les relais sont détachés et gardés pendant tout le paquet. Les laisser
        # résidents peut saturer le GPU avant même le calcul de la perte.
        return t.cpu()

    # Une chaîne de hachage reprend au dernier lot effectivement entraîné.
    precedent = histoire[-1] if histoire else {}
    from efficacite import creer
    strategie=creer(args,tokenizer_config,step_dep,precedent.get("efficacite"))
    if strategie and strategie.distribue:
        strategie.identique((model.state_dict(),opt.state_dict()),"état du modèle")
    trace = precedent.get("empreintes") if precedent.get("step") == step_dep else None
    tokenizer_json = json.dumps(json.loads(tokenizer_config["json"]), sort_keys=True, separators=(",", ":"))
    signature_bpe = hashlib.sha256(tokenizer_json.encode()).hexdigest()
    if not trace or trace["tokenizer"] != signature_bpe:
        trace = dict(depart=step_dep, train=hashlib.sha256(b"syncro-lots-v1").hexdigest())
    chaine = bytes.fromhex(trace["train"])
    validation = hashlib.sha256()
    for ind, largeur in val_lots:
        validation.update(empreinte_lot(*construire_lot(val, ind, largeur)))
    validation.update(str(nb_octets_val).encode())

    dernier_lot = None
    controleur = None

    def lancer_calibration(step):
        if (not getattr(args, "controleur_auto", False) or dernier_lot is None
                or model.nb_etages < 3 or phase not in (-1, model.nb_etages - 1)):
            return None
        suivi.actualiser("Calibration du contrôleur", etage=None, lot=None)
        x, y = dernier_lot[:2]
        images = dernier_lot[4] if model.vision else None
        # Préserver des séquences entières et le dénominateur exact du BPB.
        lignes = max(1, 2048 // x.size(1))
        apprentissage = x[:lignes], y[:lignes], images[:lignes] if images is not None else None
        # Échantillon fixe réparti sur toute la validation, sans modifier son plan.
        largeur = max(larg for _, larg in val_lots)
        nombre = min(args.batch_size, len(echantillon_val), max(1, 2048 // largeur))
        positions = torch.linspace(0, len(echantillon_val)-1, nombre).long()
        indices_val = echantillon_val[positions].to(val.device)
        evaluation = (*construire_lot(val, indices_val, largeur), images_lot(val, indices_val))
        octets_sonde = int(val_octets[indices_val.to(val_octets.device)].sum())
        observations = sortie.sonder(model, [apprentissage, evaluation], device, step, pipeline,
                                     decharger=offload or phase >= 0, opt=opt)
        return pool_controleur.submit(sortie.calibrer, observations, octets_sonde, model.nb_etages)

    surveiller = protection_sft(args, phase)
    if surveiller and not offload:
        from tokenizers import Tokenizer
        from pertinence import preparer, mesurer as mesurer_dialogue, generer_controles
        tok_dialogue = Tokenizer.from_str(tokenizer_config["json"])
        tests_dialogue = preparer(tok_dialogue, args.context)

    # Accumuler hors graphe sur le périphérique, synchroniser au relevé seulement.
    sommes_ce = torch.zeros(args.etages, device=device, dtype=torch.float32)
    nombres_ce = [0]*args.etages
    def observer_perte(i, perte):
        sommes_ce[i].add_(perte.detach())
        nombres_ce[i] += 1

    def relever(step):
        nonlocal lots_routage, controleur
        try:
            calibration = lancer_calibration(step)
        except torch.cuda.OutOfMemoryError:
            if pipeline:
                raise  # Ne pas masquer une erreur de synchronisation distante.
            calibration = None
            print("VRAM insuffisante pour le contrôleur à ce relevé. Validation maintenue.", flush=True)
        suivi.actualiser("Validation", etage=None, lot=None)
        row = dict(step=step, objectif=total_steps, octets=octets, tokens=tokens, seconds=temps)
        if phase < 0:
            row["gradient"]=bilan_gradient(groupes_actuels,poids_inter)
            if getattr(args,"experience",None):
                row["gradient"].update(experience=args.experience,sha=args.empreinte_experience,
                    pas=args.depart_experience+step-step_dep, secondes=args.temps_experience+temps-temps_initial,
                    tokens=args.depart_experience*16384+tokens-tok_dep, validation=args.validation_experience,base=args.base_experience)
            if device.type=="cuda":
                row["gradient"]["pic_gpu"]=torch.cuda.max_memory_allocated(device)
        if jury:
            row["jury_continu"]=jury.bilan()
        row["pilotage"]=commande.etat.copy()
        if pilote:
            row["kernels"]=pilote.bilan()
        if (etat_hf_entrainement or {}).get("corpus"):
            row["corpus"]=etat_hf_entrainement["corpus"]
        row["empreintes"] = dict(depart=trace["depart"], train=chaine.hex(), validation=validation.hexdigest(),
                                 tokenizer=signature_bpe, seed=args.seed)
        if step > step_dep:
            row["lr_effectif"] = lr_du_pas(step)
        if lots_routage:
            moyennes = (sommes_routage / lots_routage).tolist()
            row["pertes_routage_etages"] = [
                moyennes[e] if (e == phase if phase >= 0 else e < etages_calcules) else None
                for e in range(args.etages)
            ]
        if phase >= 0:
            row["debut_phase"] = args.debut_phase
            if phase > 0 and hasattr(args, "budget_cycle"):
                row["consolidation"] = dict(etage=phase, pas=pas_conjoints, debut=args.debut_consolidation,
                                           automatique=args.consolidation is None)
        if rejeu:
            row["tokens_lus"] = rejeu.plan["tokens_lus_avant"] + rejeu.plan["tokens"]
        else:
            row["tokens_lus"] = tokens_lus_avant + tokens - tok_dep
        if device.type == "cuda":
            torch.cuda.empty_cache()
        bilan = (valider_distant(model, pipeline, val, val_lots, nb_octets_val, device, step) if pipeline
                 else valider(model, val, val_lots, nb_octets_val, device, offload=offload,
                              etage_actif=phase, opt=opt, taille_paquet=args.refresh))
        row.update(bilan)
        if any(nombres_ce):
            row["entrainement_nats"] = [s/n if n else None for s,n in zip(sommes_ce.tolist(),nombres_ce)]
            sommes_ce.zero_()
            nombres_ce[:] = [0]*args.etages
        row.update(validation_tokens=nb_tokens_val,validation_octets=nb_octets_val)
        if strategie:
            strategie.mesure(row["pertes_etages"],step)
            suivi.etat["efficacite"]=row["efficacite"]=strategie.bilan()
        if getattr(args,"recits",None) is not None:
            from sondes_recits import mesurer
            suivi.actualiser("Cohérence narrative · 24 paires")
            row["recits"]=dict(scores=mesurer(model,args.tokenizer_recits),part=args.recits,sha=args.empreinte_experience)
            suivi.etat["recits"]=row["recits"]
        controleur = calibration.result() if calibration else None
        if controleur:
            row["controleur"] = controleur["bilan"]
        if sft_masque:
            row.update(sft_masque=True, validation_tokens_assistant=nb_tokens_val)
        if surveiller and not offload:
            suivi.actualiser("Pertinence conversationnelle", etage=None, lot=None)
            try:
                score = mesurer_dialogue(model, tests_dialogue)
                score["exemples"] = generer_controles(model, tok_dialogue)
                row["pertinence"] = score
            except torch.cuda.OutOfMemoryError:
                row["pertinence"] = {"indisponible": "vram"}
                torch.cuda.empty_cache()
        if surveiller and step > 0:
            row["suivi_sft"] = suivre_sft(row, histoire[-1] if histoire else {})
        histoire.append(row)
        print(mode, json.dumps(row), flush=True)
        sommes_routage.zero_()
        lots_routage = 0

    def sauvegarder_etape(step):
        suivi.actualiser("Préparation du checkpoint", etage=None, lot=None)
        if identite_flux is None and not sft_masque and not model.vision:
            args.fenetres_locales_vues = (
                getattr(args, "fenetres_locales_depart", 0) + (step-step_dep)*args.batch_size
            )
        if sft_masque:
            args.fenetres_sft_vues = getattr(args, "sft_depart", 0) + (step-step_dep)*args.batch_size
            if rejeu and rejeu.plan.get("sft"):
                p = rejeu.plan
                args.fenetres_sft_vues = p["depart_sft"] + min(p["pas"], step-p["debut_pas"])*args.batch_size
        args.progression_flux = (dict(corpus=identite_flux, fenetres=fenetres_flux + (step-step_dep)*args.batch_size)
                                 if identite_flux is not None else None)
        if rejeu and args.progression_flux is not None:
            plan_rejeu = rejeu.plan
            fin_cycle = step == plan_rejeu["debut_pas"] + plan_rejeu["pas"] * plan_rejeu["etages"]
            debut_flux = (plan_rejeu["debut_fenetres"] if "debut_fenetres" in plan_rejeu
                          else plan_rejeu["debut_flux"] * args.batch_size)
            args.progression_flux["fenetres"] = debut_flux + (plan_rejeu["pas"]*args.batch_size if fin_cycle else 0)
        if args.progression_flux is not None:
            if autres_flux:
                args.progression_flux["autres_flux"]=autres_flux
            etat = etat_hf_entrainement
            if rejeu and not fin_cycle:
                etat = plan_rejeu.get("etat_hf")
            if etat is not None:
                args.progression_flux["etat_hf"] = etat
        if pipeline:
            result = metriques(args, mode, vocab, step, total_steps, octets, tokens,
                               nb_octets_val, nb_tokens_val, temps, histoire, nb_params)
            if controleur:
                result["controleur_sortie"] = controleur
            sauver_eclate(args, mode, model, opt, pipeline, result, tokenizer_config, vocab)
            print(f"SAUVEGARDE {mode} {step}", flush=True)
        else:
            sauver_run(args, mode, model, opt, tokenizer_config, vocab, step, total_steps,
                       octets, tokens, nb_octets_val, val_tailles, echantillon_val, temps, histoire, sauvegardes, controleur=controleur)

    def lots_prepares(arret_lecture=arret):
        for b, larg in plan(train_tailles, indices, train.device, args.context):
            if arret_lecture.is_set():
                return
            x, y = construire_lot(train, b, larg)
            yield x, y, int(train_octets[b].sum()), int(train_tailles[b].sum()), images_lot(train, b)

    synchroniser(device)
    debut = time.perf_counter()
    step, idx_courant = step_dep, 0

    prefetch = getattr(args, "prefetch", False) or reguler
    transfert = None
    if prefetch and device.type == "cuda":
        # Le préfixe gelé d’une phase séquentielle lit les entrées en RAM.
        transfert = TransfertLotsCUDA(device, transferer_entrees=phase <= 0)
        transfert.adaptatif=reguler
    if prefetch:
        chemin = "RAM épinglée et transfert CUDA asynchrone" if transfert else "préparation CPU en arrière-plan"
        print(f"Préchargement des lots : {chemin}.", flush=True)
    sauvegardes = Sauvegardes()
    suivi = SuiviDirect(step_dep, total_steps, phase, args.debut_phase, sauvegardes)
    from pilotage import CommandeKernels
    commande = CommandeKernels(suivi,pilote,kernels,device.type=="cuda" and not workers and not getattr(args,"compile",False) and torch.cuda.get_device_capability(device)[0]>=8)
    options = dict(signer=True, capacite=capacite_prefetch(args) if prefetch else 2, suivi=suivi, annulation=arret)
    plafond=options["capacite"]
    if reguler:
        options["capacite"]=min(plafond,max(2,args.refresh))
    if rejeu:
        indice = step_dep - rejeu.plan["debut_pas"] - phase * rejeu.plan["pas"]
        flux = rejeu.ouvrir(indice, args.steps, transfert, **options)
    elif isinstance(train, FluxHF):
        flux = train.ouvrir(fenetres_flux, args.steps, transfert, etat_hf, **options)
    elif prefetch:
        flux = ouvrir_lots(lots_prepares, transfert, **options)
    else:
        flux = nullcontext(map(signer_lot, lots_prepares()))
    try:
        suivi.demarrer()
        with flux as lots, ThreadPoolExecutor(max_workers=1, thread_name_prefix="syncro-controleur") as pool_controleur:
            if couture or step_dep == 0 or (phase >= 0 and step_dep == args.debut_phase):
                relever(step_dep)
                debut = time.perf_counter()
            suivi.debut = suivi.reference = time.monotonic()
            from suivi_collectif import limite, echeance
            while idx_courant < args.steps:
                bloc_start = idx_courant
                if strategie.stop(arret.is_set()) if strategie else arret.is_set():
                    break
                sauvegardes.verifier()
                suivi.actualiser("Attente des données", etage=None, lot=None)
                avant_lecture = time.monotonic()
                paquet = list(islice(lots, limite(step_dep + bloc_start, min(args.refresh, args.steps - bloc_start))))
                attente = time.monotonic() - avant_lecture
                n_paquet = len(paquet)
                fini=not n_paquet or arret.is_set()
                if strategie.stop(fini) if strategie else fini:
                    break
                if cible_tokens:
                    cumul = tokens
                    for nombre, lot in enumerate(paquet, 1):
                        cumul += lot[3]
                        if cumul >= cible_tokens:
                            paquet = paquet[:nombre]
                            n_paquet = nombre
                            total_steps = step + nombre
                            suivi.etat["objectif"] = total_steps
                            break
                octets += sum(lot[2] for lot in paquet)
                tokens_paquet = sum(lot[3] for lot in paquet)
                tokens += tokens_paquet
                pilote=commande.lire(pilote,model,device,opt)
                args.kernels=commande.config
                debut_calcul=time.monotonic()
                if pilote:
                    pilote.nouveau_paquet()
                if pilote and phase>=0:
                    pilote.marquer(phase)
                if phase >= 0:
                    sommes_routage[phase] += entrainer_paquet_phase(
                        model, paquet, phase, device, opt, args, step_dep + bloc_start + 1, lr_du_pas, suivi, observer_perte)
                else:
                    if offload:
                        model.token.to(device)
                        model.normes_sortie.to(device)
                        deplacer_moments(opt, modules_communs, device)
                    if strategie:
                        paquet=strategie.partager(paquet)
                        for i in range(model.nb_etages):
                            model.etages[i].requires_grad_(i>=strategie.gel)
                            model.normes_sortie[i].requires_grad_(i>=strategie.gel)
                        model.token.requires_grad_(not strategie.gel)
                    selections = [supervision(y, device) for _, y, *_ in paquet]
                    xs_ys = [(x.to(device), y.to(device)) for x, y, *_ in paquet]
                    contextes, h_courants = [], []

                    groupes_actuels=decouper(step_dep+bloc_start)
                    info_gradient=bilan_gradient(groupes_actuels,poids_inter)
                    if getattr(args,"experience",None):
                        info_gradient.update(experience=args.experience,sha=args.empreinte_experience)
                    suivi.etat["gradient"]=info_gradient
                    for groupe_gradient in groupes_actuels:
                        e=groupe_gradient[0]
                        if pilote:
                            pilote.marquer(e)
                        if offload:
                            model.etages[e].to(device)
                            deplacer_moments(opt, [model.etages[e]], device)
                        h_suivants = []
                        for k in range(n_paquet):
                            suivi.actualiser("Entraînement", etage=e, lot=k+1, taille_paquet=n_paquet)
                            lr = lr_du_pas(step_dep + bloc_start + k + 1)
                            for groupe in opt.param_groups:
                                groupe["lr"] = lr
                            x, y = xs_ys[k]
                            if routeurs:
                                for r in routeurs:
                                    r.actifs = (y != PAD)
                            opt.zero_grad(set_to_none=True)
                            with torch.autocast(
                                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                                if e == 0:
                                    ctx = model.entree(x, paquet[k][4] if model.vision else None)
                                    if transmettre:
                                        contextes.append(retenir(ctx))
                                    h = ctx
                                else:
                                    ctx = contextes[k].to(device)
                                    h = model.entree_etage(e, h_courants[k].to(device), ctx)
                                    h_courants[k] = None
                                    if groupe_gradient[-1] + 1 == etages_calcules:
                                        contextes[k] = None
                                pertes, routes = [], []
                                for j in groupe_gradient:
                                    if j!=e:
                                        h=model.entree_etage(j,h_out,ctx,relier=True)
                                    if strategie and j<strategie.gel:
                                        h_out,routage=model.etages[j](h),h.new_zeros(())
                                    else:
                                        h_out, routage = entrainer_etage(model.etages[j],h,getattr(args,"gradient_checkpointing",False))
                                    routes.append(routage)
                                    if j==groupe_gradient[-1] or poids_inter:
                                        pertes.append(entropie_supervisee(h_out,selections[k],model.normes_sortie[j],model.token.weight))
                                        observer_perte(j,pertes[-1])
                                    else:
                                        pertes.append(h_out.new_zeros(()))
                                    if jury:
                                        jury.prendre(model,k,j,h_out,y)
                                if strategie:
                                    pertes[-1]=strategie.corriger(pertes[-1],model,h_out,x,y,step_dep+bloc_start+k+1)
                                loss=perte_groupe(pertes,routes,poids_inter)
                            loss.backward()
                            if strategie:
                                strategie.synchroniser(model)
                                suivi.etat["efficacite"]=strategie.bilan()
                            if jury and groupe_gradient[-1]+1==etages_calcules:
                                jury.apprendre(model,k)
                            opt.step()
                            for j,routage in zip(groupe_gradient,routes):
                                sommes_routage[j] += routage.detach()
                            if pipeline or groupe_gradient[-1] + 1 < etages_calcules:
                                h_suivants.append(retenir(h_out))
                        if offload:
                            model.etages[e].cpu()
                            deplacer_moments(opt, [model.etages[e]], "cpu")
                            torch.cuda.empty_cache()
                        if pilote:
                            pilote.marquer(e)
                        h_courants = h_suivants

                    if offload:
                        deplacer_moments(opt, modules_communs, "cpu")

                    if pipeline:
                        lots_distants = [
                            (h, ctx, y.cpu())
                            for h, ctx, (_, y) in zip(h_courants, contextes, xs_ys, strict=True)
                        ]
                        pipeline.paquet(step, lots_distants, [
                            lr_du_pas(step + k + 1) for k in range(n_paquet)
                        ])

                for lot in paquet:
                    chaine = hashlib.sha256(chaine + lot[6]).digest()
                if getattr(args,"collectif",None):
                    from collectif import capturer
                    capturer(args,paquet)
                if jury:
                    suivi.etat["jury_continu"]=jury.bilan()
                dernier_lot = paquet[-1]
                lots_routage += n_paquet
                pas_precedent = step
                idx_courant = bloc_start + n_paquet
                step = step_dep + idx_courant
                if pilote:
                    if phase>=0:
                        pilote.marquer(phase)
                    suivi.etat["kernels"]=pilote.bilan()
                    if reguler:
                        ajuster_tampon(suivi,plafond,attente,time.monotonic()-avant_lecture,device)
                if commande.possible and n_paquet==args.refresh:
                    torch.cuda.synchronize(device)
                    commande.relever(n_paquet,tokens_paquet,time.monotonic()-debut_calcul)
                suivi.avancer(step, tokens_paquet, attente, lr_du_pas(step))
                if identite_flux is not None:
                    etat_hf_entrainement = paquet[-1][5] if len(paquet[-1]) > 5 else None
                    if (etat_hf_entrainement or {}).get("corpus"):
                        suivi.etat["corpus"]=etat_hf_entrainement["corpus"]
                seuil_franchi = step // args.report > pas_precedent // args.report
                if seuil_franchi or echeance(step) or step == total_steps:
                    synchroniser(device)
                    if pipeline:
                        pipeline.synchroniser()
                    temps += time.perf_counter() - debut
                    relever(step)
                    sauvegarder_etape(step)
                    if surveiller and histoire[-1]["suivi_sft"]["arret"]:
                        print(f"Arrêt SFT au pas {step} après trois validations sans amélioration. "
                              f"Meilleurs poids au pas {histoire[-1]['suivi_sft']['pas']} dans meilleur.pt.", flush=True)
                        break
                    if cible_tokens and tokens >= cible_tokens:
                        print(f"Objectif atteint · {tokens} tokens au pas {step}.", flush=True)
                        break
                    synchroniser(device)
                    debut = time.perf_counter()

            if idx_courant == 0:
                return
            if histoire[-1]["step"] != step:
                synchroniser(device)
                if pipeline:
                    pipeline.synchroniser()
                temps += time.perf_counter() - debut
                relever(step)
                sauvegarder_etape(step)
    finally:
        suivi.actualiser("Finalisation", etage=None, lot=None)
        try:
            sauvegardes.fermer()
        finally:
            suivi.fermer()
            if pipeline:
                pipeline.fermer()


def entrainer_cycle_etages(args, arret):
    if not args.resume or not args.resume.is_dir() or len(args.modes) != 1:
        raise ValueError("Le cycle nécessite la reprise d’un seul dossier de checkpoint.")
    if args.etage_actif != -1 or args.finetune or args.greffer_etage0 or args.worker or args.offload or args.vision or args.geler_llm or args.sft:
        raise ValueError("Le cycle nécessite une reprise texte en pré-entraînement, sans étage manuel, worker ni offload.")
    mode, = args.modes
    source = args.resume.resolve()
    if args.out is not None and args.out.resolve() != source:
        raise ValueError("Le cycle sauvegarde chaque phase dans le dossier repris.")
    base = metadata(source, mode)
    if base.get("format") or base.get("vision") or checkpoint_sft(base):
        raise ValueError("Le cycle nécessite un checkpoint de pré-entraînement texte monolithique.")
    etages, depart = base.get("etages", 2), base.get("step", 0)
    dossier_rejeu = source / f".cycle-rejeu-{mode}"
    rejeu = RejeuLots.lire(dossier_rejeu)
    if rejeu and depart == rejeu.plan["debut_pas"] + rejeu.plan["pas"] * rejeu.plan["etages"]:
        shutil.rmtree(dossier_rejeu)
        rejeu = None
    memes_lots = getattr(args, "cycle_memes_lots", False)
    if rejeu and not memes_lots:
        raise ValueError("Un cycle avec rejeu est en attente. Reprends-le avec l’option « mêmes lots ».")
    if memes_lots and not (args.streaming and args.hf_dataset):
        raise ValueError("Le rejeu du cycle nécessite un corpus Hugging Face en streaming.")
    progression = base.get("progression_flux")
    histoire = base.get("history") or [{}]
    tokens_lus = histoire[-1].get("tokens_lus", base.get("train_tokens") or histoire[-1].get("tokens", 0))
    debut = depart
    if rejeu:
        plan = rejeu.plan
        if plan.get("reglages", {}).get("batch", args.batch_size) != args.batch_size:
            raise ValueError("Pour terminer le cycle avec rejeu, conserve le batch des lots sauvegardés.")
        debut = plan["debut_pas"]
        deja_faits = depart - debut
        if (plan["pas"] != args.steps or plan["etages"] != etages or not 0 <= deja_faits < args.steps * etages
                or deja_faits > 0 and base.get("etage_actif") != (deja_faits - 1) // args.steps):
            raise ValueError(f"Le cycle interrompu a {plan['pas']} pas par étage ou le checkpoint a changé.")
    elif not memes_lots:
        recette = base.get("recette_run", {})
        phase_precedente = base.get("etage_actif", -1)
        if (recette.get("cycle_etages") and recette.get("pas") == args.steps
                and 0 <= phase_precedente < etages):
            debut_precedent = base.get("debut_phase", depart) - phase_precedente * args.steps
            if debut_precedent <= depart < debut_precedent + args.steps * etages:
                debut = debut_precedent
    del base
    for etage in range((depart-debut)//args.steps, etages):
        if arret.is_set():
            return
        phase = copy(args)
        if etage>0:
            phase.extension_contexte = None
        phase.budget_cycle = args.steps
        phase.etage_actif, phase.resume, phase.out, phase.sft = etage, source, source, False
        objectif = debut + (etage + 1) * args.steps
        phase.steps = objectif - max(depart, debut + etage * args.steps)
        print(f"CYCLE · E{etage}/{etages-1} · objectif {objectif}", flush=True)
        donnees, vocab, config, indices, val_idx = preparer_donnees(phase)
        if memes_lots and not arret.is_set():
            flux = donnees[0][0]
            if not isinstance(flux, FluxHF):
                raise ValueError("Le rejeu nécessite un flux Hugging Face.")
            if rejeu is None:
                rejeu = RejeuLots(dossier_rejeu, dict(
                    debut_pas=debut, pas=args.steps, etages=etages, tri_longueurs=True,
                    debut_fenetres=curseur_flux(flux, progression, depart),
                    corpus=flux.identite_melange(forcer=True), tokens_lus_avant=tokens_lus,
                    etat_hf=(progression.get("etat_hf") if progression and
                             meme_flux(progression["corpus"], flux.identite_melange(forcer=True)) else None),
                    reglages=dict(atelier_corpus=getattr(phase,"atelier_corpus",None),hf_dataset=phase.hf_dataset, hf_config=getattr(phase, "hf_config", ""),
                                  hf_split=getattr(phase, "hf_split", "train"),
                                  hf_rows=getattr(phase, "hf_rows", 0), text_field=getattr(phase, "text_field", "text"),
                                  batch=getattr(phase, "batch_size", 1), streaming=True,
                                  adam8bit=getattr(phase, "adam8bit", False)),
                ))
            rejeu.materialiser(flux, arret)
            phase.rejeu_lots = rejeu
        if arret.is_set():
            return
        entrainer(mode, donnees, vocab, config, indices, val_idx, phase, arret)
        del donnees, vocab, config, indices, val_idx
        if not arret.is_set():
            sauvegarde = metadata(source, mode)
            if (sauvegarde.get("step"), sauvegarde.get("etage_actif")) != (objectif, etage):
                raise ValueError(f"Cycle arrêté : le checkpoint attendu après E{etage} est absent.")
            del sauvegarde
    if rejeu and not arret.is_set():
        shutil.rmtree(dossier_rejeu)


def entrainer_cycle_sft(args, arret):
    if (len(args.modes) != 1 or args.etage_actif != -1 or args.worker or args.offload or args.vision
            or args.geler_llm or args.hf_dataset or args.streaming or args.extension_contexte):
        raise ValueError("Le cycle SFT nécessite un corpus local et un modèle texte, sans étage manuel ni offload.")
    if not (args.finetune or args.resume):
        raise ValueError("Sélectionne un modèle de base ou reprends un cycle SFT.")
    mode, = args.modes
    phase = copy(args)
    if args.finetune:
        initial = metadata_finetune(args.finetune, mode)
        if initial.get("format") or initial.get("vision") or initial.get("etages", 2) < 2:
            raise ValueError("Utilise un checkpoint texte monolithique d’au moins deux étages.")
        initial.update(step=0, history=[], train_tokens=0, sft_masque=True, finetune=str(args.finetune.resolve()))
        for cle in ("opt_state", "optimiseurs_cycle", "calendrier_lr",
                    "etage_actif", "debut_phase", "fenetres_sft_vues"):
            initial.pop(cle, None)
        ecrire_atomique(args.out / f"{mode}.pt", initial)
        del initial
        phase.resume, phase.finetune = args.out, None
    else:
        phase.resume = args.resume.resolve()
        if args.out.resolve() != phase.resume:
            raise ValueError("Reprends le cycle SFT dans le dossier du checkpoint.")
    phase.out = phase.resume
    dossier_rejeu = phase.out / f".cycle-rejeu-{mode}"
    rejeu = RejeuLots.lire(dossier_rejeu)
    base = metadata(phase.resume, mode)
    phase.provenance_finetune = base.get("finetune")
    etages, courant = base.get("etages", 2), base.get("step", 0)
    if base.get("format") or base.get("vision") or etages < 2 or not checkpoint_sft(base):
        raise ValueError("Reprends un checkpoint SFT texte monolithique d’au moins deux étages.")
    if rejeu:
        p = rejeu.plan
        if not p.get("sft"):
            raise ValueError("Le cycle en attente est un cycle de pré-entraînement.")
        if courant == p["debut_pas"] + p["pas"] * p["etages"]:
            shutil.rmtree(dossier_rejeu)
            rejeu = None
        elif not (p["etages"] == etages and 0 <= courant-p["debut_pas"] < p["pas"]*etages
                  and (courant == p["debut_pas"] or base.get("etage_actif") == (courant-p["debut_pas"]-1)//p["pas"])):
            raise ValueError("Le checkpoint ne correspond plus au cycle SFT interrompu.")
        elif p.get("reglages", {}).get("batch", phase.batch_size) != phase.batch_size:
            raise ValueError("Pour terminer le cycle SFT, conserve le batch des lots sauvegardés.")
    historique = base.get("history") or [{}]
    del base
    if arret.is_set():
        return
    phase.etage_actif, phase.sft, phase.steps = 0, True, 1
    donnees, vocab, config, _, val_idx = preparer_donnees(phase)
    if arret.is_set():
        return
    (train, tailles, octets), (val, tailles_val, octets_val) = donnees
    empreinte = hashlib.sha256()
    for tenseur in (train.tokens, train.cibles, tailles, octets, val.tokens, val.cibles, tailles_val, octets_val):
        empreinte.update(str(tenseur.shape).encode())
        empreinte.update(memoryview(tenseur.contiguous().numpy()).cast("B"))
    corpus = dict(sha256=empreinte.hexdigest(), batch=phase.batch_size, seed=phase.seed)
    if rejeu is None:
        pas = math.ceil(len(tailles) * args.cycle_sft / phase.batch_size)
        rejeu = RejeuLots(dossier_rejeu, dict(
            sft=True, debut_pas=courant, pas=pas, etages=etages, debut_flux=0,
            depart_sft=getattr(phase, "sft_depart", 0), corpus=corpus,
            tokens_lus_avant=historique[-1].get("tokens_lus", historique[-1].get("tokens", 0)),
            reglages=dict(batch=phase.batch_size, data=str(args.data or ""),
                          train_file=str(args.train_file or ""), val_file=str(args.val_file or ""),
                          text_field=args.text_field, adam8bit=args.adam8bit,
                          cycle_sft_passages=args.cycle_sft),
        ))
    p = rejeu.plan
    indices = indices_sft(len(tailles), p["pas"] * phase.batch_size, phase.seed + 22,
                          p["depart_sft"]).view(p["pas"], phase.batch_size)

    def lots(arret_lecture):
        for b, largeur in plan(tailles, indices, train.device, phase.context):
            if arret_lecture.is_set():
                return
            x, y = construire_lot(train, b, largeur)
            yield x, y, int(octets[b].sum()), int(tailles[b].sum())

    rejeu.materialiser_lots(corpus, lots, arret)
    debut, pas = p["debut_pas"], p["pas"]
    print(f"CYCLE SFT · {len(tailles):,} fenêtres · batch {phase.batch_size} · {pas:,} pas par étage", flush=True)
    if (args.consolidation or 0) > pas:
        raise ValueError(f"Le cycle SFT comporte seulement {pas} pas par étage.")
    for etage in range((courant - debut)//pas, etages):
        if arret.is_set():
            return
        etape = copy(phase)
        etape.budget_cycle = pas
        objectif = debut + (etage + 1) * pas
        etape.etage_actif, etape.steps = etage, objectif - max(courant, debut + etage * pas)
        etape.rejeu_lots = rejeu
        print(f"CYCLE SFT · E{etage}/{etages-1} · objectif {objectif}", flush=True)
        entrainer(mode, donnees, vocab, config, indices, val_idx, etape, arret)
        if arret.is_set():
            return
        sauvegarde = metadata(phase.out, mode)
        if (sauvegarde.get("step"), sauvegarde.get("etage_actif")) != (objectif, etage):
            raise ValueError(f"Cycle SFT arrêté : le checkpoint attendu après E{etage} est absent.")
        del sauvegarde
    shutil.rmtree(dossier_rejeu)


def preparer_et_entrainer(args):
    from collectif import finaliser
    from evaluation import lire_resultats, tracer_courbes
    arret = threading.Event()
    if os.name == "nt" and os.getenv("SYNCRO_DIRECT"):
        # TerminateProcess ne permet pas de terminer une sauvegarde en cours.
        stop = Path(os.environ["SYNCRO_DIRECT"]).with_suffix(".stop")
        def attendre_arret():
            while not arret.wait(.25):
                if stop.exists():
                    arret.set()
                    return
        threading.Thread(target=attendre_arret, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: arret.set())
    signal.signal(signal.SIGINT, lambda *_: arret.set())
    if getattr(args,"collectif",None):
        if not isinstance(args.collectif,dict):
            raise ValueError("--collectif attend un objet JSON.")
        args.collectif.setdefault("memoire",False)
        args.collectif.setdefault("k",32)
        if args.collectif.get("contextuel") and args.collectif.get("dimension",32) not in (16,32,64):
            raise ValueError("Choisis 16, 32 ou 64 pour la dimension d’attention.")
        if args.collectif.get("continu"):
            if args.collectif["memoire"]:
                raise ValueError("Décoche la mémoire des conclusions pour réutiliser les activations d’entraînement.")
            if args.collectif.get("positions",128) not in (32,64,128,256,512):
                raise ValueError("Choisis 32, 64, 128, 256 ou 512 positions par pas.")
            args.collectif["contextuel"]=True
        args.blocs_collectifs=[]
        if args.worker or args.vision:
            raise ValueError("La calibration automatique exige un modèle texte local.")
        if args.collectif.get("k") not in (8,16,32,64):
            raise ValueError("Nombre de candidats invalide.")
        from suivi_collectif import initialiser
        initialiser(args)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    if getattr(args,"efficacite",None):
        from efficacite import preparer
        preparer(args)
    if getattr(args,"stockage","standard")!="standard":
        from hierarchie import entrainer as entrainer_pages
        if not args.out:raise ValueError("Indique un dossier dédié avec --out.")
        args.out.mkdir(exist_ok=True,parents=True)
        entrainer_pages(args,arret)
        finaliser(args,arret)
        print("ARRET" if arret.is_set() else "TERMINE",flush=True)
        return
    if getattr(args, "consolidation", 0) and not (
        args.cycle_etages and 0 < args.consolidation <= args.steps
        or args.cycle_sft is not None and args.consolidation > 0
    ):
        raise ValueError("La consolidation exige un cycle et un nombre de pas compris entre 1 et le budget par étage.")
    if getattr(args, "cycle_etages", False):
        entrainer_cycle_etages(args, arret)
        finaliser(args,arret)
        print("ARRET" if arret.is_set() else "TERMINE", flush=True)
        return
    if args.resume and args.resume.is_dir() and getattr(args, "cycle_sft", None) is None:
        for mode in args.modes:
            rejeu = RejeuLots.lire(args.resume / f".cycle-rejeu-{mode}")
            if rejeu:
                plan = rejeu.plan
                if metadata(args.resume, mode).get("step", 0) < plan["debut_pas"] + plan["pas"] * plan["etages"]:
                    raise ValueError("Reprends le cycle interrompu avec l’option « mêmes lots ».")
    greffe = getattr(args, "greffer_etage0", None)
    extension = getattr(args, "ajouter_etage", None)
    initialisation = getattr(args, "finetune", None) or greffe or extension
    if initialisation:
        source = initialisation.resolve()
        type_run = "extension étages" if extension else "greffe E0" if greffe else "fine-tuning"
        dossier_source = source.parent if source.is_file() else source
        if args.out is None:
            ESSAIS.mkdir(parents=True, exist_ok=True)
            prefixe = f"{datetime.now():%Y-%m-%d_%H-%M-%S} · {type_run} · "
            args.out = Path(mkdtemp(prefix=prefixe, dir=ESSAIS))
        else:
            sortie = args.out.resolve()
            if sortie == dossier_source or dossier_source in sortie.parents:
                raise ValueError(f"Le run {type_run} doit écrire dans un nouveau dossier distinct du modèle source.")
            # Le contrôleur Gradio ouvre le journal avant de démarrer le sous-processus.
            if sortie.exists() and (not sortie.is_dir() or any(
                    f.name != "entrainement.log" or not f.is_file() for f in sortie.iterdir())):
                raise ValueError(f"Le dossier du run {type_run} contient déjà des artefacts · {sortie}")
    else:
        source = args.resume if getattr(args, "etage_actif", -1) >= 0 or getattr(args, "cycle_sft", None) is not None else None
        if source is not None and source.is_file():
            source = source.parent
        args.out = args.out or source or RESULTATS
    args.out.mkdir(exist_ok=True, parents=True)
    if getattr(args, "cycle_sft", None) is not None:
        entrainer_cycle_sft(args, arret)
        finaliser(args,arret)
        print("ARRET" if arret.is_set() else "TERMINE", flush=True)
        return
    if getattr(args, "finetune", None):
        print(f"Fine-tuning · poids de {args.finetune} · nouvel optimiseur · sortie {args.out}", flush=True)
    donnees, vocab, config, indices, val_idx = preparer_donnees(args)
    for mode in args.modes:
        if not arret.is_set():
            entrainer(mode, donnees, vocab, config, indices, val_idx, args, arret)
    if lire_resultats(args.out):
        tracer_courbes(args.out)
    finaliser(args,arret)
    print("ARRET" if arret.is_set() else "TERMINE", flush=True)
