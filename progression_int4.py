"""Extension progressive. Chaque séquence est découpée après tokenisation."""
import json
import math
import time
from itertools import islice
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.checkpoint import checkpoint

from config import BOS, EOS
from contexte_long import valeur, verifier
from controleur_run import SuiviDirect
from sauvegarde import Sauvegardes, ecrire_atomique


def memoire(c, couches):
    """Octets en plus du pas court. Même calcul que memoireLongue dans Studio."""
    a, d, b, t = c["attention_config"], c["width"], c["batch"], c["contexte"]
    h = d//64 if d >= 256 and d % 64 == 0 else 4
    kv, p = a.get("kv_heads") or h, a.get("page", 256)
    u = d//h
    s = min(c["segment"], t)
    gpu = ram = travail = 0
    for i, l in enumerate(couches):
        f, n = valeur(a, "fenetres", i, 0), valeur(a, "distantes", i, 0)
        local = min(t, f + 2*p)
        gpu += l*b*local*kv*u*8
        if n:
            ram += l*b*t*kv*({0:8*u,4:u+8,8:2*u+8}[a.get("bits",4)])
            gpu += l*b*math.ceil(t/p)*u*8
        span = min(t, local+n*p)
        travail = max(travail, b*l*(8*kv*u*span*math.ceil(s/p)+4*h*s*span))
    if c["deport"]:
        ram += travail + b*s*d*32*max(couches)
    return gpu+travail, ram


def etage_segment(blocs, h, caches, recalcul):
    # L’attention modifie le curseur une seule fois. Seul le MLP est rejoué.
    pertes = []
    for bloc, cache in zip(blocs, caches, strict=True):
        h = bloc.attention(h, cache)
        pages = cache[0]
        pages.local = [(k.detach().contiguous(), v.detach().contiguous()) for k,v in pages.local]

        if not torch.is_grad_enabled():
            h = h+bloc.mlp(h)
            continue

        def calcul(x, couche=bloc):
            expert = couche.mlp[-1]
            try:
                return couche.mlp(x), expert.aux
            finally:
                expert.aux = None
        sortie, aux = checkpoint(calcul, h, use_reentrant=False) if recalcul else calcul(h)
        h = h + sortie
        pertes.append(aux)
    return h, torch.stack(pertes).mean() if pertes else h.new_zeros(())


def flux_tokens(args, tok, arret):
    from donnees import charger_corpus
    from flux_donnees import documents_flux
    textes = documents_flux(args, False) if args.hf_dataset else [charger_corpus(args)[0]]
    for texte in textes:
        if arret.is_set():
            return
        yield BOS
        for i in range(0, len(texte), 65536):
            if arret.is_set():
                return
            yield from tok.encode(texte[i:i+65536], add_special_tokens=False).ids
        yield EOS


@torch.inference_mode()
def sonde(dossier, c, arret):
    """Deux préfixes ne différant que par la réponse. Même question en fin de fenêtre."""
    from inference_pages import charger_pages
    (modele, tok, dev), cache, _ = charger_pages(dossier, c["device"], 0, 1, False, etages_dynamiques=True)
    try:
        def ids(texte):
            return tok.encode(texte, add_special_tokens=False).ids
        choix = list(dict.fromkeys(v[0] for x in "123456789" if len(v:=ids(x))==1 and v[0]>3))
        cle, question = ids("Le code secret est "), ids(". Quel est le code secret ? Le code secret est ")
        t = c["contexte"]
        n = t-len(cle)-len(question)-1
        if n < 1 or len(choix)<2:
            return {"etat":"sonde incompatible avec le tokenizer ou le contexte"}
        motif = ids(" Un chemin traverse le village. La pluie tombe dans le jardin.")
        if not motif:
            return {"etat":"texte témoin vide"}
        fond = (motif * math.ceil(n/len(motif)))[:n]
        scores = []
        for reponse in choix[:2]:
            caches = [[None] for _ in range(c["layers"])]
            x = torch.tensor([cle+[reponse]+fond+question])
            for tranche in x.split(c["segment"], dim=1):
                if arret.is_set():
                    return {"etat":"interrompue"}
                logits = modele(tranche.to(dev), caches=caches, dernier_jeton=True)
            scores.append(logits[0,-1,choix[:2]].float().tolist())
        return dict(distance=t-len(cle)-1, succes=sum(s[i]>s[1-i] for i,s in enumerate(scores)),
                    essais=2, effet=round((scores[0][0]-scores[0][1])-(scores[1][0]-scores[1][1]),5))
    finally:
        cache.valeurs.clear()


def entrainer(args, arret):
    from hierarchie import Atelier
    origine = Path(args.base_longue)
    if origine.resolve()==args.out.resolve() or any(args.out.glob("page-*.pt")) or (args.out/"hierarchie.json").exists():
        raise ValueError("L’extension exige un nouveau dossier.")
    meta = json.loads((origine/"hierarchie.json").read_text())
    base = meta["architecture"]
    tok = Tokenizer.from_str(meta["tokenizer"]["json"])
    options = json.loads(args.parcours_int4)
    cible, segment, tours = options["cible"], options["segment"], options["tours"]
    if not (base["contexte"] <= cible <= 1048576 and 64 <= segment <= 4096 and 1 <= tours <= 10000):
        raise ValueError("Cible, segment ou nombre de parcours invalide.")
    ancien = base["attention_config"]
    a = dict(ancien, fenetres=options["fenetres"], distantes=options["distantes"],
             page=options["page"], cpu=True, bits=options.get("bits_kv",4))
    if getattr(args,"precision_experts",None) not in (None,base.get("precision_experts","int4")):
        raise ValueError("La précision des experts doit correspondre au checkpoint.")
    verifier(a, base["width"])
    if any(not valeur(a,"fenetres",i,0) for i in range(base["etages"])):
        raise ValueError("Une fenêtre locale positive est requise à chaque étage.")
    paliers = []
    t = base["contexte"]
    while t<cible or not paliers:
        t = min(2*t, cible)
        paliers.append(t)
    lots = options["lots"]
    if len(lots)!=len(paliers) or any(type(b)!=int or not 1<=b<=base["batch"] for b in lots):
        raise ValueError("Plan de lots INT4 incohérent.")
    objectif = meta["step"]+sum(math.ceil(t/segment)*tours for t in paliers)
    stream = flux_tokens(args, tok, arret)
    lecture=None
    if getattr(args,"atelier_corpus",None):
        from atelier_corpus import Lecture,bilan_segment
        if not args.atelier_corpus["packing"]:
            raise ValueError("Active le remplissage pour le contexte segmenté.")
        if not args.hf_dataset:
            from atelier_corpus import ouvrir_local
            args.textes_locaux=ouvrir_local(args)
        lecture=Lecture(args,tok,arret)
    if (getattr(args,"collectif",None) or {}).get("continu"):
        from collectif import capturer
        if lecture:
            reserve = Lecture(args,tok,arret,validation=True)
            def validation():
                for _ in range(64):
                    ligne=reserve.ligne(128)
                    if not ligne: break
                    t=torch.tensor(ligne[0])[None]
                    yield t[:,:-1], t[:,1:]
            capturer(args,validation(),validation=True)
        else:
            from flux_donnees import documents_flux
            from donnees import charger_corpus
            textes=documents_flux(args,True) if args.hf_dataset else [charger_corpus(args)[1]]
            def validation():
                for texte in textes:
                    t=torch.tensor([BOS,*tok.encode(texte[:32000],add_special_tokens=False).ids,EOS])[None]
                    yield t[:,:-1], t[:,1:]
            capturer(args,validation(),validation=True)
    debut = time.monotonic()
    historique = []
    for t,b in zip(paliers,lots,strict=True):
        if arret.is_set():
            return
        facteur = ancien.get("facteur",1)*(t/base["contexte"])**options["exposant"]
        c = dict(base, contexte=t, batch=b, attention_config=dict(a,facteur=facteur),
                 source={k:str(getattr(args,k,None)) for k in ("hf_dataset","hf_config","hf_split","hf_rows",
                         "text_field","data","train_file","val_file","streaming")},
                 segment=segment, deport=options["deport"], tokenizer=meta["tokenizer"],
                 device=args.device, lr=6e-5 if args.lr_auto or not args.lr else args.lr,
                 kernels=args.kernels or {}, cache_mio=args.cache_mio, stockage=args.stockage,
                 anticiper=args.anticiper, cache_adaptatif=getattr(args,"cache_adaptatif",False),
                 mode_experts=getattr(args,"mode_experts","standard"),retour_direct=getattr(args,"retour_direct",False), cache_predictif=getattr(args,"cache_predictif",False), ouverture_fusionnee=getattr(args,"ouverture_fusionnee",False), checkpointing=args.gradient_checkpointing,
                 sauvegarde_minutes=args.sauvegarde_minutes, refresh=min(args.refresh,math.ceil(t/segment)))
        if lecture:
            c["source"]["atelier_corpus"]=args.atelier_corpus
        from construction_int4 import configurer, calibrer_long
        from taux_pages import options as options_lr
        c.update(options_lr(args))
        configurer(c,args,base,math.ceil(t/segment)*tours)
        c.update(profondeur=getattr(args,"profondeur",1),placement_global=getattr(args,"placement_global","auto"),
                 auxiliaire=getattr(args,"auxiliaire",0.))
        c["collectif"]=getattr(args,"collectif",None)
        while True:
            atelier = Atelier(c,args.out,depart=origine)
            try:
                atelier.verifier()
                break
            except ValueError as exc:
                if not options["auto"] or b==1 or not str(exc).startswith(("VRAM insuffisante","RAM trop juste","Consolidation ·")):
                    raise
                del atelier
                b = c["batch"] = max(1,b//2)
                print(f"Budget réévalué · batch réduit à {b}",flush=True)
        if atelier.gpu:
            torch.cuda.reset_peak_memory_stats(atelier.device)
        print(f"Palier {t} · batch {b} · RoPE ×{facteur:g} · segment {segment}",flush=True)
        sauvegardes = Sauvegardes()
        suivi = atelier.suivi = SuiviDirect(atelier.pas,objectif,-1,0,sauvegardes)
        suivi.demarrer()
        paquet_complet = True
        try:
            for tour in range(tours):
                suivi.actualiser("Lecture du contexte")
                if lecture:
                    lignes=[lecture.ligne(t) for _ in range(b)]
                    if arret.is_set():
                        break
                    brut=[i for ligne in lignes for i in ligne[0]]
                else:
                    brut = list(islice(stream,b*(t+1)))
                if arret.is_set():
                    break
                if len(brut)!=b*(t+1):
                    raise ValueError("Corpus épuisé avant la fin du palier. Ajoute du texte ou réduis le nombre de parcours.")
                texte = torch.tensor(brut).view(b,t+1)
                del brut
                atelier.caches = [[[None] for _ in blocs] for blocs in atelier.model.etages]
                docs = 0
                pos = 0
                while pos<t:
                    if arret.is_set():
                        break
                    fin = min(t,pos+atelier.taille_paquet(c["refresh"])*segment)
                    paquet = [(texte[:,j:min(t,j+segment)],texte[:,j+1:min(t,j+segment)+1])
                              for j in range(pos,fin,segment)]
                    docs += int((texte[:,pos+1:fin+1]==EOS).sum())
                    atelier.progression = dict(bits_kv=a["bits"],cible=cible,palier=t,position=fin,tour=tour+1,tours=tours,
                                               segment=segment,documents_termines=docs,mesures=historique.copy())
                    paquet_complet = False
                    if getattr(args,"collectif",None):
                        from collectif import capturer
                        capturer(args,paquet)
                    stats = atelier.paquet(paquet,bilan_segment(lecture,lignes,fin,t) if lecture else None)
                    volume=b*(fin-pos)
                    paquet_complet = True
                    suivi.avancer(atelier.pas,b*(fin-pos),0,atelier.calendrier.dernier)
                    pos = fin
                    print("avec",json.dumps(dict(stats,objectif=objectif,tokens=atelier.lus,
                          seconds=time.monotonic()-debut,tokens_paquet=volume,lr_effectif=atelier.calendrier.dernier)),flush=True)
                if arret.is_set():
                    break
        finally:
            try:
                # Ne jamais publier un mélange de deux pas si un étage a échoué.
                if paquet_complet:
                    atelier.sauver_ram(final=True)
            finally:
                suivi.fermer()
                sauvegardes.fermer()
        del atelier
        if arret.is_set():
            return
        origine = args.out
        if options["sonde"]:
            print(f"Rappel à distance · palier {t}",flush=True)
            mesure = dict(palier=t, **sonde(origine,c,arret))
            historique.append(mesure)
            print("Rappel à distance",json.dumps(mesure,ensure_ascii=False),flush=True)
            index = origine/"hierarchie.json"
            info = json.loads(index.read_text())
            info["progression"]["mesures"] = historique
            ecrire_atomique(index,info,json_format=True)
            if options.get("seuil") and mesure.get("succes",0)<2:
                print("Parcours suspendu · rappel inférieur à 2/2. Checkpoint conservé.",flush=True)
                break
    if not arret.is_set() and getattr(args,"controleur_auto",False) and c["etages"]>=3:
        calibrer_long(args,tok,arret)
