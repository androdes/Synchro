"""Plan de croissance des checkpoints paginés et calibration sur leur révision exacte."""
import json
from itertools import islice
from pathlib import Path

from config import dimensions_experts, repartition_etages, champs_repartition, champs_largeurs


def profils(arch):
    return (*repartition_etages(arch["layers"], arch["etages"], arch["experts"], arch["top_k"],
                                **champs_repartition(arch)),
            *dimensions_experts(arch["width"], arch["etages"], **champs_largeurs(arch)))


def agrandir(base, ajout):
    if base["etages"] >= 32 or base["layers"] + ajout["couches"] > 128:
        raise ValueError("Limite de 32 étages et 128 couches. Réduis le nouvel étage.")
    if not 1 <= ajout["top_k"] <= ajout["experts"] <= 128:
        raise ValueError("Le Top-K doit être compris entre 1 et le nombre d’experts.")
    l,e,k,h,q = profils(base)
    return dict(base, etages=base["etages"]+1, layers=base["layers"]+ajout["couches"],
                experts=max(*e,ajout["experts"]), couches_etages=[*l,ajout["couches"]],
                experts_etages=[*e,ajout["experts"]], top_k_etages=[*k,ajout["top_k"]],
                largeurs_experts=[*h,ajout["specialiste"]], largeurs_partages=[*q,ajout["partage"]])


def configurer(c, args, base, pas):
    plan = getattr(args, "construction_int4", None) or {}
    if plan.get("ajout"):
        if not base:
            raise ValueError("L’ajout exige un checkpoint INT4.")
        arch = agrandir(base,plan["ajout"])
        # En parcours long, l’architecture du palier suivant inclut déjà l’ajout.
        for cle in ("etages","layers","experts","couches_etages","experts_etages","top_k_etages",
                    "largeurs_experts","largeurs_partages"):
            c[cle] = arch[cle]
    actif = plan.get("actif",-1)
    if not -1 <= actif < c["etages"] or plan.get("ajout") and actif != c["etages"]-1:
        raise ValueError("Sélectionne le nouvel étage comme étage actif.")
    if actif >= 0 and not base and actif != 0:
        raise ValueError("Commence par E0 ou sélectionne un checkpoint.")
    joint = plan.get("joint",0) if actif>0 else 0
    if not -1 <= joint <= pas:
        raise ValueError("Les pas de consolidation doivent tenir dans le budget de la phase.")
    c.update(actif=actif, budget_phase=pas, auto_joint=joint==-1,
             joint=max(1,(pas+10)//20) if joint==-1 else joint)


def calibrer_pages(dossier, ids=None, texte=None, progression=print, automatique=False):
    from inference_pages import charger_pages
    import controleur_sortie as sortie
    index = Path(dossier)/"hierarchie.json"
    revision = index.stat().st_mtime_ns
    if automatique and len(ids)<512:
        print("Contrôleur ignoré · validation trop courte (512 tokens minimum).",flush=True)
        return
    (modele,tok,_), cache, pas = charger_pages(Path(dossier),"cpu",0,False,False)
    try:
        if texte is not None:
            ids = tok.encode(texte,add_special_tokens=False).ids
        resultat = sortie.entrainer(modele,ids,progression)
        resultat["bilan"].update(automatique=automatique,pas=pas)
        sortie.enregistrer(index,revision,resultat)
        print("Contrôleur INT4",json.dumps(resultat["bilan"]),flush=True)
        return resultat["bilan"]
    finally:
        cache.valeurs.clear()


def calibrer_long(args, tok, arret):
    from donnees import charger_corpus
    from flux_donnees import documents_flux
    if getattr(args,"atelier_corpus",None):
        from atelier_corpus import Lecture
        ligne=Lecture(args,tok,arret,validation=True).ligne(2048)
        if ligne and not arret.is_set():
            calibrer_pages(args.out,ids=ligne[0][1:],automatique=True)
        return
    textes = documents_flux(args,True) if args.hf_dataset else [charger_corpus(args)[1]]
    ids = list(islice((i for texte in textes if not arret.is_set()
                       for i in tok.encode(texte[:32768],add_special_tokens=False).ids),2048))
    if not arret.is_set():
        calibrer_pages(args.out, ids=ids, automatique=True)
