"""Branches paginées issues d’une base immuable et assemblage avant réalignement."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch


def manifeste(d):
    m=json.loads((d/"hierarchie.json").read_text())
    if m.get("progression") or m["generation"] not in (0,1) or not m.get("step"):
        raise ValueError("Il faut une génération INT4 complète sans contexte segmenté.")
    return m


def page(d,m,i):
    p=d/f"page-{m['generation']}-{i}.pt"
    if p.is_symlink() or not p.is_file():
        raise ValueError(f"Page absente ou lien symbolique interdit · {p}")
    return p


def signature(d):
    m=manifeste(d)
    h=hashlib.sha256(json.dumps(m,sort_keys=True).encode())
    for i in ["token",*range(m["architecture"]["etages"])]:
        with page(d,m,i).open("rb") as fichier:
            h.update(hashlib.file_digest(fichier,"sha256").digest())
    if manifeste(d)!=m:raise ValueError("Base modifiée pendant la lecture.")
    return h.hexdigest()


def preparer(a):
    if a.base_longue or a.cycle_etages or a.ajouter_etage or a.greffer_etage0:
        raise ValueError("Sépare les changements d’architecture de la spécialisation et de la couture.")
    if a.stockage=="standard" or sum((a.branche_int4 is not None,a.couture_int4,bool(a.sft)))!=1:
        raise ValueError("Choisis un seul parcours INT4 avec --stockage ram ou disque.")
    if bool(a.base_construction)==bool(a.reprendre_pages) or not a.out:
        raise ValueError("Indique --out et soit --base-construction DOSSIER, soit --reprendre-pages.")
    m=manifeste(a.base_construction or a.out)
    b=m["architecture"]
    for k in ("width","layers","etages","experts","top_k","partage","porte_contexte","attention_config",
              "tranche","seed","couches_etages","experts_etages","top_k_etages","largeurs_experts","largeurs_partages"):
        setattr(a,k,b.get(k))
    a.context=b["contexte"]
    a.vocab_size=b["vocab"]
    a.modes=["avec" if b["contexte_direct"] else "sans"]
    if a.branche_int4 is not None:
        if not 0<=a.branche_int4<a.etages or a.collectif or a.construction_int4 or a.profondeur not in (None,1):
            raise ValueError("Branche locale · choisis un étage existant, sans consolidation ni arbitre.")
        if a.base_construction and (m.get("branche") or m.get("fusion")):
            raise ValueError("Utilise une base commune déjà réalignée.")
        a.construction_int4=dict(actif=a.branche_int4,joint=0)
        a.profondeur=1
    if a.couture_int4:
        if not a.base_construction and not m.get("couture_int4"):
            raise ValueError("Cette reprise ne provient pas d’une couture INT4.")
        if a.etages<2 or a.construction_int4 or m.get("branche") or m.get("progression") or m.get("sft_masque"):
            raise ValueError("La couture nécessite une base complète ou fusionnée multi-étages, sans gel, segmentation ni SFT.")
        a.profondeur=0
        a.auxiliaire=0.
        a.controleur_auto=a.etages>=3
    if a.sft and not a.base_construction and not m.get("sft_masque"):
        raise ValueError("Pour commencer le SFT, crée un nouveau dossier avec --base-construction.")
    if a.sft and (m.get("fusion") or m.get("branche")):
        raise ValueError("Termine la couture avant le SFT.")


def fusionner(base,branches,out):
    base,out=Path(base),Path(out)
    if out.exists() or out.is_symlink():
        raise ValueError("Choisis un nouveau dossier pour la fusion.")
    m=manifeste(base)
    if m.get("branche") or m.get("fusion"):raise ValueError("Base non réalignée.")
    cle=signature(base)
    arch=m["architecture"]
    def schema(a):return {k:v for k,v in a.items() if k not in ("source","batch")}
    def lecture(p):return torch.load(p,map_location="cpu",weights_only=True,mmap=True)
    vocab=lecture(page(base,m,"token"))
    poids=vocab["poids"]["weight"]
    sources={}
    for d in map(Path,branches):
        b=manifeste(d)
        info=b.get("branche") or {}
        i=info.get("etage")
        if (info.get("base")!=cle or type(i)!=int or not 0<=i<arch["etages"] or i in sources
                or b["step"]<=m["step"] or b.get("etage_actif")!=i or b.get("consolidation_int4")
                or schema(b["architecture"])!=schema(arch) or b["tokenizer"]!=m["tokenizer"]):
            raise ValueError(f"Branche incompatible, non entraînée ou répétée · {d}")
        if not torch.equal(poids,lecture(page(d,b,"token"))["poids"]["weight"]):
            raise ValueError(f"Vocabulaire modifié · {d}")
        sources[i]=(d,b)
    if not sources:raise ValueError("Il manque les branches.")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".fusion-") as tmp:
        dest=Path(tmp)/"assemblage"
        dest.mkdir()
        for i in range(arch["etages"]):
            d,b=sources.get(i,(base,m))
            cible=dest/f"page-0-{i}.pt"
            shutil.copyfile(page(d,b,i),cible)
            if i in sources:
                verifier_page(lecture(page(base,m,i)),lecture(cible))
                if manifeste(d)!=b:raise ValueError("Branche modifiée pendant la copie.")
        # Les arbitres et les mesures de la base ne décrivent plus ce modèle.
        torch.save({k:vocab[k] for k in ("poids","opt")},dest/"page-0-token.pt")
        if manifeste(base)!=m:raise ValueError("La base a changé pendant la fusion.")
        resultat=dict(architecture=arch,tokenizer=m["tokenizer"],generation=0,step=m["step"],
                      tokens=m.get("tokens",0),params=m["params"],etage_actif=-1,
                      fusion=dict(base=cle,pas_par_etage={i:b["step"]-m["step"] for i,(_,b) in sources.items()}))
        (dest/"hierarchie.json").write_text(json.dumps(resultat))
        dest.rename(out)
    return out


def verifier_page(base,branche):
    def structure(x):
        if torch.is_tensor(x):return x.shape,x.dtype
        if isinstance(x,dict):return {k:structure(v) for k,v in x.items()}
        return [structure(v) for v in x]
    if "opt" not in branche or any(structure(base[k])!=structure(branche[k]) for k in ("commun","banques")):
        raise ValueError("Dimensions ou format d’une page incompatibles.")
