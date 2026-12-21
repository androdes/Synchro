"""Generate a Gradio Space from a public Synchro BF16 repository."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from pydantic import BaseModel, Field, StrictBool

RACINE = Path(__file__).resolve().parent
MOTEUR = ("config.py", "modele.py", "modeling_syncro.py", "contexte_long.py", "optimiseurs.py")


class OptionsSpace(BaseModel):
    modele: str
    repo_id: str
    space_id: str
    public: StrictBool = False
    actualiser: StrictBool = False
    mode: Literal["Assistant", "Complétion / Completion"] = "Assistant"
    maximum: int = Field(default=64, ge=1, le=256)
    temperature: float = Field(default=.65, ge=0, le=1.5)
    top_p: float = Field(default=.9, ge=.05, le=1)


def verifier_predictions(run, paquet):
    import torch
    from export_hf import configuration, lire_checkpoint, noms_publics, poids_inference
    from modeling_syncro import construire_modele, jetons_prompt
    from safetensors.torch import load_file
    from space_template.runtime import charger
    with TemporaryDirectory() as tmp, torch.inference_mode():
        ck, state, _ = lire_checkpoint(Path(run), Path(tmp))
        config = configuration(ck)
        if config["vision"] or set(config.get("attention_config", {})) - {"groupe"}:
            raise ValueError("Le Space exige un modèle texte à attention standard.")
        if sum(x.numel() for x in state.values()) > 500_000_000:
            raise ValueError("Ce profil CPU accepte au maximum 500 M de paramètres.")
        public = noms_publics(poids_inference(ck, state))
        poids = load_file(paquet / "model.safetensors")
        if public.keys() != poids.keys() or any(
                not torch.equal(t.cpu().bfloat16(), poids[n]) for n,t in public.items()):
            raise ValueError("Les poids du dépôt ne correspondent pas au checkpoint sélectionné.")
        reference = construire_modele(config)
        reference.load_state_dict({k:v.cpu().bfloat16().float() for k,v in state.items()}, assign=True)
        reference.eval()
        demo, tok = charger(paquet, config)
        original = (ck.get("tokenizer") or {}).get("json")
        if not original:
            original = (Path(run)/"tokenizer_bpe.json").read_text(encoding="utf-8")
        from tokenizers import Tokenizer
        if Tokenizer.from_str(original).to_str() != tok.to_str():
            raise ValueError("Tokenizer différent du checkpoint.")
        for phrase in ("Bonjour", "La porte était ouverte", "\n\nHuman: Hello!\n\nAssistant:"):
            x = torch.tensor([jetons_prompt(tok, phrase)[:config["contexte"]]])
            a = reference(x, dernier_jeton=True)
            b = demo(x, dernier_jeton=True)
            if not torch.isfinite(a).all() or not torch.equal(a,b):
                raise ValueError("Prédictions différentes. Publication bloquée.")
        return config, len(public)


def preparer_space(run, c, job):
    from huggingface_hub import HfApi, snapshot_download
    from publication_corpus import verifier_depot
    for nom in (c.repo_id,c.space_id):
        verifier_depot(nom)
    job["phase"]="download"
    info = HfApi(token=False).model_info(c.repo_id, files_metadata=True)
    noms = ["model.safetensors","tokenizer_bpe.json"]
    tailles = {f.rfilename:f.size for f in info.siblings}
    if info.private or info.gated or not all(tailles.get(n) for n in noms):
        raise ValueError("Choisis un dépôt Synchro BF16 public avec tokenizer.")
    if sum(tailles[n] for n in noms)>1_100_000_000:
        raise ValueError("Ce profil CPU accepte au maximum 500 M de paramètres.")
    paquet = Path(snapshot_download(c.repo_id, revision=info.sha, token=False, allow_patterns=noms))
    job["phase"]="compare"
    arch, count = verifier_predictions(run, paquet)
    if c.maximum >= arch["contexte"]:
        raise ValueError("Réduis la réponse pour laisser de la place au message.")
    params = dict(model=c.repo_id, revision=info.sha, architecture=arch,
                  mode=c.mode, maximum=c.maximum, temperature=c.temperature, top_p=c.top_p)
    fichiers = {n:(RACINE/n).read_bytes() for n in MOTEUR}
    for n in ("app.py","runtime.py"):
        fichiers[n]=(RACINE/"space_template"/n).read_bytes()
    fichiers["space.json"]=json.dumps(params, indent=2).encode()
    fichiers["requirements.txt"]=b"torch>=2.5,<3\nsafetensors>=0.5\ntokenizers>=0.20\nhuggingface_hub>=1,<2\n"
    fichiers["README.md"]=f"""---
title: {c.repo_id.split('/')[-1]}
emoji: 💬
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
models:
- {c.repo_id}
short_description: Synchro Studio · Chat and text completion
---

# {c.repo_id.split('/')[-1]}

[Model](https://huggingface.co/{c.repo_id}/tree/{info.sha}) · [Synchro Studio](https://github.com/androdes/Synchro)

Try a conversation or continue a single passage. Only recent complete turns that fit the context are retained.
This experimental model may repeat itself or produce inaccurate answers. Avoid entering sensitive data.

Essaie le dialogue ou la suite d’un texte. Seuls les échanges récents qui tiennent dans le contexte sont repris.
Ce modèle expérimental peut se répéter ou se tromper. Évite les données sensibles.

The runtime reads {count} verified tensors from the pinned BF16 export and uses the final output of {arch['etages']} stages.
""".encode()
    return fichiers, count


def publier_space(run, c, api, job, revision=None):
    from huggingface_hub import CommitOperationAdd
    fichiers,count = preparer_space(run,c,job)
    job["phase"]="space"
    if not c.actualiser:
        api.create_repo(c.space_id,repo_type="space",space_sdk="gradio",private=not c.public,exist_ok=False)
    info=api.space_info(c.space_id)
    if (info.private == c.public or info.sdk != "gradio" or (revision and info.sha!=revision)
            or (c.actualiser and not revision and "space.json" not in {f.rfilename for f in info.siblings})):
        raise ValueError("Vérifie le Space Synchro et sa visibilité. Aucun fichier remplacé.")
    commit=api.create_commit(repo_id=c.space_id,repo_type="space",parent_commit=info.sha,
        operations=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=b) for n,b in fichiers.items()],
        commit_message="Deploy verified Synchro Studio chat and text completion")
    return dict(space=c.space_id,revision=commit.oid,tensors=count)
