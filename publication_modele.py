"""Publication d'un paquet d'inférence produit par le Studio."""
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, StrictBool
from publication_corpus import correspond, empreinte_fichier, verifier_depot


class PublicationModele(BaseModel):
    modele: str
    repo_id: str
    format: Literal["bf16", "Q8_0", "F32"]
    public: StrictBool


def publier_modele(api, dossier, choix, job):
    from huggingface_hub import CommitOperationAdd
    from export_hf import FICHIERS_PUBLICS, verifier_export_public
    from ollama_local.gguf_syncro import nom_public

    verifier_depot(choix.repo_id)
    dossier = Path(dossier)
    if choix.format == "bf16":
        verifier_export_public(dossier)
        noms = FICHIERS_PUBLICS
    else:
        noms = {"README.md", "Modelfile", nom_public(choix.format)}
    if dossier.is_symlink() or set(p.name for p in dossier.iterdir()) != noms:
        raise ValueError("Paquet d’inférence invalide.")
    fichiers = {}
    for nom in sorted(noms):
        p = dossier / nom
        if p.is_symlink() or not p.is_file():
            raise ValueError("Paquet d’inférence invalide.")
        fichiers[nom] = dict(size=p.stat().st_size, sha256=empreinte_fichier(p))

    depot = choix.repo_id
    try:
        job.update(phase="create")
        api.create_repo(depot, repo_type="model", private=True, exist_ok=False)
        info = api.model_info(depot)
        if not info.private or info.id.lower() != depot.lower() or any(
                f.rfilename != ".gitattributes" for f in info.siblings):
            raise ValueError("Dépôt inattendu. Envoi interrompu.")
        job.update(phase="upload")
        commit = api.create_commit(repo_id=depot, repo_type="model", parent_commit=info.sha,
            operations=[CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(dossier/n)) for n in fichiers],
            commit_message="Publish Synchro inference package · " + choix.format)
        job.update(phase="verify")
        info = api.model_info(depot, files_metadata=True)
        recus = {f.rfilename:f for f in info.siblings if f.rfilename != ".gitattributes"}
        if (not info.private or info.sha != commit.oid or recus.keys() != fichiers.keys()
                or any(not correspond(recus[n], dossier/n, v) for n,v in fichiers.items())):
            raise ValueError("Contrôle des fichiers impossible. Publication suspendue.")
        if choix.public:
            job.update(phase="public")
            api.update_repo_settings(depot, repo_type="model", private=False)
            info = api.model_info(depot, token=False)
            if info.private or info.sha != commit.oid:
                raise ValueError("Vérifie la visibilité du modèle sur Hugging Face.")
        return dict(repo_id=info.id, public=choix.public, revision=info.sha)
    except Exception as exc:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code == 409 and job["phase"] == "create":
            raise ValueError("Ce dépôt existe déjà. Choisis un nouveau nom pour ne rien écraser.") from None
        if code in (401, 403):
            raise ValueError("Vérifie le jeton et les droits d’écriture sur ce compte Hugging Face.") from None
        if isinstance(exc, ValueError) and code is None:
            raise
        raise ValueError("Envoi interrompu. Vérifie le dépôt et la connexion à Hugging Face.") from None
