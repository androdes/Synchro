"""Convertit un checkpoint texte Syncro en GGUF F32 ou Q8_0 pour le runner local."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

import numpy as np
import torch

from export_hf import configuration, lire_checkpoint

from config import ESSAIS, HERE, champs_repartition, repartition_etages, dimensions_experts, champs_largeurs


def largeurs(config):
    d=config["width"]
    h,s=dimensions_experts(d,config["etages"],**champs_largeurs(config))
    if not config["experts"]:return 3*d,2*d
    if len(set(h))!=1 or (config["partage"] and max(s)>2*d):
        raise ValueError("GGUF Syncro exige des spécialistes de même largeur et un partage au plus égal à deux fois la largeur du modèle.")
    return h[0],2*d

TEMPLATE = (
    "{% for m in messages if m.role == 'system' %}System: {{ m.content }}{% endfor %}"
    "{% for m in messages if m.role != 'system' %}"
    "{{ '\\n\\nHuman: ' if m.role == 'user' else '\\n\\nAssistant: ' }}{{ m.content }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '\\n\\nAssistant:' }}{% endif %}"
)


def ecrire_tokenizer(writer, gguf, contenu, vocab):
    source = json.loads(contenu)
    pre, modele = source["pre_tokenizer"], source["model"]
    if (pre is None or pre["type"] != "ByteLevel" or not pre.get("use_regex", True)
            or pre["add_prefix_space"] or source["decoder"]["type"] != "ByteLevel"
            or source["normalizer"] is not None or source["post_processor"] is not None
            or source["padding"] is not None or source["truncation"] is not None
            or modele["type"] != "BPE" or modele.get("byte_fallback")
            or modele.get("dropout") or modele.get("continuing_subword_prefix")
            or modele.get("end_of_word_suffix") or modele.get("ignore_merges")):
        raise ValueError("Le runner natif accepte les checkpoints texte Syncro à tokenizer BPE ByteLevel.")
    jetons = sorted(modele["vocab"], key=modele["vocab"].get)
    if len(jetons) != vocab or jetons[:4] != ["[PAD]", "[BOS]", "[UNK]", "[EOS]"]:
        raise ValueError("Vocabulaire ou identifiants spéciaux Syncro inattendus.")
    if {j["content"] for j in source["added_tokens"]} != set(jetons[:4]):
        raise ValueError("Jeu de jetons spéciaux inattendu.")
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(jetons)
    types = [gguf.TokenType.CONTROL, gguf.TokenType.CONTROL, gguf.TokenType.UNKNOWN, gguf.TokenType.CONTROL]
    writer.add_token_types(types + [gguf.TokenType.NORMAL] * (vocab - len(types)))
    writer.add_token_merges([m if isinstance(m, str) else " ".join(m) for m in modele["merges"]])
    writer.add_pad_token_id(0)
    writer.add_bos_token_id(1)
    writer.add_unk_token_id(2)
    writer.add_eos_token_id(3)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(False)
    writer.add_add_space_prefix(False)
    writer.add_chat_template(TEMPLATE)


class Pages:
    """Une seule page ouverte à la fois, sans matérialiser les moments Lion."""
    def __init__(self, dossier, meta):
        self.dossier,self.meta=dossier,meta
        self.indice=None

    def ouvrir(self,i):
        from fusion_int4 import page
        if self.indice!=i:
            self.data=torch.load(page(self.dossier,self.meta,i),weights_only=True,map_location="cpu",mmap=True)
            self.indice=i
        return self.data

    def __getitem__(self,nom):
        if nom=="token.weight":return self.ouvrir("token")["poids"]["weight"]
        groupe,i,cle=nom.split(".",2)
        return self.ouvrir(int(i))["commun"][("0." if groupe=="etages" else "1.")+cle]

    def experts(self,orig,idx,suffixe):
        from contexte_long import deplier
        _,i,j=orig.split(".")
        a=self.meta["architecture"]
        d=a["width"]
        h,_=largeurs(a)
        pas=((2*h*d+h+d+127)//128)*128
        debut,forme={(0,"weight"):(0,(h,d)),(2,"weight"):(h*d,(d,h)),
                     (0,"bias"):(2*d*h,(h,)),(2,"bias"):(2*d*h+h,(d,))}[idx,suffixe]
        for codes,echelles,*_ in self.ouvrir(int(i))["banques"][int(j)]:
            # Décoder seulement les blocs de 128 couvrant la projection demandée.
            fin=debut+int(np.prod(forme))
            lo,hi=debut//128,(fin+127)//128
            if a.get("precision_experts")=="bf16":
                yield codes.view(-1,pas)[:,debut:fin].reshape(-1,*forme).float().contiguous().numpy()
                continue
            z=codes.view(-1,pas//128,64)[:,lo:hi]
            e=echelles.view(-1,pas//128,1)[:,lo:hi]
            poids=deplier((z,e),"cpu",torch.float32).flatten(1)
            yield poids[:,debut%128:debut%128+fin-debut].reshape(-1,*forme).contiguous().numpy()


def ecrire_poids(writer, config, etat, gguf, quantification):
    # Le répertoire est écrit avant les données. Ne conserver que les recettes de lecture.
    sorties=[]
    def ajouter(nom,forme,lire):
        q8=quantification=="Q8_0" and nom.endswith(".weight") and len(forme)>=2 and forme[-1]%32==0
        dtype=gguf.GGMLQuantizationType.Q8_0 if q8 else gguf.GGMLQuantizationType.F32
        octets=int(np.prod(forme))
        octets=octets//32*34 if q8 else octets*4
        writer.add_tensor_info(nom,forme,np.dtype("float32"),octets,raw_dtype=dtype)
        sorties.append((nom,lire,dtype,octets,q8))

    def tenseur(destination, origine):
        forme=list(etat[origine].shape)
        # Le runner réserve 2d au partagé. Des neurones nuls préservent GELU et les biais.
        axe=0 if "ffn_up_shexp." in destination else 1 if "ffn_down_shexp.weight" in destination else None
        if axe is not None:forme[axe]=2*config["width"]
        def morceaux():
            x=etat[origine]
            if axe is not None and x.shape[axe]!=forme[axe]:
                cible=x.new_zeros(forme)
                cible.narrow(axe,0,x.shape[axe]).copy_(x)
                x=cible
            for t in x.split(512,dim=0):
                yield t.float().contiguous().numpy()
        ajouter(destination,tuple(forme),morceaux)

    def pile(destination,origine,idx,suffixe,nombre):
        def morceaux():
            if isinstance(etat,Pages):
                yield from etat.experts(origine,idx,suffixe)
            else:
                for i in range(nombre):
                    yield etat[f"{origine}.mlp.1.experts.{i}.{idx}.{suffixe}"].float().contiguous().numpy()
        d=config["width"]
        h,_=largeurs(config)
        forme=(h,d) if idx==0 else (d,h)
        ajouter(destination,(nombre,*(forme if suffixe=="weight" else forme[:1])),morceaux)

    def lineaire(destination, origine):
        for suffixe in ("weight", "bias"):
            tenseur(f"{destination}.{suffixe}", f"{origine}.{suffixe}")

    tenseur("token_embd.weight", "token.weight")
    lineaire("output_norm", f"normes_sortie.{config['etages'] - 1}")
    base, reste = divmod(config["layers"], config["etages"])
    couche = 0
    for etage in range(config["etages"]):
        for bloc in range(base + (etage < reste)):
            origine = f"etages.{etage}.{bloc}"
            dest = f"blk.{couche}"
            for a, b in (("attn_norm", "norm_attention"), ("attn_qkv", "qkv"),
                         ("attn_output", "proj"), ("ffn_norm", "mlp.0")):
                lineaire(f"{dest}.{a}", f"{origine}.{b}")

            nombre = config["experts"]
            if nombre:
                lineaire(f"{dest}.ffn_gate_inp", f"{origine}.mlp.1.routeur")
                for nom, idx in (("up", 0), ("down", 2)):
                    for suffixe in ("weight", "bias"):
                        pile(f"{dest}.ffn_{nom}_exps.{suffixe}",origine,idx,suffixe,nombre)
                    if config["partage"]:
                        lineaire(f"{dest}.ffn_{nom}_shexp", f"{origine}.mlp.1.partage.{idx}")
            else:
                lineaire(f"{dest}.ffn_up", f"{origine}.mlp.1")
                lineaire(f"{dest}.ffn_down", f"{origine}.mlp.3")
            couche += 1
    if quantification=="Q8_0" and not any(x[-1] for x in sorties):
        raise ValueError("Q8_0 exige une largeur multiple de 32.")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.write_padding(writer.fout[0],writer.fout[0].tell())
    # Une seule sortie, un seul alignement par tenseur, jamais de GGUF F32 temporaire.
    if sys.byteorder!="little":raise ValueError("Cet export exige une machine little-endian.")
    for nom,lire,dtype,attendu,q8 in sorties:
        total=0
        for morceau in lire():
            if q8:morceau=gguf.quantize(morceau,dtype)
            morceau.tofile(writer.fout[0])
            total+=morceau.nbytes
        if total!=attendu:raise ValueError(f"Taille du tenseur incompatible · {nom}")
        writer.write_padding(writer.fout[0],total)


def module_gguf():
    module = HERE / ".ollama-syncro" / "llama-src" / "gguf-py"
    if not module.is_dir():
        raise FileNotFoundError("Prépare le runner avec bash ollama_local/compiler_natif.sh.")
    sys.path.insert(0, str(module))
    try:
        import gguf
    finally:
        sys.path.remove(str(module))
    return gguf


def verifier_profil_gguf(config):
    if set(config.get("attention_config") or {}) - {"groupe"}:
        raise ValueError("Attention personnalisée non prise en charge par cet export GGUF.")
    if config.get("porte_contexte"):
        raise ValueError("Le moteur GGUF actuel ne prend pas en charge les portes de contexte apprises.")
    if config.get("vision"):
        raise ValueError("Le runner GGUF natif actuel accepte les checkpoints texte.")
    largeurs(config)
    dimensions = (config["layers"], config["etages"], config["experts"], config["top_k"])
    couches, experts, seuils = repartition_etages(*dimensions, **champs_repartition(config))
    k = seuils[0]
    if repartition_etages(*dimensions[:3], k) != (couches, experts, seuils):
        raise ValueError("Le runner GGUF actuel requiert le profil d’étages standard. Utilise le checkpoint Syncro pour ce modèle asymétrique.")
    return k


def exporter_gguf(run, out, quantification="F32"):
    if quantification not in ("F32","Q8_0"):raise ValueError("Choisis F32 ou Q8_0.")
    gguf = module_gguf()

    run, out = Path(run).expanduser(), Path(out).expanduser().absolute()
    if not run.exists():
        run = ESSAIS / run
    if out.suffix.lower() != ".gguf" or out.exists() or out.is_symlink():
        raise ValueError("Choisis un nouveau fichier de sortie .gguf.")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    with TemporaryDirectory(prefix=".syncro-gguf-", dir=out.parent) as tmp:
        dossier = Path(tmp)
        index=run/"hierarchie.json"
        if index.is_file():
            from fusion_int4 import manifeste
            checkpoint=manifeste(run)
            if checkpoint.get("fusion") or checkpoint.get("branche"):
                raise ValueError("Termine la couture avant la diffusion.")
            etat=Pages(run,checkpoint)
            checkpoint=dict(checkpoint["architecture"],tokenizer=checkpoint["tokenizer"])
        else:
            checkpoint, etat, _ = lire_checkpoint(run, dossier)
        config = configuration(checkpoint)
        top_k = verifier_profil_gguf(config)
        largeur = config["width"]
        tetes = largeur // 64 if largeur >= 256 and largeur % 64 == 0 else 4
        provisoire = dossier / out.name
        writer = gguf.GGUFWriter(provisoire, "syncro")
        writer.add_name("Syncro")
        writer.add_file_type(gguf.LlamaFileType.ALL_F32 if quantification=="F32" else gguf.LlamaFileType.MOSTLY_Q8_0)
        if quantification=="Q8_0":writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        writer.add_context_length(config["contexte"])
        writer.add_embedding_length(largeur)
        writer.add_block_count(config["layers"])
        writer.add_feed_forward_length(largeurs(config)[0])
        writer.add_head_count(tetes)
        writer.add_head_count_kv(tetes)
        writer.add_rope_dimension_count(largeur//tetes)
        writer.add_rope_freq_base(10000.)
        writer.add_layer_norm_eps(1e-5)
        writer.add_uint32("syncro.stage_count", config["etages"])
        writer.add_bool("syncro.direct_context", config["contexte_direct"])
        writer.add_bool("syncro.shared_expert", bool(config["experts"] and config["partage"]))
        if config["experts"]:
            writer.add_expert_count(config["experts"])
            writer.add_expert_used_count(top_k)
        ecrire_tokenizer(writer, gguf, checkpoint["tokenizer"]["json"], config["vocab"])
        try:
            ecrire_poids(writer,config,etat,gguf,quantification)
            if isinstance(etat,Pages) and manifeste(run)!=etat.meta:
                raise ValueError("Checkpoint modifié pendant l’export.")
        finally:
            writer.close()
        # Publie le résultat complet sans écraser un autre export concurrent.
        out.hardlink_to(provisoire)
    return out


NOM_GGUF_PUBLIC = "syncro-f32.gguf"
FICHIERS_GGUF_PUBLICS = frozenset({NOM_GGUF_PUBLIC, "syncro-q8_0.gguf", "README.md", "Modelfile"})


def nom_public(quantification):
    if quantification not in ("F32","Q8_0"):raise ValueError("Quantification GGUF inconnue.")
    return "syncro-"+quantification.lower()+".gguf"


def fiche_gguf(titre, contexte, quantification="F32"):
    nom=nom_public(quantification)
    return f"""---
language: [fr, en]
tags: [gguf, text-generation, syncro]
---

# {titre}

Modèle expérimental de génération de texte. Fenêtre de contexte de {contexte}
tokens. Les réponses et le code générés peuvent contenir des erreurs.

## Import dans Ollama Syncro / Import into Ollama Syncro

`{nom}` contient les poids {quantification} et le tokenizer. Placez-le à côté du
`Modelfile` fourni, puis lancez les commandes ci-dessous avec la version
modifiée d’Ollama qui prend en charge les modèles Syncro. L’inférence
fonctionne sur CPU sans PyTorch, directement à partir du GGUF.

`{nom}` includes the {quantification} weights and tokenizer. Place it next to
the supplied `Modelfile` and run the commands below with a modified Ollama
build supporting Syncro models. CPU inference runs directly from the GGUF
without PyTorch.

```bash
ollama create syncro -f Modelfile
ollama run syncro
```
"""


def preparer_publication_gguf(run, dossier, repo_id=None, quantification="F32"):
    """Prépare les fichiers publics dans un dossier publié en une seule opération."""
    from export_hf import titre_public

    titre = titre_public(repo_id)
    dossier.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".publication-gguf-", dir=dossier.parent) as tmp:
        paquet = Path(tmp) / "publication"
        paquet.mkdir()
        poids = exporter_gguf(run, paquet / nom_public(quantification), quantification)
        with poids.open("rb") as fichier:
            if fichier.read(4) != b"GGUF":
                raise ValueError("Le fichier généré ne possède pas un en-tête GGUF valide.")
        module = module_gguf()
        lecteur = module.GGUFReader(poids, "r")
        if lecteur.get_field("general.architecture").contents() != "syncro" or not lecteur.tensors:
            raise ValueError("Le GGUF généré ne contient pas un modèle Syncro.")
        contexte = lecteur.get_field("syncro.context_length").contents()
        del lecteur
        (paquet / "Modelfile").write_text(
            f"FROM ./{poids.name}\n"
            'TEMPLATE """{{ if .System }}System: {{ .System }}{{ end }}'
            '{{ range .Messages }}{{ if eq .Role "user" }}\n\nHuman: {{ .Content }}'
            '{{ else if eq .Role "assistant" }}\n\nAssistant: {{ .Content }}{{ end }}{{ end }}'
            '\n\nAssistant:"""\n'
            f'PARAMETER num_ctx {contexte}\nPARAMETER stop "Human:"\n',
            encoding="utf-8",
        )
        (paquet / "README.md").write_text(fiche_gguf(titre, contexte, quantification), encoding="utf-8")
        paquet.rename(dossier)
    return {p.name: p.stat().st_size for p in dossier.iterdir()}
