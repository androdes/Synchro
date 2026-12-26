"""Point d'entrée en ligne de commande (GUI, entraînement, génération)."""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse
import json
import math
import re
from urllib.parse import urlparse
from pathlib import Path
import torch

from config import CONTEXT, DATA_DIR, ESSAIS, EXPERTS, LAYERS, MODE_GUI, MODES, RESULTATS, TOKENIZER_DEFAULT, TOP_K, VOCAB_SIZE, WIDTH, champs_repartition, repartition_etages
from entrainement import preparer_et_entrainer
from evaluation import chat_terminal, continuer


def liste_entiers(texte):
    try:
        return [int(x) for x in texte.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Indique des entiers séparés par des virgules.") from exc


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commandes = parser.add_subparsers(dest="commande", required=True)

    train = commandes.add_parser("entrainer")
    train.add_argument("--worker", action="append", default=[], metavar="URL",
                       help="URL de chaque étage distant, dans l’ordre des étages 1 à N")
    train.add_argument("--out", type=Path, help="Dossier de sortie (nouveau dossier dans essais/ en fine-tuning)")
    train.add_argument("--modes", nargs="+", choices=MODES, default=[MODE_GUI])
    train.add_argument("--data", type=Path, default=DATA_DIR)
    train.add_argument("--tokenizer", type=Path, default=TOKENIZER_DEFAULT)
    train.add_argument("--vision", action="store_true", help="Entraîner avec des images et le projecteur SigLIP")
    train.add_argument("--geler-llm", action="store_true", help="Phase 1 : entraîner uniquement le projecteur")
    base = train.add_mutually_exclusive_group()
    base.add_argument("--finetune", type=Path, help="Réutiliser les poids et démarrer un nouvel entraînement")
    train.add_argument("--sft", action=argparse.BooleanOptionalAction, default=None,
                       help="Fenêtres conversationnelles et perte Assistant + EOS. Détection avec --finetune.")
    base.add_argument("--greffer-etage0", type=Path,
                      help="Réutilise l’étage 0 et son tokenizer sur un nouveau modèle. Séquentiel étage 1 par défaut.")
    base.add_argument("--ajouter-etage", type=Path,
                      help="Copie un checkpoint texte dans un nouveau run et entraîne un étage supplémentaire.")
    base.add_argument("--resume", type=Path, help="Dossier d’un modèle existant ou chemin de son manifest")
    train.add_argument("--train-file", type=Path)
    train.add_argument("--hf-dataset", help="Dataset ou mélange dataset[:config[:colonne]]=poids séparé par des virgules")
    train.add_argument("--hf-config")
    train.add_argument("--hf-split", default="train")
    train.add_argument("--hf-rows", type=int, default=2000, help="0 = sans limite avec --streaming")
    train.add_argument("--streaming", action="store_true", help="Lire le corpus Hugging Face par flux borné")
    train.add_argument("--val-file", type=Path)
    train.add_argument("--text-field", default="text")
    train.add_argument("--train-tokenizer", action="store_true")
    train.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    train.add_argument("--width", type=int, default=WIDTH)
    train.add_argument("--layers", type=int, default=LAYERS)
    train.add_argument("--etages", type=int, help="Nombre d’étages (2 par défaut ou longueur de la répartition)")
    train.add_argument("--couches-etages", type=liste_entiers, metavar="N,N,…",
                       help="Couches par étage, dont la somme remplace --layers")
    train.add_argument("--experts-etages", type=liste_entiers, metavar="N,N,…",
                       help="Experts par étage, 0 pour un étage dense.")
    train.add_argument("--top-k-etages", type=liste_entiers, metavar="K,K,…",
                       help="Nombre d’experts routés par token pour chaque étage.")
    train.add_argument("--etage-actif", type=int, help="Entraîne un seul étage (index à partir de 0), ou -1 pour le mode standard")
    train.add_argument("--cycle-etages", action="store_true",
                       help="Reprend un modèle texte et entraîne E0 à E(N-1), avec --steps pas par étage.")
    train.add_argument("--cycle-memes-lots", action="store_true",
                       help="Avec --cycle-etages, rejoue le même bloc du flux à chaque étage.")
    train.add_argument("--cycle-sft", type=float, metavar="PASSAGES",
                       help="Cycle SFT local avec les mêmes lots. Les pas par étage dépendent du nombre de passages.")
    train.add_argument("--partage", action=argparse.BooleanOptionalAction, default=True,
                       help="Expert partagé toujours actif dans chaque couche MoE (défaut : activé sur un nouveau modèle)")
    train.add_argument("--porte-contexte", action="store_true", help="Apprendre la réinjection du contexte par étage.")
    train.add_argument("--consolidation", type=int, default=None, help="Pas conjoints par phase de cycle (auto 5 %% avec contrôle VRAM, 0 désactive).")
    train.add_argument("--controleur-auto", action=argparse.BooleanOptionalAction, default=False,
                       help="Calibrer les sorties anticipées pendant la validation dès trois étages.")
    train.add_argument("--gradient-checkpointing", action="store_true",
                       help="Recalculer les activations de chaque bloc au backward pour économiser la VRAM")
    train.add_argument("--compile", action="store_true", help="Compile le calcul des blocs sur CUDA avec torch.compile")
    train.add_argument("--prefetch", action="store_true", help="Prépare les lots en arrière-plan et les transfère de manière asynchrone sur CUDA")
    train.add_argument("--kernels",type=json.loads,help="Mode, opérations CUDA et ordonnanceur (JSON)")
    train.add_argument("--attention-config", type=json.loads, help="GQA, RoPE et pages par étage (JSON)")
    train.add_argument("--moteur", choices=("adamw","lion8","lion4","hybride8","hybride4","hybride-adafactor"), default="adamw")
    train.add_argument("--prefixe-bits", type=int, choices=(0,4,8), default=0)
    train.add_argument("--liberer", action="store_true")
    train.add_argument("--adam8bit", action="store_true", help="AdamW 8 bits sur CUDA")
    train.add_argument("--stockage", choices=("standard","ram","disque"), default="standard")
    train.add_argument("--cache-persistant",action=argparse.BooleanOptionalAction,default=True,help="Conserver les tranches INT4 à jour entre paquets en phase locale")
    train.add_argument("--branche-int4",type=int,help="Isoler un étage sur une copie de la base, vocabulaire gelé")
    train.add_argument("--couture",action="store_true",help="Reprendre une base standard avec validation initiale et correction globale")
    train.add_argument("--couture-int4",action="store_true",help="Réaligner une base complète ou fusionnée MoE INT4 ou BF16 par gradient global")
    train.add_argument("--reprendre-pages", action="store_true")
    train.add_argument("--collectif",type=json.loads)
    train.add_argument("--placement-global", choices=("auto","resident","pagine"), default="auto",
                       help="Gradient global MoE INT4 · garder les étages ensemble ou les rejouer un par un.")
    train.add_argument("--profondeur", type=int, help="0 global, 1 local, N par groupes. Par défaut global si compatible, sinon local.")
    train.add_argument("--auxiliaire",type=float,default=0.)
    train.add_argument("--rotation",action="store_true")
    train.add_argument("--recits",type=int,choices=[0,2,5])
    train.add_argument("--experience",choices=["A","B","C"])
    train.add_argument("--efficacite",type=json.loads,help="Distillation, ciblage et répliques synchrones (JSON)")
    train.add_argument("--atelier-corpus",type=json.loads)
    train.add_argument("--construction-int4",type=json.loads)
    train.add_argument("--base-construction",type=Path)
    train.add_argument("--base-longue", type=Path)
    train.add_argument("--parcours-int4", type=str)
    train.add_argument("--tranche", type=int, default=4)
    train.add_argument("--sauvegarde-minutes", type=int, default=5, choices=range(1,1441), metavar="MIN",
                       help="Intervalle de sauvegarde en RAM, de 1 à 1440 minutes")
    train.add_argument("--cache-mio", type=int, default=256)
    train.add_argument("--precision-experts", choices=["int4","bf16"], help="Précision des spécialistes et de Lion. Héritée du checkpoint en reprise.")
    train.add_argument("--cache-adaptatif", action="store_true", help="Réduire le cache si le budget GPU est serré")
    train.add_argument("--mode-experts", choices=["standard","cache","auto","groupe"],default="standard",help="Projections paginées et résidence BF16 des experts gelés")
    train.add_argument("--retour-direct",action="store_true",help="Dérivées explicites des projections isolées sur GPU")
    train.add_argument("--cache-predictif", action="store_true", help="Protéger les tranches INT4 les plus fréquentes")
    train.add_argument("--ouverture-fusionnee", action="store_true", help="Comparer Triton et PyTorch pour décompresser les experts INT4")
    train.add_argument("--anticiper", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--offload", action="store_true", help="Décharge les étages en RAM entre chaque bloc")
    train.add_argument("--largeurs-experts", type=liste_entiers, help="Largeur interne commune ou liste par étage, 0 = 3 × largeur")
    train.add_argument("--largeurs-partages", type=liste_entiers, help="Largeur de l’expert partagé, 0 = 2 × largeur")
    train.add_argument("--experts", type=int, default=EXPERTS)
    train.add_argument("--top-k", type=int, default=TOP_K)
    train.add_argument("--extension-contexte", type=int, help="Nouvelle fenêtre RoPE, avec --resume, --finetune ou --greffer-etage0")
    train.add_argument("--context", type=int, default=CONTEXT)
    train.add_argument("--lr", type=float, help="LR de base. Omettre ou saisir 0 pour le calibrer automatiquement")
    train.add_argument("--lr-plan",choices=["auto","fixe","cosinus","plateau"],default=argparse.SUPPRESS,help="Calendrier des experts paginés")
    train.add_argument("--lr-chauffe",type=int,default=argparse.SUPPRESS,help="Pas de montée, -1 automatique, 0 sans montée")
    train.add_argument("--lr-fin",type=float,default=argparse.SUPPRESS,help="Plancher relatif du cosinus")
    train.add_argument("--lr-patience",type=int,default=argparse.SUPPRESS,help="Validations sans progrès avant réduction")
    train.add_argument("--lr-reduction",type=float,default=argparse.SUPPRESS,help="Multiplicateur sur plateau")
    train.add_argument("--lr-lion",type=float,default=argparse.SUPPRESS,help="Multiplicateur des experts paginés")
    train.add_argument("--lr-routeur",type=float,default=argparse.SUPPRESS,help="Multiplicateur des routeurs paginés")
    train.add_argument("--lr-auto", action="store_true", help="Calibre le LR d’après la stratégie, la largeur réelle et le batch")
    train.add_argument("--objectif-tokens", type=int, help="Arrêter au premier lot portant le cumul à cette cible, dans la limite de --steps.")
    train.add_argument("--steps", type=int, default=12000)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--report", type=int, default=1000, help="Cadence de relevé, reportée à la fin du paquet en cours")
    train.add_argument("--refresh", type=int, default=20)
    train.add_argument("--seed", type=int, default=19)
    train.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    corpus = commandes.add_parser("preparer-sft", help="Préparer le corpus conversationnel FR et code")
    corpus.add_argument("--out", type=Path, default=Path("donnees_sft_v2"))
    corpus.add_argument("--fr", type=int, default=3000, help="Nombre d’instructions françaises")
    corpus.add_argument("--code", type=int, default=1500, help="Nombre d’exercices de code")
    corpus.add_argument("--repetitions", type=int, default=25, help="Répétitions du socle, côté entraînement")

    gui = commandes.add_parser("studio", aliases=["gui"], help="Ouvrir Syncro Studio")
    gui.add_argument("--out", type=Path, default=RESULTATS)
    gui.add_argument("--port", type=int, default=7861)

    gui.add_argument("--distant", action="store_true", help="Identifie ce Studio comme installé sur une machine distante")
    gui.add_argument("--api-device", default="cpu", help="Périphérique de l’API d’inférence, par exemple cuda:0")

    serve = commandes.add_parser("serve", help="Servir les API locales OpenAI et Ollama")
    serve.add_argument("--run", type=Path, help="Modèle par défaut")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--device", default="cpu", help="Périphérique d’inférence, par exemple cuda:0")

    ollama = commandes.add_parser("ollama-local", help="Lancer le binaire Ollama modifié pour les checkpoints Syncro")
    ollama.add_argument("--run", type=Path, help="Checkpoint ou dossier de run Syncro")
    ollama.add_argument("--port", type=int, default=11435)
    ollama.add_argument("--catalogue", type=Path, default=ESSAIS, help="Racine des checkpoints Syncro")
    ollama.add_argument("--etat", type=Path, help="Dossier isolé pour les données du serveur Ollama")

    pages=commandes.add_parser("fusionner-int4",help="Assembler des branches INT4 issues du même checkpoint")
    pages.add_argument("--base",type=Path,required=True)
    pages.add_argument("--branches",type=Path,nargs="+",required=True)
    pages.add_argument("--out",type=Path,required=True)
    fusion = commandes.add_parser('assembler')
    fusion.add_argument('manifest', type=Path)
    fusion.add_argument('--out', type=Path, default=Path('avec.pt'))

    export_hf = commandes.add_parser("exporter-hf", help="Préparer un dossier de publication Hugging Face")
    export_hf.add_argument("--run", type=Path, required=True)
    export_hf.add_argument("--out", type=Path, required=True)
    export_hf.add_argument("--repo-id", help="Identifiant à inscrire dans la Model Card")

    gguf = commandes.add_parser("exporter-gguf", help="Exporter un checkpoint pour Ollama Syncro natif")
    gguf.add_argument("--quantification",choices=["F32","Q8_0"],default="F32")
    gguf.add_argument("--run", type=Path, required=True)
    gguf.add_argument("--out", type=Path, required=True)

    gen = commandes.add_parser("generer")
    gen.add_argument("prompt")
    gen.add_argument("--image", type=Path)
    gen.add_argument("--out", type=Path, default=RESULTATS)
    gen.add_argument("--mode", choices=MODES, default="avec")
    gen.add_argument("--longueur", type=int, default=140)
    gen.add_argument("--temperature", type=float, default=0.55)
    gen.add_argument("--seed", type=int, default=123)

    chat = commandes.add_parser("chat", help="Tester un checkpoint dans un chat terminal")
    chat.add_argument("--run", help="Nom d’un dossier dans essais/, ou chemin du checkpoint")
    chat.add_argument("--image", type=Path)
    chat.add_argument("--longueur", type=int, default=800)
    chat.add_argument("--temperature", type=float, default=.65)
    chat.add_argument("--seed", type=int, default=123)

    relais = commandes.add_parser("collab-relais", help="Relais privé des contributions, sans interface de gestion")
    relais.add_argument("--port", type=int, default=7862)
    relais.add_argument("--racine", type=Path, default=ESSAIS)

    collab_creer = commandes.add_parser("collab-creer", help="Créer un projet collaboratif et son jeton")
    collab_creer.add_argument("--nom", required=True)
    collab_creer.add_argument("--description", default="")
    collab_creer.add_argument("--base", type=Path,
                              help="Dossier INT4 facultatif pour commencer par le corpus")
    collab_creer.add_argument("--dossier", type=Path, default=ESSAIS / "collab")
    collab_creer.add_argument("--taches", type=Path, help="JSON : [{\"type\": …, \"params\": {…}}]")

    collab_lot = commandes.add_parser("collab-lot", help="Ajouter un lot de travail à un projet")
    collab_lot.add_argument("--projet", type=Path, required=True)
    collab_lot.add_argument("--type", dest="type_tache", required=True,
                            choices=("etage_int4", "fabrique_corpus", "evaluation"))
    collab_lot.add_argument("--etage", type=int)
    collab_lot.add_argument("--pas", type=int)
    collab_lot.add_argument("--batch", type=int)
    collab_lot.add_argument("--seed", type=int, default=19)
    collab_lot.add_argument("--corpus-sha256")
    collab_lot.add_argument("--corpus-archive", type=Path)
    collab_lot.add_argument("--projet-fabrique", dest="fabrique")
    collab_lot.add_argument("--recette")
    collab_lot.add_argument("--plages", help="JSON : {\"src_id\": [rang_debut, rang_fin]}")
    collab_lot.add_argument("--seuil", type=int)
    collab_lot.add_argument("--etape-ou-branche")
    collab_lot.add_argument("--graines", help="Entiers séparés par des virgules")
    collab_lot.add_argument("--profil-audit", choices=("express", "complet"))
    collab_lot.add_argument("--checkpoint", type=Path)
    collab_lot.add_argument("--kit", action="store_true", help="Exporter immédiatement le kit .tar.gz")

    collab_rejoindre = commandes.add_parser("collab-rejoindre",
                                            help="Réserver un lot sur un serveur et télécharger son kit")
    collab_rejoindre.add_argument("--url", required=True)
    collab_rejoindre.add_argument("--jeton", required=True)
    collab_rejoindre.add_argument("--pseudo", default="contributeur")
    collab_rejoindre.add_argument("--materiel", default="")
    collab_rejoindre.add_argument("--tache")
    collab_rejoindre.add_argument("--dossier", type=Path, default=Path("collab-import"))

    collab_integrer = commandes.add_parser("collab-integrer", help="Intégrer les contributions d'un projet")
    collab_integrer.add_argument("--projet", type=Path, required=True)
    collab_integrer.add_argument("--lancer-couture", action="store_true",
                                 help="Lancer la passe de couture globale après l'assemblage")

    args = parser.parse_args()
    if args.commande == "entrainer":
        if args.etage_actif is None:
            args.etage_actif = 1 if args.greffer_etage0 else -1
        if args.couture:
            if (not args.resume or args.stockage != "standard" or args.profondeur not in (None,0)
                    or args.etage_actif != -1 or args.cycle_etages or args.sft or args.worker or args.offload
                    or args.extension_contexte or args.auxiliaire or args.rotation):
                parser.error("--couture nécessite --resume en global sur une base texte standard sans gel.")
            args.profondeur = 0
        if args.branche_int4 is not None or args.couture_int4 or (args.stockage!="standard" and args.sft):
            from fusion_int4 import preparer
            try:preparer(args)
            except (ValueError,OSError) as exc:parser.error(str(exc))
        if args.extension_contexte is not None and (not (args.resume or args.finetune or args.greffer_etage0) or args.extension_contexte < 1):
            parser.error("--extension-contexte nécessite --resume, --finetune ou --greffer-etage0 et une fenêtre positive.")
        if args.atelier_corpus is not None:
            if not isinstance(args.atelier_corpus,dict):
                parser.error("--atelier-corpus attend un objet JSON.")
            args.atelier_corpus=dict({"packing":True,"recycler":True,"unite":"tokens","dedup":True,"qualite":False,
                                      "langue":"toutes","etages":{}},**args.atelier_corpus)
            if not isinstance(args.atelier_corpus["recycler"],bool):
                parser.error("Le réglage recycler doit être un booléen.")
            if args.atelier_corpus["unite"] not in ("tokens","documents"):
                parser.error("Unité de mélange invalide.")
            args.streaming=bool(args.hf_dataset)
        if args.hf_dataset:
            from donnees import sources_huggingface
            try:
                sources_huggingface(args.hf_dataset, args.hf_config, args.text_field)
            except ValueError as exc:
                parser.error(str(exc))
            args.streaming = args.streaming or "=" in args.hf_dataset or "," in args.hf_dataset
        repartition = args.couches_etages or args.experts_etages or args.top_k_etages
        if args.etages is None:
            args.etages = len(repartition) if repartition else 2
        from gradients import verifier
        try:
            verifier(args)
        except ValueError as exc:
            parser.error(str(exc))
        if args.couches_etages is not None:
            args.layers = sum(args.couches_etages)
        if args.experts_etages is not None:
            args.experts = max(args.experts_etages)
        if min(args.steps, args.batch_size, args.report, args.refresh, args.context, args.etages) < 1:
            parser.error("Les paramètres d'entraînement doivent être positifs.")
        if args.width < 4 or args.width % 4:
            parser.error("La largeur doit être un multiple de 4.")
        if args.lr is not None and (not math.isfinite(args.lr) or args.lr < 0):
            parser.error("Taux d’apprentissage invalide.")
        if args.couture or args.couture_int4:
            from optimiseurs import lr_couture
            args.lr, args.lr_auto = lr_couture(args.lr, args.lr_auto), False
        if not (args.resume or args.finetune or args.greffer_etage0 or args.ajouter_etage):
            try:
                repartition_etages(args.layers, args.etages, args.experts, args.top_k, **champs_repartition(args))
            except ValueError as exc:
                parser.error(str(exc))
        if (args.val_file and not args.train_file) or (args.hf_dataset and args.train_file) or args.hf_rows < (0 if args.streaming else 1):
            parser.error("Options de dataset incohérentes.")
        if args.streaming and not args.hf_dataset:
            parser.error("--streaming nécessite --hf-dataset.")
        if args.worker and ((not (args.resume or args.finetune) and len(args.worker) != args.etages - 1) or len(set(args.worker)) != len(args.worker)):
            parser.error("Indique une URL --worker distincte pour chaque étage après l’étage 0.")
        if any(urlparse(url).scheme not in ("http", "https") or not urlparse(url).hostname for url in args.worker):
            parser.error("Chaque URL --worker doit être une URL HTTP(S).")
        if args.etage_actif < -1:
            parser.error("--etage-actif doit valoir -1 ou un index positif ou nul.")
        if args.objectif_tokens is not None and (args.objectif_tokens < 1 or args.cycle_etages or args.cycle_sft is not None):
            parser.error("--objectif-tokens nécessite une cible positive hors cycle.")
        if args.cycle_memes_lots and not args.cycle_etages:
            parser.error("--cycle-memes-lots nécessite --cycle-etages.")
        if args.cycle_sft is not None and (not math.isfinite(args.cycle_sft) or not 0 < args.cycle_sft <= 10
                                           or args.cycle_etages):
            parser.error("--cycle-sft nécessite un nombre de passages dans ]0, 10] et s’utilise seul.")
        try:
            preparer_et_entrainer(args)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            parser.error(str(exc))
        finally:
            if getattr(args,"efficacite",None):
                import torch.distributed as dist
                if dist.is_available() and dist.is_initialized():
                    dist.destroy_process_group()
    elif args.commande == "preparer-sft":
        from corpus_sft import preparer_corpus

        try:
            bilan = preparer_corpus(args.out, args.fr, args.code, args.repetitions)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
        print(f"{bilan['train']} exemples d’entraînement, {bilan['validation']} de validation · {bilan['dossier']}")
    elif args.commande in ("studio", "gui"):
        from studio import lancer_studio

        lancer_studio(args.out, args.port, Path(__file__).resolve(), args.api_device, args.distant)
    elif args.commande == "collab-relais":
        import uvicorn
        from studio import creer_relais_collab
        uvicorn.run(creer_relais_collab(args.racine), host="127.0.0.1", port=args.port, proxy_headers=False)
    elif args.commande == "serve":
        from api_inference import lancer_serveur

        try:
            lancer_serveur(args.run, args.host, args.port, args.device)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
    elif args.commande == "ollama-local":
        from ollama_local.serveur import lancer_ollama_local

        try:
            lancer_ollama_local(args.run, args.port, args.catalogue, args.etat)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
    elif args.commande == "exporter-hf":
        from export_hf import exporter_hf

        torch.set_num_threads(2)
        try:
            dossier, _ = exporter_hf(args.run, args.out, args.repo_id)
        except (OSError, KeyError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        print(f"Export Hugging Face · {dossier} · model.safetensors")
        print("Confidentialité vérifiée · aucun code source, aucun journal, aucun état d’optimiseur "
              "ni métadonnée explicite d’architecture interne.")
        print("Les formes et les valeurs des tenseurs restent visibles pour tout destinataire.")
    elif args.commande == "exporter-gguf":
        from ollama_local.gguf_syncro import exporter_gguf

        try:
            print(exporter_gguf(args.run, args.out, args.quantification))
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
    elif args.commande=="fusionner-int4":
        from fusion_int4 import fusionner
        try:print(fusionner(args.base,args.branches,args.out))
        except (ValueError,OSError) as exc:parser.error(str(exc))
    elif args.commande == "assembler":
        from sauvegarde import assembler

        assembler(args.manifest, args.out)
        print(args.out)
    elif args.commande in ("collab-creer", "collab-lot", "collab-rejoindre", "collab-integrer"):
        import urllib.request
        from collaboratif import ErreurCollab, ProjetCollab

        try:
            if args.commande == "collab-creer":
                taches = json.loads(args.taches.read_text(encoding="utf-8")) if args.taches else []
                nom_dossier = re.sub(r"[^A-Za-z0-9]+", "-", args.nom).strip("-").lower() or "projet"
                projet = ProjetCollab.creer(args.dossier / nom_dossier, args.nom, args.description,
                                            args.base, taches=[(t["type"], t.get("params") or {}) for t in taches])
                print(json.dumps({"projet_id": projet.manifeste["projet_id"], "jeton": projet.jeton,
                                  "dossier": str(projet.dossier)}, ensure_ascii=False, indent=2))
            elif args.commande == "collab-lot":
                params = {}
                if args.type_tache == "etage_int4":
                    params = {"etage": args.etage, "pas": args.pas, "batch": args.batch,
                              "seed": args.seed, "corpus_sha256": args.corpus_sha256,
                              "corpus_archive": str(args.corpus_archive) if args.corpus_archive else None}
                elif args.type_tache == "fabrique_corpus":
                    params = {"projet": args.fabrique, "recette": args.recette,
                              "plages": json.loads(args.plages), "seuil": args.seuil}
                else:
                    params = {"etape_ou_branche": args.etape_ou_branche,
                              "graines": [int(g) for g in args.graines.split(",") if g.strip()],
                              "profil_audit": args.profil_audit,
                              "checkpoint": str(args.checkpoint) if args.checkpoint else None}
                projet = ProjetCollab(args.projet)
                tid = projet.ajouter_tache(args.type_tache, params)
                print(tid)
                if args.kit:
                    print(projet.exporter_kit(tid))
            elif args.commande == "collab-rejoindre":
                base_url = args.url.rstrip("/")

                origine = urlparse(base_url)
                if (not origine.hostname or origine.username is not None or origine.path or
                        origine.query or origine.fragment or origine.params or
                        not (origine.scheme == "https" or (origine.scheme == "http" and
                             origine.hostname in ("localhost", "127.0.0.1", "::1")))):
                    parser.error("Indique une origine HTTPS ou un relais HTTP local.")

                class SansRedirection(urllib.request.HTTPRedirectHandler):
                    def redirect_request(self, *args, **kwargs):
                        return None

                client = urllib.request.build_opener(SansRedirection)

                def appel(chemin, donnees=None):
                    requete = urllib.request.Request(
                        base_url + chemin,
                        data=json.dumps(donnees).encode("utf-8") if donnees is not None else None,
                        headers={"Authorization": f"Bearer {args.jeton}",
                                 "Content-Type": "application/json"},
                        method="POST" if donnees is not None else "GET")
                    with client.open(requete, timeout=300) as reponse:
                        corps = reponse.read()
                    return json.loads(corps) if corps else None

                tableau = (appel("/api/collab/projets") or [{}])[0]
                identite = tableau.get("identite", {})
                taches = tableau.get("taches", [])
                tid = args.tache or next((t["id"] for t in taches if t["statut"] == "disponible"), None)
                if not tid:
                    parser.error("Aucun lot disponible sur ce projet.")
                reservation = appel(f"/api/collab/projets/{identite['projet_id']}/reserver",
                      {"tache": tid, "pseudo": args.pseudo, "materiel": args.materiel})
                args.dossier.mkdir(parents=True, exist_ok=True)
                kit = args.dossier / f"lot_{identite['projet_id']}_{tid}.tar.gz"
                import shutil
                chemin_cle = kit.with_suffix(".reservation")
                with os.fdopen(os.open(chemin_cle, os.O_CREAT | os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600), "w") as f:
                    f.write(reservation["cle"])
                with client.open(urllib.request.Request(
                        base_url + f"/api/collab/taches/{tid}/kit",
                        headers={"Authorization": f"Bearer {args.jeton}", "X-Reservation": reservation["cle"]}),
                        timeout=3600) as reponse, kit.open("wb") as sortie:
                    shutil.copyfileobj(reponse, sortie)
                print(f"Kit réservé et téléchargé : {kit}")
            else:
                resultat = ProjetCollab(args.projet).integrer(lancer_couture=args.lancer_couture)
                print(json.dumps(resultat, ensure_ascii=False, indent=2))
        except (ErreurCollab, OSError, ValueError) as exc:
            parser.error(str(exc))
    else:
        if args.longueur < 1 or not math.isfinite(args.temperature) or args.temperature <= 0:
            parser.error("La longueur et la température doivent être positives.")
        if args.commande == "generer" and not args.prompt.strip():
            parser.error("Saisis un début de texte, une longueur et une température positives.")
        torch.set_num_threads(2)
        image = None
        if args.image:
            from PIL import Image
            try:
                with Image.open(args.image) as fichier:
                    image = fichier.convert("RGB")
            except OSError as exc:
                parser.error(str(exc))
        if args.commande == "chat":
            try:
                chat_terminal(args.run, image, args.longueur, args.temperature, args.seed)
            except (ValueError, OSError, RuntimeError) as exc:
                parser.error(str(exc))
            return
        print(continuer(args.out, args.mode, args.prompt, args.longueur, args.temperature, args.seed, image=image))


if __name__ == "__main__":
    cli()
