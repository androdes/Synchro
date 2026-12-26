# Synchro · catalogue des capacités

Généré par [tools/capabilities.py](tools/capabilities.py). Modifier les sources puis exécuter `python3 tools/capabilities.py`.

[Architecture et compatibilités](ARCHITECTURE.md) · [Fiche de modèle](MODEL_CARD.md) · [Consignes agents](AGENTS.md)

Inventaire statique des déclarations. Les options peuvent être conditionnelles. Les valeurs calculées, les contrôles créés à l’exécution et les restrictions matérielles demandent une vérification dans le moteur. Aucun checkpoint local n’est inspecté.

## Profils du Studio

Identifiants repérés dans [studio.py](studio.py) et [les scripts du Studio](studio_web/). Le Studio complète le catalogue de `GET /api/presets` côté navigateur.

`ESSAI_RAPIDE`, `contexte`, `fil_fr_60m`, `fil_fr_60m_arbitre`, `fil_fr_60m_contextuel`, `fil_fr_60m_continu`, `fondamental`, `mini_comparaison_pyramidal`, `mini_comparaison_uniforme`, `moe_3060_7b`, `pyramide_decouverte`, `pyramide_fr_python`, `pyramide_sequentiel`, `reprise_fil_fr_60m_300m`, `sft`, `syncro11500_pre`, `syncro135_pre`, `syncro135_sft`, `syncro1370_pre`, `syncro1370_sft`, `syncro160_pre`, `syncro2650_pre`, `syncro2650_sft`, `syncro35_pre`, `syncro420_pre`, `syncro420_repere_pre`, `syncro420_sft`, `syncro4460_pre`, `syncro62_pre`, `syncro62_sft`, `vision`

Profils de [profils.py](profils.py) · `Personnalisé`, `1. Test rapide (2M · vérification technique)`, `2. Léger FR (35M · RTX 3060 rapide)`, `3. Moyen FR (120M · bonne cohérence)`, `4. Grand FR (600M · GPU ou Offload RAM)`, `5. SFT Assistant style Claude (reprise courte)`, `Pré-entraînement Bilingue FR + Code + EN`, `SFT Assistant Dev FR/Code (conversationnel)`

## Commandes

Les chemins et constantes symboliques sont résolus à l’exécution. Consulter aussi [config.py](config.py) et l’aide de chaque sous-commande.

### `python app.py entrainer`

| Argument | Déclaration | Aide |
|---|---|---|
| `--worker` | action=`append` · default=`[]` | URL de chaque étage distant, dans l’ordre des étages 1 à N |
| `--out` | type=`Path` | Dossier de sortie (nouveau dossier dans essais/ en fine-tuning) |
| `--modes` | nargs=`+` · choices=`MODES` · default=`[MODE_GUI]` |  |
| `--data` | type=`Path` · default=`DATA_DIR` |  |
| `--tokenizer` | type=`Path` · default=`TOKENIZER_DEFAULT` |  |
| `--vision` | action=`store_true` | Entraîner avec des images et le projecteur SigLIP |
| `--geler-llm` | action=`store_true` | Phase 1 : entraîner uniquement le projecteur |
| `--finetune` | type=`Path` | Réutiliser les poids et démarrer un nouvel entraînement |
| `--sft`, `--no-sft` | action=`argparse.BooleanOptionalAction` · default=`None` | Fenêtres conversationnelles et perte Assistant + EOS. Détection avec --finetune. |
| `--greffer-etage0` | type=`Path` | Réutilise l’étage 0 et son tokenizer sur un nouveau modèle. Séquentiel étage 1 par défaut. |
| `--ajouter-etage` | type=`Path` | Copie un checkpoint texte dans un nouveau run et entraîne un étage supplémentaire. |
| `--resume` | type=`Path` | Dossier d’un modèle existant ou chemin de son manifest |
| `--train-file` | type=`Path` |  |
| `--hf-dataset` |  | Dataset ou mélange dataset[:config[:colonne]]=poids séparé par des virgules |
| `--hf-config` |  |  |
| `--hf-split` | default=`train` |  |
| `--hf-rows` | type=`int` · default=`2000` | 0 = sans limite avec --streaming |
| `--streaming` | action=`store_true` | Lire le corpus Hugging Face par flux borné |
| `--val-file` | type=`Path` |  |
| `--text-field` | default=`text` |  |
| `--train-tokenizer` | action=`store_true` |  |
| `--vocab-size` | type=`int` · default=`VOCAB_SIZE` |  |
| `--width` | type=`int` · default=`WIDTH` |  |
| `--layers` | type=`int` · default=`LAYERS` |  |
| `--etages` | type=`int` | Nombre d’étages (2 par défaut ou longueur de la répartition) |
| `--couches-etages` | type=`liste_entiers` | Couches par étage, dont la somme remplace --layers |
| `--experts-etages` | type=`liste_entiers` | Experts par étage, 0 pour un étage dense. |
| `--top-k-etages` | type=`liste_entiers` | Nombre d’experts routés par token pour chaque étage. |
| `--etage-actif` | type=`int` | Entraîne un seul étage (index à partir de 0), ou -1 pour le mode standard |
| `--cycle-etages` | action=`store_true` | Reprend un modèle texte et entraîne E0 à E(N-1), avec --steps pas par étage. |
| `--cycle-memes-lots` | action=`store_true` | Avec --cycle-etages, rejoue le même bloc du flux à chaque étage. |
| `--cycle-sft` | type=`float` | Cycle SFT local avec les mêmes lots. Les pas par étage dépendent du nombre de passages. |
| `--partage`, `--no-partage` | action=`argparse.BooleanOptionalAction` · default=`True` | Expert partagé toujours actif dans chaque couche MoE (défaut : activé sur un nouveau modèle) |
| `--porte-contexte` | action=`store_true` | Apprendre la réinjection du contexte par étage. |
| `--consolidation` | type=`int` · default=`None` | Pas conjoints par phase de cycle (auto 5 % avec contrôle VRAM, 0 désactive). |
| `--controleur-auto`, `--no-controleur-auto` | action=`argparse.BooleanOptionalAction` · default=`False` | Calibrer les sorties anticipées pendant la validation dès trois étages. |
| `--gradient-checkpointing` | action=`store_true` | Recalculer les activations de chaque bloc au backward pour économiser la VRAM |
| `--compile` | action=`store_true` | Compile le calcul des blocs sur CUDA avec torch.compile |
| `--prefetch` | action=`store_true` | Prépare les lots en arrière-plan et les transfère de manière asynchrone sur CUDA |
| `--kernels` | type=`json.loads` | Mode, opérations CUDA et ordonnanceur (JSON) |
| `--attention-config` | type=`json.loads` | GQA, RoPE et pages par étage (JSON) |
| `--moteur` | choices=`('adamw', 'lion8', 'lion4', 'hybride8', 'hybride4', 'hybride-adafactor')` · default=`adamw` |  |
| `--prefixe-bits` | type=`int` · choices=`(0, 4, 8)` · default=`0` |  |
| `--liberer` | action=`store_true` |  |
| `--adam8bit` | action=`store_true` | AdamW 8 bits sur CUDA |
| `--stockage` | choices=`('standard', 'ram', 'disque')` · default=`standard` |  |
| `--cache-persistant`, `--no-cache-persistant` | action=`argparse.BooleanOptionalAction` · default=`True` | Conserver les tranches INT4 à jour entre paquets en phase locale |
| `--branche-int4` | type=`int` | Isoler un étage sur une copie de la base, vocabulaire gelé |
| `--couture` | action=`store_true` | Reprendre une base standard avec validation initiale et correction globale |
| `--couture-int4` | action=`store_true` | Réaligner une base complète ou fusionnée MoE INT4 ou BF16 par gradient global |
| `--reprendre-pages` | action=`store_true` |  |
| `--collectif` | type=`json.loads` |  |
| `--placement-global` | choices=`('auto', 'resident', 'pagine')` · default=`auto` | Gradient global MoE INT4 · garder les étages ensemble ou les rejouer un par un. |
| `--profondeur` | type=`int` | 0 global, 1 local, N par groupes. Par défaut global si compatible, sinon local. |
| `--auxiliaire` | type=`float` · default=`0.0` |  |
| `--rotation` | action=`store_true` |  |
| `--recits` | type=`int` · choices=`[0, 2, 5]` |  |
| `--experience` | choices=`['A', 'B', 'C']` |  |
| `--efficacite` | type=`json.loads` | Distillation, ciblage et répliques synchrones (JSON) |
| `--atelier-corpus` | type=`json.loads` |  |
| `--construction-int4` | type=`json.loads` |  |
| `--base-construction` | type=`Path` |  |
| `--base-longue` | type=`Path` |  |
| `--parcours-int4` | type=`str` |  |
| `--tranche` | type=`int` · default=`4` |  |
| `--sauvegarde-minutes` | type=`int` · default=`5` · choices=`range(1, 1441)` | Intervalle de sauvegarde en RAM, de 1 à 1440 minutes |
| `--cache-mio` | type=`int` · default=`256` |  |
| `--precision-experts` | choices=`['int4', 'bf16']` | Précision des spécialistes et de Lion. Héritée du checkpoint en reprise. |
| `--cache-adaptatif` | action=`store_true` | Réduire le cache si le budget GPU est serré |
| `--mode-experts` | choices=`['standard', 'cache', 'auto', 'groupe']` · default=`standard` | Projections paginées et résidence BF16 des experts gelés |
| `--retour-direct` | action=`store_true` | Dérivées explicites des projections isolées sur GPU |
| `--cache-predictif` | action=`store_true` | Protéger les tranches INT4 les plus fréquentes |
| `--ouverture-fusionnee` | action=`store_true` | Comparer Triton et PyTorch pour décompresser les experts INT4 |
| `--anticiper`, `--no-anticiper` | action=`argparse.BooleanOptionalAction` · default=`True` |  |
| `--offload` | action=`store_true` | Décharge les étages en RAM entre chaque bloc |
| `--largeurs-experts` | type=`liste_entiers` | Largeur interne commune ou liste par étage, 0 = 3 × largeur |
| `--largeurs-partages` | type=`liste_entiers` | Largeur de l’expert partagé, 0 = 2 × largeur |
| `--experts` | type=`int` · default=`EXPERTS` |  |
| `--top-k` | type=`int` · default=`TOP_K` |  |
| `--extension-contexte` | type=`int` | Nouvelle fenêtre RoPE, avec --resume, --finetune ou --greffer-etage0 |
| `--context` | type=`int` · default=`CONTEXT` |  |
| `--lr` | type=`float` | LR de base. Omettre ou saisir 0 pour le calibrer automatiquement |
| `--lr-plan` | choices=`['auto', 'fixe', 'cosinus', 'plateau']` · default=`argparse.SUPPRESS` | Calendrier des experts paginés |
| `--lr-chauffe` | type=`int` · default=`argparse.SUPPRESS` | Pas de montée, -1 automatique, 0 sans montée |
| `--lr-fin` | type=`float` · default=`argparse.SUPPRESS` | Plancher relatif du cosinus |
| `--lr-patience` | type=`int` · default=`argparse.SUPPRESS` | Validations sans progrès avant réduction |
| `--lr-reduction` | type=`float` · default=`argparse.SUPPRESS` | Multiplicateur sur plateau |
| `--lr-lion` | type=`float` · default=`argparse.SUPPRESS` | Multiplicateur des experts paginés |
| `--lr-routeur` | type=`float` · default=`argparse.SUPPRESS` | Multiplicateur des routeurs paginés |
| `--lr-auto` | action=`store_true` | Calibre le LR d’après la stratégie, la largeur réelle et le batch |
| `--objectif-tokens` | type=`int` | Arrêter au premier lot portant le cumul à cette cible, dans la limite de --steps. |
| `--steps` | type=`int` · default=`12000` |  |
| `--batch-size` | type=`int` · default=`32` |  |
| `--report` | type=`int` · default=`1000` | Cadence de relevé, reportée à la fin du paquet en cours |
| `--refresh` | type=`int` · default=`20` |  |
| `--seed` | type=`int` · default=`19` |  |
| `--device` | default=`'cuda' if torch.cuda.is_available() else 'cpu'` |  |

### `python app.py preparer-sft`

| Argument | Déclaration | Aide |
|---|---|---|
| `--out` | type=`Path` · default=`Path('donnees_sft_v2')` |  |
| `--fr` | type=`int` · default=`3000` | Nombre d’instructions françaises |
| `--code` | type=`int` · default=`1500` | Nombre d’exercices de code |
| `--repetitions` | type=`int` · default=`25` | Répétitions du socle, côté entraînement |

### `python app.py studio · alias ['gui']`

| Argument | Déclaration | Aide |
|---|---|---|
| `--out` | type=`Path` · default=`RESULTATS` |  |
| `--port` | type=`int` · default=`7861` |  |
| `--distant` | action=`store_true` | Identifie ce Studio comme installé sur une machine distante |
| `--api-device` | default=`cpu` | Périphérique de l’API d’inférence, par exemple cuda:0 |

### `python app.py serve`

| Argument | Déclaration | Aide |
|---|---|---|
| `--run` | type=`Path` | Modèle par défaut |
| `--port` | type=`int` · default=`8000` |  |
| `--host` | default=`127.0.0.1` |  |
| `--device` | default=`cpu` | Périphérique d’inférence, par exemple cuda:0 |

### `python app.py ollama-local`

| Argument | Déclaration | Aide |
|---|---|---|
| `--run` | type=`Path` | Checkpoint ou dossier de run Syncro |
| `--port` | type=`int` · default=`11435` |  |
| `--catalogue` | type=`Path` · default=`ESSAIS` | Racine des checkpoints Syncro |
| `--etat` | type=`Path` | Dossier isolé pour les données du serveur Ollama |

### `python app.py fusionner-int4`

| Argument | Déclaration | Aide |
|---|---|---|
| `--base` | type=`Path` · required=`True` |  |
| `--branches` | type=`Path` · nargs=`+` · required=`True` |  |
| `--out` | type=`Path` · required=`True` |  |

### `python app.py assembler`

| Argument | Déclaration | Aide |
|---|---|---|
| `manifest` | type=`Path` |  |
| `--out` | type=`Path` · default=`Path('avec.pt')` |  |

### `python app.py exporter-hf`

| Argument | Déclaration | Aide |
|---|---|---|
| `--run` | type=`Path` · required=`True` |  |
| `--out` | type=`Path` · required=`True` |  |
| `--repo-id` |  | Identifiant à inscrire dans la Model Card |

### `python app.py exporter-gguf`

| Argument | Déclaration | Aide |
|---|---|---|
| `--quantification` | choices=`['F32', 'Q8_0']` · default=`F32` |  |
| `--run` | type=`Path` · required=`True` |  |
| `--out` | type=`Path` · required=`True` |  |

### `python app.py generer`

| Argument | Déclaration | Aide |
|---|---|---|
| `prompt` |  |  |
| `--image` | type=`Path` |  |
| `--out` | type=`Path` · default=`RESULTATS` |  |
| `--mode` | choices=`MODES` · default=`avec` |  |
| `--longueur` | type=`int` · default=`140` |  |
| `--temperature` | type=`float` · default=`0.55` |  |
| `--seed` | type=`int` · default=`123` |  |

### `python app.py chat`

| Argument | Déclaration | Aide |
|---|---|---|
| `--run` |  | Nom d’un dossier dans essais/, ou chemin du checkpoint |
| `--image` | type=`Path` |  |
| `--longueur` | type=`int` · default=`800` |  |
| `--temperature` | type=`float` · default=`0.65` |  |
| `--seed` | type=`int` · default=`123` |  |

### `python app.py collab-relais`

| Argument | Déclaration | Aide |
|---|---|---|
| `--port` | type=`int` · default=`7862` |  |
| `--racine` | type=`Path` · default=`ESSAIS` |  |

### `python app.py collab-creer`

| Argument | Déclaration | Aide |
|---|---|---|
| `--nom` | required=`True` |  |
| `--description` | default=`` |  |
| `--base` | type=`Path` | Dossier INT4 facultatif pour commencer par le corpus |
| `--dossier` | type=`Path` · default=`ESSAIS / 'collab'` |  |
| `--taches` | type=`Path` | JSON : [{"type": …, "params": {…}}] |

### `python app.py collab-lot`

| Argument | Déclaration | Aide |
|---|---|---|
| `--projet` | type=`Path` · required=`True` |  |
| `--type` | required=`True` · choices=`('etage_int4', 'fabrique_corpus', 'evaluation')` |  |
| `--etage` | type=`int` |  |
| `--pas` | type=`int` |  |
| `--batch` | type=`int` |  |
| `--seed` | type=`int` · default=`19` |  |
| `--corpus-sha256` |  |  |
| `--corpus-archive` | type=`Path` |  |
| `--projet-fabrique` |  |  |
| `--recette` |  |  |
| `--plages` |  | JSON : {"src_id": [rang_debut, rang_fin]} |
| `--seuil` | type=`int` |  |
| `--etape-ou-branche` |  |  |
| `--graines` |  | Entiers séparés par des virgules |
| `--profil-audit` | choices=`('express', 'complet')` |  |
| `--checkpoint` | type=`Path` |  |
| `--kit` | action=`store_true` | Exporter immédiatement le kit .tar.gz |

### `python app.py collab-rejoindre`

| Argument | Déclaration | Aide |
|---|---|---|
| `--url` | required=`True` |  |
| `--jeton` | required=`True` |  |
| `--pseudo` | default=`contributeur` |  |
| `--materiel` | default=`` |  |
| `--tache` |  |  |
| `--dossier` | type=`Path` · default=`Path('collab-import')` |  |

### `python app.py collab-integrer`

| Argument | Déclaration | Aide |
|---|---|---|
| `--projet` | type=`Path` · required=`True` |  |
| `--lancer-couture` | action=`store_true` | Lancer la passe de couture globale après l'assemblage |

### `python banc_adaptatif.py`

| Argument | Déclaration | Aide |
|---|---|---|
| `dossier` | type=`Path` |  |
| `--device` | default=`cuda:0` |  |
| `--cache` | type=`int` · default=`384` |  |
| `--tokens` | type=`int` · default=`64` |  |
| `--brouillon` | type=`int` · choices=`range(5)` · default=`0` |  |
| `--texte` | default=`La capitale de la France est` |  |

### `python banc_kernels.py`

| Argument | Déclaration | Aide |
|---|---|---|
| `--pas` | type=`int` · default=`20` |  |
| `--repetitions` | type=`int` · default=`1` |  |
| `--detail` | action=`store_true` |  |
| `--inference` | action=`store_true` | Chronométrer les pages KV et la projection QKV |

### `python banc_syncro.py`

| Argument | Déclaration | Aide |
|---|---|---|
| `--million` | action=`store_true` | Test synthétique de préremplissage à 1 M |
| `--base` | type=`Path` | Checkpoint pour tester le rappel au lieu du microbenchmark |
| `--longueur` | type=`int` · default=`2048` |  |
| `--pas` | type=`int` · default=`20` |  |
| `--adam8bit` | action=`store_true` |  |

### `python delegation.py relais`

| Argument | Déclaration | Aide |
|---|---|---|
| `--src` | default=`corpus_demo` |  |
| `--dst` | default=`corpus_demo_suite` |  |
| `--avec-moteurs` | action=`store_true` | Inclure les 5,9 Go de moteurs locaux |

### `python delegation.py parallele`

| Argument | Déclaration | Aide |
|---|---|---|
| `--src` | default=`corpus_demo` |  |
| `--dst` | default=`corpus_demo_cloud` |  |
| `--saut` | type=`int` · default=`400000` | Décalage de lignes par source |
| `--avec-moteurs` | action=`store_true` | Inclure les 5,9 Go de moteurs locaux |

### `python delegation.py fusion`

| Argument | Déclaration | Aide |
|---|---|---|
| `--local` | default=`corpus_demo` |  |
| `--distante` | required=`True` | Chemin vers le fichier .sqlite récupéré |
| `--seuil` | type=`int` · default=`30` | Seuil de qualité d'origine du projet |
| `--sans-export` | action=`store_true` |  |

### `python evaluer_genesis.py`

| Argument | Déclaration | Aide |
|---|---|---|
| `checkpoint` | type=`Path` |  |
| `--corpus` | type=`Path` · default=`CORPUS` |  |
| `--device` | default=`cuda:0` |  |

### `python genesis.py`

| Argument | Déclaration | Aide |
|---|---|---|
| `--corpus` | type=`Path` · default=`CORPUS` |  |
| `--sortie` | type=`Path` · default=`Path('essais/genesis')` |  |
| `--phase` | choices=`PHASES` |  |
| `--verifier` | action=`store_true` | Vérifier les quatre empreintes du corpus |
| `--lancer` | action=`store_true` | Entraîner une seule phase explicitement choisie |

### `python installer_classifieur.py`

| Argument | Déclaration | Aide |
|---|---|---|
| `--repo` | default=`DEPOT_DEFAUT` | Dépôt Hugging Face du classifieur qualité |
| `--json` | action=`store_true` | Une ligne JSON sur la sortie standard |

### `python windows_studio.py`

| Argument | Déclaration | Aide |
|---|---|---|
| `--device` | choices=`['auto', 'cpu', 'cuda']` · default=`auto` |  |
| `--install-only` | action=`store_true` |  |
| `--update` | action=`store_true` |  |
| `--no-browser` | action=`store_true` |  |
| `--port` | type=`int` · default=`7861` |  |

### `python worker.py`

| Argument | Déclaration | Aide |
|---|---|---|
| `--etage` | type=`int` · required=`True` |  |
| `--port` | type=`int` · default=`8001` |  |
| `--host` | default=`127.0.0.1` |  |
| `--out` | type=`Path` · required=`True` |  |
| `--suivant` |  |  |
| `--compile` | action=`store_true` | Compile les blocs sur CUDA avec torch.compile |
| `--gradient-checkpointing` | action=`store_true` |  |
| `--adam8bit` | action=`store_true` |  |
| `--device` | default=`'cuda' if torch.cuda.is_available() else 'cpu'` |  |

## API HTTP

Les routes appartiennent à différents serveurs. Le protocole des workers est défini dans [worker.py](worker.py).

| Méthode | Route | Définition |
|---|---|---|
| GET | `/v1/models` | [api_inference.py](api_inference.py) · `modeles` |
| POST | `/v1/chat/completions` | [api_inference.py](api_inference.py) · `chat` |
| POST | `/v1/completions` | [api_inference.py](api_inference.py) · `completion` |
| GET | `/api/tags` | [api_inference.py](api_inference.py) · `tags` |
| GET | `/api/ps` | [api_inference.py](api_inference.py) · `ps` |
| GET | `/api/version` | [api_inference.py](api_inference.py) · `version` |
| POST | `/api/show` | [api_inference.py](api_inference.py) · `show` |
| POST | `/api/chat` | [api_inference.py](api_inference.py) · `chat_ollama` |
| POST | `/api/generate` | [api_inference.py](api_inference.py) · `generate` |
| GET | `/api/fabrique/reprise/{nom}` | [fabrique.py](fabrique.py) · `reprise_fabrique` |
| GET | `/api/fabrique/archives` | [fabrique.py](fabrique.py) · `projets_existants` |
| GET | `/api/fabrique/capacites` | [fabrique.py](fabrique.py) · `capacites` |
| POST | `/api/fabrique/installer-qualite` | [fabrique.py](fabrique.py) · `installer_qualite` |
| POST | `/api/fabrique/modeles` | [fabrique.py](fabrique.py) · `detecter` |
| POST | `/api/fabrique` | [fabrique.py](fabrique.py) · `demarrer` |
| GET | `/api/corpus/bibliotheque` | [publication_corpus.py](publication_corpus.py) · `bibliotheque` |
| POST | `/api/corpus/recuperer` | [publication_corpus.py](publication_corpus.py) · `importer` |
| POST | `/api/corpus/licences` | [publication_corpus.py](publication_corpus.py) · `licences` |
| POST | `/api/corpus/parquet` | [publication_corpus.py](publication_corpus.py) · `parquet` |
| GET | `/api/corpus/fiche/{numero}` | [publication_corpus.py](publication_corpus.py) · `apercu` |
| POST | `/api/corpus/publier` | [publication_corpus.py](publication_corpus.py) · `publier` |
| GET | `/` | [studio.py](studio.py) · `index` |
| POST | `/api/hf/fiches` | [studio.py](studio.py) · `fiches` |
| POST | `/api/hf/apercu` | [studio.py](studio.py) · `apercu_huggingface` |
| GET | `/api/hf/token` | [studio.py](studio.py) · `statut_token_hf` |
| POST | `/api/hf/token` | [studio.py](studio.py) · `modifier_token_hf` |
| GET | `/api/modeles` | [studio.py](studio.py) · `modeles` |
| GET | `/api/chinchilla` | [studio.py](studio.py) · `chinchilla` |
| GET | `/api/modeles/validation-hf` | [studio.py](studio.py) · `exemples_validation` |
| GET | `/api/modeles/historique` | [studio.py](studio.py) · `historique_modele` |
| POST | `/api/modeles/supprimer` | [studio.py](studio.py) · `supprimer_modele` |
| POST | `/api/modeles/identite` | [studio.py](studio.py) · `enregistrer_identite` |
| GET | `/api/presets` | [studio.py](studio.py) · `presets` |
| POST | `/api/lr` | [studio.py](studio.py) · `calibrage_lr` |
| GET | `/api/stockage` | [studio.py](studio.py) · `espaces_pages` |
| POST | `/api/continuer` | [studio.py](studio.py) · `continuer_entrainement` |
| POST | `/api/run` | [studio.py](studio.py) · `lancement` |
| POST | `/api/kernels` | [studio.py](studio.py) · `changer_kernels` |
| POST | `/api/run/{action}` | [studio.py](studio.py) · `arreter` |
| GET | `/api/contexte` | [studio.py](studio.py) · `contexte` |
| GET | `/api/checkpoint/eclat` | [studio.py](studio.py) · `eclat_checkpoint` |
| GET | `/api/telemetrie` | [studio.py](studio.py) · `telemetrie` |
| POST | `/api/guide/sonde` | [studio.py](studio.py) · `sonde_guide` |
| POST | `/api/generation` | [studio.py](studio.py) · `generation` |
| GET | `/api/collectif` | [studio.py](studio.py) · `lire_collectif` |
| POST | `/api/collectif` | [studio.py](studio.py) · `entrainer_collectif` |
| POST | `/api/competences` | [studio.py](studio.py) · `competences` |
| GET | `/api/controleur` | [studio.py](studio.py) · `bilan_controleur` |
| POST | `/api/controleur` | [studio.py](studio.py) · `calibrer` |
| GET | `/api/jobs/{identifiant}` | [studio.py](studio.py) · `job` |
| POST | `/api/jobs/{identifiant}/annuler-envoi` | [studio.py](studio.py) · `annuler_envoi` |
| POST | `/api/corpus/sft` | [studio.py](studio.py) · `corpus_sft` |
| GET | `/api/sft/corpus/plus-grand` | [studio.py](studio.py) · `corpus_sft_plus_grand` |
| POST | `/api/sft/corpus` | [studio.py](studio.py) · `corpus_sft_mesure` |
| GET | `/api/audits` | [studio.py](studio.py) · `audits` |
| GET | `/api/audit/detail` | [studio.py](studio.py) · `audit_detail` |
| POST | `/api/audit` | [studio.py](studio.py) · `audit` |
| POST | `/api/collab/projets` | [studio.py](studio.py) · `collab_creer_projet` |
| GET | `/api/collab/projets` | [studio.py](studio.py) · `collab_liste_projets` |
| POST | `/api/collab/projets/{projet_id}/gestion` | [studio.py](studio.py) · `collab_gestion` |
| POST | `/api/collab/taches/{tid}/liberer` | [studio.py](studio.py) · `collab_liberer` |
| POST | `/api/collab/projets/{projet_id}/reserver` | [studio.py](studio.py) · `collab_reserver` |
| POST | `/api/collab/projets/{projet_id}/taches` | [studio.py](studio.py) · `collab_ajouter_tache` |
| GET | `/api/collab/taches/{tid}/kit` | [studio.py](studio.py) · `collab_kit` |
| POST | `/api/collab/taches/{tid}/battement` | [studio.py](studio.py) · `collab_battement` |
| POST | `/api/collab/taches/{tid}/soumettre` | [studio.py](studio.py) · `collab_soumettre` |
| POST | `/api/collab/projets/{projet_id}/relay` | [studio.py](studio.py) · `collab_relay` |
| POST | `/api/collab/projets/{projet_id}/integrer` | [studio.py](studio.py) · `collab_integrer` |
| POST | `/api/collab/local/importer` | [studio.py](studio.py) · `collab_importer_kit` |
| POST | `/api/collab/local/demarrer` | [studio.py](studio.py) · `collab_demarrer` |
| POST | `/api/collab/local/contribution` | [studio.py](studio.py) · `collab_contribuer` |
| GET | `/api/collab/local/contributions` | [studio.py](studio.py) · `collab_contributions` |
| GET | `/api/collab/local/telecharger/{nom}` | [studio.py](studio.py) · `collab_telecharger` |
| POST | `/api/hf/fiche` | [studio.py](studio.py) · `fiche` |
| POST | `/api/hf/space/{action}` | [studio.py](studio.py) · `demo_space` |
| POST | `/api/hf/publier` | [studio.py](studio.py) · `publier_sur_hub` |
| POST | `/api/hf/export` | [studio.py](studio.py) · `export` |
| POST | `/api/hf/gguf` | [studio.py](studio.py) · `exporter_gguf_public` |
| GET | `/api/jobs/{identifiant}/fichiers/{nom}` | [studio.py](studio.py) · `telecharger_export` |
| POST | `/initialiser` | [worker.py](worker.py) · `traiter` |
| POST | `/paquet` | [worker.py](worker.py) · `traiter` |
| POST | `/valider` | [worker.py](worker.py) · `traiter` |
| POST | `/snapshot` | [worker.py](worker.py) · `traiter` |
| GET | `/etat` | [worker.py](worker.py) · `do_GET` |
| POST | `/eclat` | [worker.py](worker.py) · `do_POST` |

## Schémas de requête

Champs déclarés par classe. Consulter aussi la classe parente et les validateurs.

### PartieTexte · [api_inference.py](api_inference.py)

Hérite de BaseModel

- `type: Literal['text']`
- `text: str`

### Message · [api_inference.py](api_inference.py)

Hérite de BaseModel

- `role: Literal['system', 'developer', 'user', 'assistant']`
- `content: str | list[PartieTexte]`
- `images: list | None = None`

### Parametres · [api_inference.py](api_inference.py)

Hérite de BaseModel

- `temperature: float = Field(default=0.65, ge=0, le=2)`
- `top_p: float = Field(default=1.0, gt=0, le=1)`
- `seed: int | None = Field(default=None, ge=-2 ** 63, le=2 ** 63 - 1)`

### RequeteOpenAI · [api_inference.py](api_inference.py)

Hérite de Parametres

- `model: str | None = None`
- `max_tokens: int | None = Field(default=None, ge=1)`
- `max_completion_tokens: int | None = Field(default=None, ge=1)`
- `repetition_penalty: float = Field(default=1.0, gt=0, le=10)`
- `stop: str | list[str] | None = None`
- `stream: bool = False`
- `stream_options: dict | None = None`
- `n: Literal[1] = 1`
- `tools: list | None = None`

### TourOpenAI · [api_inference.py](api_inference.py)

Hérite de Message

- `role: Literal['system', 'developer', 'user', 'assistant', 'tool']`
- `content: str | list[PartieTexte] | None = None`
- `tool_calls: list[Appel] | None = None`
- `tool_call_id: str | None = None`

### ChatOpenAI · [api_inference.py](api_inference.py)

Hérite de RequeteOpenAI

- `tools: list[Outil] | None = Field(default=None, max_length=128)`
- `tool_choice: Literal['none', 'auto', 'required'] | dict | None = None`
- `messages: list[TourOpenAI] = Field(min_length=1)`

### CompletionOpenAI · [api_inference.py](api_inference.py)

Hérite de RequeteOpenAI

- `prompt: str`

### OptionsOllama · [api_inference.py](api_inference.py)

Hérite de Parametres

- `num_predict: int = Field(default=256, ge=-2)`
- `repeat_penalty: float = Field(default=1.0, gt=0, le=10)`
- `stop: str | list[str] | None = None`

### RequeteOllama · [api_inference.py](api_inference.py)

Hérite de BaseModel

- `model: str | None = None`
- `stream: bool = True`
- `options: OptionsOllama = Field(default_factory=OptionsOllama)`
- `format: str | dict | None = None`

### ChatOllama · [api_inference.py](api_inference.py)

Hérite de RequeteOllama

- `messages: list[Message] = Field(min_length=1)`
- `tools: list | None = None`

### GenerationOllama · [api_inference.py](api_inference.py)

Hérite de RequeteOllama

- `prompt: str = ''`
- `keep_alive: str | int | None = None`
- `system: str = ''`
- `raw: bool = False`
- `images: list | None = None`

### ShowOllama · [api_inference.py](api_inference.py)

Hérite de BaseModel

- `model: str | None = None`
- `name: str | None = None`

### Options · [efficacite.py](efficacite.py)

Hérite de BaseModel

- `professeur: str = ''`
- `influence: float = Field(0.2, gt=0, le=0.8)`
- `positions: int = Field(64, ge=1, le=512)`
- `temperature: float = Field(2.0, ge=1.0, le=5.0)`
- `frequence: int = Field(1, ge=1, le=1000)`
- `ciblage: Literal['non', 'manuel', 'auto'] = 'non'`
- `gel: int = Field(0, ge=0, le=31)`
- `patience: int = Field(3, ge=1, le=30)`
- `gain: float = Field(0.005, ge=0, le=0.2)`
- `machines: int = Field(1, ge=1, le=32)`
- `rang: int = Field(0, ge=0, le=31)`
- `adresse: str = '127.0.0.1'`
- `port: int = Field(29500, ge=1024, le=65535)`

### Connexion · [fabrique.py](fabrique.py)

Hérite de BaseModel

- `hote: str = '127.0.0.1'`
- `autoriser_lan: bool = False`
- `port: int = Field(8080, ge=1024, le=65535)`
- `cle: SecretStr = SecretStr('')`

### Projet · [fabrique.py](fabrique.py)

Hérite de Connexion

- `nom: str = Field(pattern='^[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}$')`
- `modele: str = Field('', max_length=250)`
- `mode: Literal['express', 'intelligent', 'professeur', 'auto'] = 'professeur'`
- `intervalle: int = Field(1, ge=1, le=1000)`
- `anticiper_sources: bool = True`
- `court: bool = False`
- `banc: bool = False`
- `archive: str = Field('', pattern='^[a-zA-Z0-9_-]{0,63}$')`
- `hors_ligne: bool = False`
- `probabilites: bool = False`
- `taille_banc: int = Field(8, ge=1, le=500)`
- `comparer_court: bool = True`
- `apprentissage: str = Field('general', pattern='^[a-zA-Z0-9_-]{1,60}$')`
- `amorcage: int = Field(100, ge=5, le=100000)`
- `mutualiser: bool = True`
- `marge: int = Field(12, ge=0, le=50)`
- `erreur: int = Field(15, ge=1, le=100)`
- `audit: int = Field(10, ge=0, le=100)`
- `gpu_aux: str = Field('cpu', pattern='^(auto|cpu|cuda:[0-9]{1,2})$')`
- `classifieur: bool = False`
- `semantique: bool = False`
- `similarite: float = Field(0.96, ge=0.7, le=1)`
- `recette: str = Field(min_length=1, max_length=24000)`
- `nombre: int = Field(10, ge=1, le=1000000)`
- `segment: int = Field(5000, ge=500, le=32000)`
- `plafond: int = Field(4, ge=1, le=64)`
- `seuil: int = Field(60, ge=0, le=100)`
- `validation: int = Field(10, ge=1, le=30)`
- `filtre: bool = True`
- `export_seul: bool = False`

### Fonction · [outils_chat.py](outils_chat.py)

Hérite de BaseModel

- `name: str = Field(pattern='^[a-zA-Z0-9_-]{1,64}$')`
- `description: str = ''`
- `parameters: dict = Field(default_factory=lambda: {'type': 'object'})`

### Outil · [outils_chat.py](outils_chat.py)

Hérite de BaseModel

- `type: str = Field(pattern='^function$')`
- `function: Fonction`

### Invocation · [outils_chat.py](outils_chat.py)

Hérite de BaseModel

- `name: str = Field(pattern='^[a-zA-Z0-9_-]{1,64}$')`
- `arguments: str`

### Appel · [outils_chat.py](outils_chat.py)

Hérite de BaseModel

- `id: str = Field(min_length=1, max_length=256)`
- `type: str = Field(pattern='^function$')`
- `function: Invocation`

### Selection · [publication_corpus.py](publication_corpus.py)

Hérite de BaseModel

- `export: str = Field(max_length=210)`

### Preparation · [publication_corpus.py](publication_corpus.py)

Hérite de Selection

- `mode: Literal['physical', 'recipe'] = 'physical'`
- `audit: str = Field(pattern='^[a-f0-9]{64}$')`
- `sources: dict[str, str] = Field(min_length=1, max_length=100)`
- `taille: int = Field(default=128, ge=16, le=512)`
- `seuil: int = Field(default=0, ge=0, le=100)`

### Depot · [publication_corpus.py](publication_corpus.py)

Hérite de BaseModel

- `depot: str = Field(pattern=f'^{NOM}/{NOM}$')`

### Importation · [publication_corpus.py](publication_corpus.py)

Hérite de Depot

- `reconstruire: bool = False`
- `limite: int = Field(default=250000, ge=1, le=1000000)`

### Envoi · [publication_corpus.py](publication_corpus.py)

Hérite de Depot

- `paquet: str = Field(pattern='^[0-9a-f]{32}$')`
- `public: bool = False`
- `confirmation: str = Field(max_length=200)`
- `droits: bool = False`

### PublicationModele · [publication_modele.py](publication_modele.py)

Hérite de BaseModel

- `modele: str`
- `repo_id: str`
- `format: Literal['bf16', 'Q8_0', 'F32']`
- `public: StrictBool`

### OptionsSpace · [publication_space.py](publication_space.py)

Hérite de BaseModel

- `modele: str`
- `repo_id: str`
- `space_id: str`
- `public: StrictBool = False`
- `actualiser: StrictBool = False`
- `mode: Literal['Assistant', 'Complétion / Completion'] = 'Assistant'`
- `maximum: int = Field(default=64, ge=1, le=256)`
- `temperature: float = Field(default=0.65, ge=0, le=1.5)`
- `top_p: float = Field(default=0.9, ge=0.05, le=1)`

### CalibrageLR · [studio.py](studio.py)

Hérite de BaseModel

- `base: str = ''`
- `mode: str = 'nouveau'`
- `width: int = Field(256, ge=8, le=4096, multiple_of=8)`
- `batch: int = Field(4, ge=1, le=1024)`

### ParcoursInt4 · [studio.py](studio.py)

Hérite de BaseModel

- `bits_kv: Literal[0, 4, 8] = 4`
- `cible: int = Field(ge=8, le=1048576)`
- `segment: int = Field(ge=64, le=4096)`
- `tours: int = Field(ge=1, le=10000)`
- `exposant: float = Field(ge=0, le=1)`
- `lots: list[int] = Field(min_length=1, max_length=20)`
- `fenetres: list[int] = Field(min_length=1, max_length=32)`
- `distantes: list[int] = Field(min_length=1, max_length=32)`
- `page: int = Field(ge=1, le=8192)`
- `auto: bool`
- `deport: bool`
- `sonde: bool`
- `seuil: bool`

### AjoutInt4 · [studio.py](studio.py)

Hérite de BaseModel

- `couches: int = Field(ge=1, le=128)`
- `experts: int = Field(ge=1, le=128)`
- `top_k: int = Field(ge=1, le=128)`
- `specialiste: int = Field(ge=0, le=65536)`
- `partage: int = Field(ge=0, le=65536)`

### ConstructionInt4 · [studio.py](studio.py)

Hérite de BaseModel

- `ajout: AjoutInt4 | None = None`
- `actif: int = Field(ge=0, le=31)`
- `joint: int = Field(0, ge=-1)`

### OptionsCollectif · [studio.py](studio.py)

Hérite de BaseModel

- `continu: bool = False`
- `positions: Literal[32, 64, 128, 256, 512] = 128`
- `contextuel: bool = False`
- `dimension: Literal[16, 32, 64] = 32`
- `k: int = Field(32, ge=8, le=64)`
- `memoire: bool = False`

### CalibrationCollectif · [studio.py](studio.py)

Hérite de OptionsCollectif

- `gpu_aux: str = Field('auto', pattern='^(auto|cpu|cuda:[0-9]{1,2})$')`
- `appareil_calibration: str = Field('auto', pattern='^(auto|cpu|cuda:[0-9]{1,2})$')`
- `modele: str`
- `texte: str = Field(min_length=1, max_length=100000)`

### SortieCollective · [studio.py](studio.py)

Hérite de OptionsCollectif

- `mode: str = Field(pattern='^(vote|appris|adaptatif|contextuel)$')`
- `poids: list[float] | None = Field(None, max_length=32)`
- `seuil: float = Field(0, ge=-0.2, le=0.2, allow_inf_nan=False)`

### AtelierCorpus · [studio.py](studio.py)

Hérite de BaseModel

- `pedagogie: Literal['non', 'recit', 'explication', 'domaine'] = 'non'`
- `seuil: int = Field(45, ge=0, le=100)`
- `proches: bool = False`
- `recycler: bool = True`
- `packing: bool = True`
- `unite: str = Field('tokens', pattern='^(tokens|documents)$')`
- `langue: str = Field('toutes', pattern='^(toutes|fr|en|es|code)$')`
- `qualite: bool = False`
- `dedup: bool = True`
- `etages: dict[str, str] = Field(default_factory=dict)`

### ModeKernels · [studio.py](studio.py)

Hérite de BaseModel

- `run_id: str`
- `mode: Literal['standard', 'adaptatif', 'optimise', 'experimental']`

### RepriseDirecte · [studio.py](studio.py)

Hérite de BaseModel

- `experts_adaptatifs: bool = False`
- `mode_kernels: Literal['standard', 'adaptatif', 'optimise', 'experimental'] | None = None`
- `modele: str`
- `pas: int = Field(ge=0)`
- `objectif: int = Field(gt=0)`

### Entrainement · [studio.py](studio.py)

Hérite de CalibrageLR

- `couture: bool = False`
- `efficacite: OptionsEfficacite | None = None`
- `placement_global: Literal['auto', 'resident', 'pagine'] = 'auto'`
- `profondeur: int = Field(1, ge=0, le=32)`
- `auxiliaire: float = Field(0, ge=0, le=1)`
- `rotation: bool = False`
- `recits: Literal[0, 2, 5] | None = None`
- `experience: Literal['A', 'B', 'C'] | None = None`
- `collectif: OptionsCollectif | None = None`
- `atelier_corpus: AtelierCorpus | None = None`
- `tirage: bool = False`
- `construction_int4: ConstructionInt4 | None = None`
- `parcours_int4: ParcoursInt4 | None = None`
- `data: str = ''`
- `train_file: str = ''`
- `val_file: str = ''`
- `hf_dataset: str = ''`
- `hf_config: str = ''`
- `text_field: str = 'text'`
- `hf_split: str = 'train'`
- `hf_rows: int = Field(0, ge=0)`
- `streaming: bool = False`
- `workers: str = ''`
- `device: str = 'cuda'`
- `gpu_aux: str = Field('auto', pattern='^(auto|cpu|cuda:[0-9]{1,2})$')`
- `layers: int = Field(8, ge=1, le=128)`
- `etages: int = Field(2, ge=1, le=32)`
- `etage_actif: int = Field(-1, ge=-1, le=31)`
- `cycle_etages: bool = False`
- `cycle_memes_lots: bool = False`
- `porte_contexte: bool = False`
- `consolidation: int | None = Field(None, ge=0)`
- `contexte_direct: bool = True`
- `controleur_auto: bool = False`
- `cycle_sft_passages: float | None = Field(None, gt=0, le=10)`
- `experts: int = Field(8, ge=0, le=128)`
- `couches_etages: list[int] | None = Field(None, min_length=1, max_length=32)`
- `experts_etages: list[int] | None = Field(None, min_length=1, max_length=32)`
- `largeurs_experts: list[int] | None = Field(None, min_length=1, max_length=32)`
- `largeurs_partages: list[int] | None = Field(None, min_length=1, max_length=32)`
- `top_k_etages: list[int] | None = Field(None, min_length=1, max_length=32)`
- `top_k: int = Field(2, ge=1)`
- `contexte: int = Field(512, ge=8, le=1048576)`
- `vocab: int = Field(8192, ge=128, le=262144)`
- `pas: int = Field(2000, ge=1)`
- `report: int = Field(50, ge=1)`
- `refresh: int = Field(10, ge=1)`
- `seed: int = Field(19, ge=0, le=2 ** 32 - 1)`
- `lr: float = Field(0, ge=0, le=1)`
- `lr_auto: bool = False`
- `lr_plan: Literal['auto', 'fixe', 'cosinus', 'plateau'] = 'auto'`
- `lr_chauffe: int = Field(-1, ge=-1)`
- `lr_fin: float = Field(0.25, gt=0, le=1)`
- `lr_patience: int = Field(4, ge=2)`
- `lr_reduction: float = Field(0.5, gt=0, lt=1)`
- `lr_lion: float = Field(1.0, gt=0, le=4)`
- `lr_routeur: float = Field(0.5, gt=0, le=4)`
- `cout_h: float = Field(0, ge=0)`
- `partage: bool = True`
- `stockage: str = Field('standard', pattern='^(standard|ram|disque)$')`
- `volume_pages: str = Field('studio', pattern='^(studio|maison)$')`
- `reprise_pages: str = ''`
- `tranche: int = Field(4, ge=1, le=32)`
- `sauvegarde_minutes: int = Field(5, ge=1, le=1440)`
- `cache_mio: int = Field(256, ge=0, le=8192)`
- `precision_experts: Literal['bf16', 'int4'] | None = None`
- `cache_adaptatif: bool = False`
- `mode_experts: Literal['standard', 'cache', 'auto', 'groupe'] = 'standard'`
- `retour_direct: bool = False`
- `cache_predictif: bool = False`
- `ouverture_fusionnee: bool = False`
- `anticiper: bool = True`
- `kernels: dict | None = None`
- `attention_config: dict | None = None`
- `moteur: str = Field('adamw', pattern='^(adamw|lion[48]|hybride[48]|hybride-adafactor)$')`
- `prefixe_bits: int = Field(0, ge=0, le=8)`
- `liberer: bool = False`
- `adam8bit: bool = False`
- `checkpointing: bool = True`
- `compile: bool = False`
- `prefetch: bool = False`
- `offload: bool = False`
- `vision: bool = False`
- `geler_llm: bool = False`
- `extension: bool = False`

### Calibration · [studio.py](studio.py)

Hérite de BaseModel

- `modele: str`
- `texte: str = Field(min_length=1, max_length=100000)`

### Generation · [studio.py](studio.py)

Hérite de BaseModel

- `graine_generation: int | None = Field(None, ge=0, le=2147483647)`
- `collectif: SortieCollective | None = None`
- `appareil: str | None = Field(None, pattern='^(cpu|cuda:[0-9]{1,2})$')`
- `repli_cpu: bool = False`
- `appareil_int4: str = Field('cpu', pattern='^(cpu|cuda:[0-9]{1,2})$')`
- `cache_int4: int = Field(256, ge=0, le=8192)`
- `groupe_int4: int = Field(4, ge=1, le=32)`
- `anticiper_int4: bool = True`
- `etages_dynamiques: bool = False`
- `placement_auto: bool = False`
- `favoris: bool = False`
- `prediction: bool = False`
- `projection: Literal['non', 'auto', 'oui'] = 'non'`
- `kv_dynamique: bool = False`
- `speculation: int = Field(0, ge=0, le=4)`
- `controleur_appris: bool = False`
- `sortie_auto: bool = False`
- `modele: str`
- `prompt: str = Field(min_length=1, max_length=8388608)`
- `historique: list[dict[str, str]] = Field(default_factory=list, max_length=100)`
- `temperature: float = Field(0.65, ge=0, le=3)`
- `top_p: float = Field(0.9, gt=0, le=1)`
- `seuil_sortie: float = Field(0.0, ge=0, le=1)`
- `stabilite: bool = False`
- `entropie_max: float | None = Field(None, ge=0, allow_inf_nan=False)`
- `repetition_penalty: float = Field(1.05, ge=1, le=3)`
- `maximum: int = Field(128, ge=1, le=1024)`
- `brut: bool = False`
- `image: str | None = Field(None, max_length=12000000)`

### AuditQualite · [studio.py](studio.py)

Hérite de BaseModel

- `modele: str`
- `profil: str = 'express'`
- `tarif_horaire: float | None = Field(None, ge=0, allow_inf_nan=False)`

### MesureCorpusSFT · [studio.py](studio.py)

Hérite de BaseModel

- `base: str`
- `mode: str = 'finetune'`
- `data: str = ''`
- `train_file: str = ''`
- `val_file: str = ''`
- `text_field: str = 'text'`
- `contexte: int = Field(512, ge=8, le=1048576)`
- `extension: bool = False`

### IdentiteModele · [studio.py](studio.py)

Hérite de BaseModel

- `modele: str`
- `alias: str = Field(max_length=32)`
- `note: str = Field(max_length=500)`

## Studio

Commandes de [index.html](studio_web/index.html) et contrôles dynamiques des compétences et de Relay, regroupés par vue.

### commun

- input · `hf-secret`, `modele-alias`
- Menu `studio-language` · `fr`, `en`
- Menu `models` · voir Studio
- textarea · `modele-note`
- button · `gp-mode-toggle`, `preparer-int4`, `modele-fiche`, `int4-fermer`, `int4-reprendre`, `hf-fermer`, `hf-oublier`, `hf-sauver`, `modele-fermer`, `modele-reprendre-recette`, `modele-supprimer`, `modele-enregistrer`

### accueil

- button · `gp-btn-archi`, `gp-archi-essai`, `data-gp-hf=HuggingFaceFW/fineweb-edu:sample-10BT`, `data-gp-hf=HuggingFaceFW/fineweb-2:fra_Latn`, `data-gp-hf=codeparrot/github-code-clean:Python-all`

### collab

- input · `hub-repo`, `collab-nom`, `collab-description`, `collab-base`, `hub-target`, `co-chemin`, `collab-pas`, `collab-batch-lot`, `collab-seed`, `collab-archive-source`, `collab-corpus-sha`, `collab-fabrique-projet`, `collab-fabrique-recette`, `co-lignes`, `co-nombre`, `co-source`, `co-debut`, `collab-fabrique-seuil`, `collab-graines`, `collab-etape-branche`, `collab-checkpoint`, `collab-couture`, `collab-serveur`, `collab-jeton-saisi`, `collab-pseudo`, `collab-materiel`, `collab-fichier-kit`, `collab-archive-locale`, `collab-juge`, `collab-batch-local`, `relay-rounds`, `relay-names`, `relay-archive`, `relay-steps`, `relay-batch`, `relay-global`
- Menu `hub-filter` · `fabrique_corpus`, `etage_int4`, `evaluation`
- Menu `relay-mode` · `relay`, `manual`
- Menu `collab-type-lot` · `etage_int4`, `fabrique_corpus`, `evaluation`
- Menu `collab-etage` · voir Studio
- Menu `collab-profil-audit` · `express`, `complet`
- Menu `collab-gpu` · `cpu`
- Menu `relay-place` · voir Studio
- Menu `relay-main` · voir Studio
- Menu `relay-choice` · voir Studio
- Menu `relay-device` · voir Studio
- textarea · `hub-summary`, `collab-fabrique-plages`
- button · `co-inviter`, `co-creer`, `hub-search`, `co-fermer`, `collab-creer`, `collab-copier`, `co-lier`, `collab-ajouter-lot`, `collab-integrer`, `co-fermer-invitation`, `collab-rejoindre`, `co-actualiser`, `data-filtre=tous`, `data-filtre=fabrique_corpus`, `data-filtre=etage_int4`, `data-filtre=evaluation`, `co-gerer`, `co-start`, `co-stop`, `relay-join`, `relay-leave`, `co-add`, `collab-demarrer`, `collab-envoyer`, `data-relay=team`, `data-relay=back`, `data-relay=preview`, `data-relay=align`, `data-relay=open`, `data-relay=next`, `data-relay=pause`, `data-relay=resume`, `data-relay=replace`

### train

- input · `preset-recherche`, `profils-tous`, `auto-materiel`, `workers`, `aj-couches`, `aj-experts`, `aj-top_k`, `aj-specialiste`, `aj-partage`, `pas-joint-int4`, `long-actif`, `long-tours`, `long-deport`, `long-sonde`, `long-seuil`, `sauvegarde_minutes`, `reprise_pages`, `tranche`, `cache_mio`, `retour_direct`, `cache_adaptatif`, `cache_predictif`, `ouverture_fusionnee`, `anticiper`, `largeurs_experts`, `largeurs_partages`, `kv_heads`, `page`, `facteur`, `fenetres`, `distantes`, `bases`, `cpu`, `livre-long`, `livre-position`, `minutes-guide`, `g-condition`, `g-court`, `g-fr`, `corpus-on`, `corpus-pack`, `corpus-recycle`, `corpus-dedup`, `corpus-seuil`, `corpus-proches`, `corpus-quality`, `hf_config`, `hf_split`, `hf_rows`, `streaming`, `train_file`, `val_file`, `data`, `text_field`, `corpus-random`, `seed`, `cible-tokens`, `sft-auto`, `pas-sft-manuel`, `lr_auto`, `lr_chauffe`, `lr_fin`, `lr_patience`, `lr_reduction`, `lr_lion`, `lr_routeur`, `eff-influence`, `eff-positions`, `eff-temperature`, `eff-frequence`, `eff-gel`, `eff-patience`, `eff-gain`, `eff-machines`, `eff-rang`, `eff-adresse`, `eff-port`, `rotation`, `auxiliaire`, `consolidation`, `contexte_direct`, `controleur_auto`, `jury-auto`, `jury-contexte`, `jury-memoire`, `groupe`, `liberer`, `data-kernel=experts`, `data-kernel=routage`, `data-kernel=lion4`, `data-kernel=rope`, `data-kernel=entropie`, `data-kernel=pages`, `kernel-scheduler`, `sft-confirmer`, `mv-time`, `mv-exit`, `fill`, `reference`, `fill-auto`
- Menu `mode` · `nouveau`, `greffe`, `coudre`, `ajouter_etage`, `finetune`, `resume`, `professeur`, `express`, `intelligent`, `auto`
- Menu `base` · voir Studio
- Menu `preset-choix` · voir Studio
- Menu `device` · `cpu`
- Menu `gpu-aux` · `auto`, `cpu`
- Menu `etage_actif` · `-1`
- Menu `joint-int4` · `0`, `-1`, `manuel`
- Menu `long-cible` · voir Studio
- Menu `long-segment` · voir Studio
- Menu `long-kv` · `0`, `8`, `4`
- Menu `long-auto` · `auto`, `manuel`
- Menu `long-rope` · `0.5`, `1`, `0`
- Menu `type-reseau` · `dense`, `moe`
- Menu `profil-etages` · `uniforme`, `personnalise`, `decroissant`, `pyramidal`
- Menu `stockage` · `standard`, `ram`, `disque`
- Menu `precision_experts` · `int4`, `bf16`
- Menu `volume_pages` · `studio`
- Menu `mode_experts` · `standard`, `cache`, `auto`, `groupe`
- Menu `bits` · `0`, `8`, `4`
- Menu `priorite` · `1`, `0`, `2`
- Menu `minimum-guide` · `1`, `2`, `5`, `10`, `35`, `0`
- Menu `part-recits` · `0`, `2`, `5`
- Menu `corpus-unit` · `tokens`, `documents`
- Menu `corpus-lang` · `toutes`, `fr`, `en`, `es`, `code`
- Menu `corpus-pedagogie` · `non`, `domaine`, `recit`, `explication`
- Menu `corpus-stage` · voir Studio
- Menu `corpus-filter` · voir Studio
- Menu `orientation-corpus` · `generaliste`, `mixte`, `equilibre`, `python`, `texte`, `raisonnement`, `dialogue`
- Menu `corpus-sft-profil` · `fr-texte-raisonnement`, `fr-code-raisonnement`, `fr-raisonnement`, `fr-code`, `fr-texte`, `fr-court`
- Menu `source` · `hf`, `fichiers`, `data`
- Menu `pas-sft-passage` · `0.25`, `0.5`, `1`, `2`
- Menu `lr_plan` · `auto`, `fixe`, `cosinus`, `plateau`
- Menu `eff-professeur` · voir Studio
- Menu `eff-ciblage` · `non`, `manuel`, `auto`
- Menu `profondeur` · voir Studio
- Menu `placement_global` · `auto`, `resident`, `pagine`
- Menu `mode-consolidation` · `auto`, `manuel`, `non`
- Menu `jury-methode` · `periodique`, `continu`
- Menu `jury-positions` · voir Studio
- Menu `jury-dimension` · `16`, `32`, `64`
- Menu `jury-k` · voir Studio
- Menu `moteur` · `adamw`, `lion8`, `lion4`, `hybride8`, `hybride4`, `hybride-adafactor`
- Menu `prefixe_bits` · `0`, `8`, `4`
- Menu `kernel-mode` · `auto`, `standard`, `optimise`, `adaptatif`, `experimental`
- Menu `mv-speed` · `.5`, `1`, `2`, `4`
- Menu `mv-history` · `0`, `128`, `8192`, `1048576`
- textarea · `corpus-raw`, `hf_dataset`
- button · `data-ambition=taille`, `data-ambition=vitesse`, `data-ambition=long`, `corpus-liberer`, `preset-appliquer`, `suite-3060`, `global-3060`, `creer-e0`, `ajouter-int4`, `batch-paire`, `reprise-annuler`, `relire-pages`, `data-redaction=None`, `ouvrir-profils`, `profil-long`, `palier-long`, `reset-long`, `autre-route`, `data-variation=-1`, `data-variation=1`, `data-variation=0`, `recits-libre`, `data-gp-hf=HuggingFaceFW/fineweb-edu:sample-10BT`, `data-gp-hf=HuggingFaceFW/fineweb-2:fra_Latn`, `data-gp-hf=codeparrot/github-code-clean:Python-all`, `suggerer-source`, `domaines-defaut`, `domaines-appliquer`, `corpus-narratif`, `corpus-example`, `corpus-apply`, `corpus-reset`, `corpus-cards`, `appliquer-orientation-corpus`, `preparer-sft`, `hf-acces`, `hf-apercu`, `appliquer-pas-tokens`, `passage-recommande`, `pas-sft-analyser`, `pas-sft-appliquer`, `pas-sft-corpus-plus-grand`, `calibrer-lr`, `gradient-libre`, `data-moteur=adamw`, `data-moteur=hybride8`, `data-moteur=hybride4`, `precedent`, `suivant`, `lancer`, `data-film=train`, `data-film=gen`, `mv-play`, `mv-step`, `mv-reset`, `profil-detail`

### fabrique

- input · `lib-from`, `lib-rebuild`, `lib-limit`, `lib-all`, `lib-score`, `lib-target`, `lib-rights`, `lib-confirm`, `lib-name`, `lib-quota`, `nom`, `nombre`, `court`, `probabilites`, `apprentissage`, `amorcage`, `erreur`, `marge`, `audit`, `mutualiser`, `classifieur`, `semantique`, `similarite`, `hote`, `port`, `cle`, `autoriser_lan`, `modele`, `hors_ligne`, `taille_banc`, `comparer_court`, `seuil`, `validation`, `filtre`, `segment`, `plafond`
- Menu `fab-device` · `auto`, `cpu`
- Menu `lib-select` · voir Studio
- Menu `lib-mode` · `physical`, `recipe`
- Menu `lib-size` · `32`, `128`, `256`, `512`
- Menu `lib-version` · voir Studio
- Menu `lib-visibility` · `private`, `public`
- Menu `origine` · `profil`, `atelier`, `libre`
- Menu `mode` · `nouveau`, `greffe`, `coudre`, `ajouter_etage`, `finetune`, `resume`, `professeur`, `express`, `intelligent`, `auto`
- Menu `archive` · voir Studio
- textarea · `recette`
- button · `data-library=list`, `data-library=build`, `data-library=share`, `lib-refresh`, `lib-use`, `lib-continue`, `lib-share`, `lib-download`, `lib-audit`, `lib-prepare`, `lib-token`, `lib-upload`, `lib-stop`, `gp-installer-qualite`, `gp-lancer-annuler`, `gp-lancer-ok`, `gp-qualite-annuler`, `gp-qualite-ok`, `data-gp-recette=fr-code`, `data-gp-recette=maths`, `data-gp-recette=test`, `data-gp-taille=20`, `data-gp-taille=200`, `data-gp-taille=2000`, `gp-fab-passer-expert`, `gp-fab-lancer`, `fab-restaurer`, `fab-detect`, `fab-banc`, `fab-demarrer`, `fab-export`, `fab-stop`, `lib-open`, `fab-utiliser`

### run

- Menu `source-courbes` · `auto`, `modele`, `run`
- Menu `pilotage-mode` · voir Studio
- Menu `reference-donnees` · voir Studio
- Menu `croissance-intervalle` · `0`, `1`, `10`, `250`
- Menu `croissance-patience` · voir Studio
- Menu `croissance-marge` · `0.2`, `0.5`, `1`, `2`
- Menu `croissance-limite` · `10`, `20`, `30`
- Menu `chart-axe` · `global`, `phase`
- Menu `chart-cycle` · voir Studio
- Menu `unite-pertes` · `auto`, `nats`, `bpb`
- Menu `zoom-pertes` · `auto`, `tout`
- Menu `lissage-pertes` · `1`, `5`, `20`
- Menu `routage-etage` · voir Studio
- Menu `skill-freq` · voir Studio
- button · `pause`, `stop`, `refine`, `voir-validation-hf`, `pilotage-appliquer`

### chat

- input · `temperature`, `graine-generation`, `top-p`, `jury-poids`, `jury-seuil`, `jury-memoire-chat`, `jury-contexte-chat`, `seuil-sortie`, `stabilite-sortie`, `entropie-sortie`, `penalty`, `max-tokens`, `chat-image`, `chat-auto`, `kv-dynamique`, `speculation`, `int4-groupe`, `int4-cache`, `int4-anticiper`, `placement-auto`, `favoris`, `prediction`, `etages-dynamiques`, `api-tools`
- Menu `sondes-choix` · `toutes`, `recits`, `initial`
- Menu `chat-mode` · `assistant`, `brut`
- Menu `politique-sortie` · `auto`, `complet`, `appris`, `manuel`, `vote`, `arbitre`, `contextuel`, `adaptatif`
- Menu `jury-k-chat` · voir Studio
- Menu `jury-dimension-chat` · `16`, `32`, `64`
- Menu `jury-appareil` · `auto`, `cpu`
- Menu `chat-device` · `auto`, `cpu`
- Menu `projection-int4` · `non`, `auto`, `oui`
- Menu `api-protocole` · `openai`, `ollama`
- textarea · `prompt`, `jury-texte`, `controleur-texte`
- button · `chat-reset`, `corpus-probe`, `envoyer`, `jury-calibrer`, `controleur-entrainer`, `api-copier`, `skill-run`

### audit

- input · `audit-tarif`
- Menu `audit-profil` · `complet`, `express`
- Menu `audit-tri` · `score`, `secondes_tache`, `tokens_seconde`, `vram`, `cout_tache`
- Menu `audit-axe` · `date`, `tokens`
- Menu `skill-pick-0` · voir Studio
- Menu `skill-pick-1` · voir Studio
- button · `auditer-express`, `auditer-complet`

### hf

- input · `repo-id`, `space-id`, `space-length`, `space-temp`, `space-top`
- Menu `hf-format` · `gguf`, `bf16`
- Menu `gguf-quant` · `Q8_0`, `F32`
- Menu `hf-visibility` · `private`, `public`
- Menu `space-action` · `create`, `update`
- Menu `space-access` · `private`, `public`
- Menu `space-mode` · `Assistant`, `Complétion / Completion`
- button · `hf-publish`, `hf-config-token`, `space-test`, `space-publish`, `exporter`, `exporter-gguf`

## Modules et symboles publics

- **[api_inference.py](api_inference.py)** Interfaces HTTP d’inférence textuelle OpenAI et Ollama.
  - `route_inference`, `CorsInference`, `erreur_api`, `RouteInference`, `PartieTexte`, `Message`, `Parametres`, `RequeteOpenAI`, `TourOpenAI`, `ChatOpenAI`, `CompletionOpenAI`, `OptionsOllama`, `RequeteOllama`, `ChatOllama`, `GenerationOllama`, `ShowOllama`, `prompt_chat`, `sequences_arret`, `couper_arret`, `maintenant`, `decrire_public`, `identifiant_modele`, `MoteurInference`, `avancer`, `fermer`, `evenements`, `FluxInference`, `usage`, `sse`, `ndjson`, `repondre`, `ajouter_api_inference`, `creer_app_inference`, `lancer_serveur`
- **[app.py](app.py)** Point d'entrée en ligne de commande (GUI, entraînement, génération).
  - `liste_entiers`, `cli`
- **[arbitre_continu.py](arbitre_continu.py)** Apprentissage détaché sur les sorties du paquet courant, sans rejouer les étages.
  - `actif`, `reserve`, `Continu`, `validation`
- **[atelier_corpus.py](atelier_corpus.py)** Lecture après tokenisation, objectifs de mélange et compteurs au dernier lot consommé.
  - `diagnostic`, `score_document`, `signature_document`, `type_source`, `score_adapte`, `selection`, `empreinte`, `etage`, `specification`, `sources`, `libelle`, `ouvrir_local`, `blocs_locaux`, `empreinte_locale`, `documents_locaux`, `documents`, `Lecture`, `lots`, `cache_atelier`, `preparer`, `bilan_segment`, `apercu`, `evaluer`
- **[audit_qualite.py](audit_qualite.py)** Suite locale versionnée. Les réponses Python sont uniquement analysées en AST.
  - `normaliser`, `ast_conforme`, `objet_json`, `verifier`, `bilan`, `executer`, `principal`
- **[banc_adaptatif.py](banc_adaptatif.py)** Comparaison locale en lecture seule sur un checkpoint INT4.
  - `mesurer`
- **[banc_contexte_pagine.py](banc_contexte_pagine.py)** Contrôle de la position sur 1 Mi tokens synthétiques. Ne mesure pas le rappel.
  - `parcours`
- **[banc_experts.py](banc_experts.py)** Microbanc sans checkpoint. Une tranche avec le routage synthétique indiqué.
  - `mesurer`, `banc`, `entrainement`
- **[banc_fabrique.py](banc_fabrique.py)** Comparaison hors apprentissage. Aucune écriture de texte ni mise à jour des poids.
  - `comparer`
- **[banc_hierarchie.py](banc_hierarchie.py)** Mesure de pas réels sur tokens synthétiques, avec écriture puis relecture.
  - `mesurer`
- **[banc_kernels.py](banc_kernels.py)** Comparaison reproductible sur lots synthétiques. Aucun checkpoint modifié.
  - `mesurer`, `inference`
- **[banc_precision.py](banc_precision.py)** Mesure locale sans checkpoint utilisateur, données synthétiques identiques.
  - `essai`
- **[banc_syncro.py](banc_syncro.py)** Microbenchmark local sur poids neufs et sonde de rappel sur checkpoint.
  - `mesurer`, `rappel`, `million`
- **[collaboratif.py](collaboratif.py)** Projet collaboratif Syncro : manifeste, lots de travail et double transport.
  - `ErreurCollab`, `empreinte_fichier`, `empreinte_base`, `ProjetCollab`, `importer_kit`, `construire_contribution`, `valider_contribution`, `fabrique_racine`, `valider_params`, `projets_ouverts`, `preparer_collecte`
- **[collectif.py](collectif.py)** Décision collective facultative. Seule la tête d'arbitrage est ajustée.
  - `revision`, `fichier`, `lire`, `enregistrer`, `conclusion`, `transmettre`, `signaux`, `tete`, `melanger`, `cible`, `indicateurs`, `Observations`, `ajuster`, `reclasser`, `ajuster_contexte`, `observer`, `calibrer`, `Decision`, `capturer`, `finaliser`
- **[config.py](config.py)** Constantes et chemins de l'atelier MoE.
  - `repartition_etages`, `champs_repartition`, `memoire_disponible`, `champs_largeurs`, `dimensions_experts`
- **[construction_int4.py](construction_int4.py)** Plan de croissance des checkpoints paginés et calibration sur leur révision exacte.
  - `profils`, `agrandir`, `configurer`, `calibrer_pages`, `calibrer_long`
- **[contexte_long.py](contexte_long.py)** Attention par pages causales. Les résumés servent uniquement au choix des pages.
  - `verifier`, `valeur`, `compacter`, `deplier`, `Pages`, `poids_prefixe`
- **[controleur_run.py](controleur_run.py)** Cycle de vie du sous-processus d'entraînement et instantanés de son état.
  - `chemin_token_hf`, `enregistrer_token_hf`, `environnement_run`, `ControleurRun`, `SuiviDirect`
- **[controleur_sortie.py](controleur_sortie.py)** Prédit l'accord du premier choix avec le dernier étage, sans modifier le modèle.
  - `statistiques`, `signaux`, `score`, `ControleurSortie`, `avec_distance`, `ajuster`, `entrainer`, `apprendre`, `observer`, `sonder`, `calibrer`, `fichier`, `enregistrer`, `lire`
- **[corpus_recits.py](corpus_recits.py)** Constitution hors ligne du corpus de reprise du modèle B.
  - `base`, `naturel`, `fichiers`, `figer`, `ordre`, `lots`, `charger`
- **[corpus_sft.py](corpus_sft.py)** Prépare le corpus local du profil SFT conversationnel FR et code.
  - `paire`, `cle_question`, `lire_source`, `preparer_corpus`, `couples_prepares`, `categorie_courte`, `preparer_corpus_court`, `publier_corpus`, `preparer_raisonnement`, `preparer_corpus_mixte`
- **[delegation.py](delegation.py)** Délégation et fusion SQLite transactionnelle sur NVMe avec verrouillage strict des plages.
  - `extraire_recette`, `preparer_kit`, `fusionner_bases`
- **[donnees.py](donnees.py)** Chargement de corpus, tokenisation BPE et préparation mémoire légère.
  - `morceaux`, `fenetres_encodees`, `encoder_corpus`, `construire_lot`, `plan`, `indices_validation`, `documents`, `sources_huggingface`, `texte_huggingface`, `conversations_oasst`, `flux_huggingface`, `construire_flux_huggingface`, `iterer_huggingface`, `texte_conversation`, `ouvrir_huggingface`, `est_conversation`, `exemples_sft`, `encoder_echange`, `fenetres_sft`, `bilan_sft_vide`, `encoder_sft`, `separer_corpus`, `gros_dossier`, `charger_corpus`, `mesurer_corpus_sft`, `apprendre_bpe`, `CorpusSupervise`, `CorpusImages`, `images_lot`, `lire_images`, `charger_jsonl_images`, `encoder_images`, `preparer_images`, `verifier_bpe`, `preparer_greffe_etage0`, `preparer_extension_etages`, `preparer_donnees`, `indices_sft`, `finaliser_donnees`
- **[efficacite.py](efficacite.py)** Options du pré-entraînement texte. Aucune connexion par défaut.
  - `Options`, `verifier`, `preparer`, `empreinte`, `Strategie`, `creer`
- **[entrainement.py](entrainement.py)** Boucle d'entraînement sur N étages (en VRAM ou séquentiel RAM <-> VRAM).
  - `protection_sft`, `suivre_sft`, `pic_consolidation`, `plan_consolidation`, `entrainer_paquet_phase`, `entrainer`, `entrainer_cycle_etages`, `entrainer_cycle_sft`, `preparer_et_entrainer`
- **[evaluation.py](evaluation.py)** Génération de texte avec KV-cache, lecture des métriques et tracé des courbes.
  - `mode_modele`, `runs_essais`, `fiche_modele`, `lire_resultats`, `tracer_courbes`, `charger_inference`, `charger`, `continuer`, `repondre_conversation`, `choisir_modele`, `chat_terminal`
- **[evaluer_genesis.py](evaluer_genesis.py)** Évaluation fixe de la sortie complète, indépendante du routage de sortie du Studio.
  - `fenetres`, `mesurer`
- **[execution_collab.py](execution_collab.py)** Exécution locale isolée des lots importés et publication de leurs résultats.
  - `corpus_verifie`, `projet_fabrique`, `executer_lot`
- **[experience_gradient.py](experience_gradient.py)** Corpus commun aux trois reprises du 60 M. Aucun lancement d'entraînement.
  - `sha`, `preparer`, `charger`
- **[experts_groupes.py](experts_groupes.py)** Projections groupées des tranches paginées, BF16 ou INT4 par blocs de 128.
  - `projeter`
- **[experts_pages.py](experts_pages.py)** Experts Syncro INT4. Une tranche dépliée à la fois, sans copie maîtresse FP32.
  - `emballer`, `Cache`, `verifier_bloc`, `arrondir_bf16`, `Banque`, `RoutagePage`
- **[export_hf.py](export_hf.py)** Construit un dépôt Hugging Face local à partir d'un checkpoint Syncro.
  - `lire_checkpoint`, `configuration`, `compter_parametres`, `mesures_run`, `noms_publics`, `model_card`, `titre_public`, `fiche_publique`, `verifier_export_public`, `previsualiser_hf`, `poids_inference`, `generer_exemples`, `exporter_hf`
- **[fabrique.py](fabrique.py)** Fabrique locale. Le processus de lecture HF hérite du jeton du Studio.
  - `Connexion`, `Projet`, `requete`, `modeles`, `NoteInvalide`, `noter`, `publier`, `reglages_reprise`, `lire_reprise`, `construire`, `installer`
- **[flux_donnees.py](flux_donnees.py)** Corpus Hugging Face en flux, validation bornée et prélecture en arrière-plan.
  - `documents_flux`, `fenetres_document`, `fenetres`, `FenetresHF`, `FluxHF`, `meme_flux`, `curseur_flux`, `RejeuLots`, `capacite_prefetch`, `ouvrir_lots`, `TransfertLotsCUDA`, `cache_validation`, `preparer_flux`, `empreinte_lot`, `signer_lot`, `apercu_hf`
- **[fusion_int4.py](fusion_int4.py)** Branches paginées issues d’une base immuable et assemblage avant réalignement.
  - `manifeste`, `page`, `signature`, `preparer`, `fusionner`, `verifier_page`
- **[generer_sft_bonjour.py](generer_sft_bonjour.py)** Génère un corpus SFT complet (~53 200 exemples : socle comportemental + 50 000 exemples HF) au format Syncro.
  - `formater_exemple`, `extraire_reponse_courte`, `collecter_hf`, `generer_corpus_complet`, `separer_questions`
- **[genesis.py](genesis.py)** Plan de référence Genesis 7B. Sans --lancer, ne démarre aucun entraînement.
  - `verifier`, `pas`, `commande`, `main`
- **[gradient_pagine.py](gradient_pagine.py)** Gradient global MoE BF16 ou INT4, un étage résident. Un pas optimiseur par lot.
  - `choisir`, `monter`, `etats`, `etat_rng`, `restaurer`, `traverser`, `retour`, `valider`, `executer`
- **[gradients.py](gradients.py)** Frontières communes au moteur résident et aux experts paginés.
  - `groupes`, `objectif`, `bilan`, `verifier`
- **[gui.py](gui.py)** Interface web Gradio principale de l'atelier MoE.
  - `lancer_interface`
- **[gui_actions.py](gui_actions.py)** Logique métier et callbacks de l'interface Gradio.
  - `urls_workers`, `interroger_worker`, `etats_workers`, `sources_disponibles`, `lister_essais`, `profil_sft`, `choix_reprise`, `verifier_chemin_essai`, `calculer_taille`, `detecter_hf`, `inspecter_routage`
- **[gui_runner.py](gui_runner.py)** Lancement des runs en arrière-plan et suivi temps réel pour Gradio.
  - `demarrer_entrainement`, `arreter_entrainement`, `actualiser_etat`
- **[gui_tabs.py](gui_tabs.py)** Construction des onglets Entraînement, Génération, Chat, Routage.
  - `construire_onglets`
- **[hierarchie.py](hierarchie.py)** Apprentissage texte Syncro par étages. Une génération validée par paquet.
  - `cpu`, `lire`, `estimer_etages`, `Atelier`, `recette_pages`, `entrainer`
- **[inference_pages.py](inference_pages.py)** Lecture seule des checkpoints INT4 de l’Atelier pour le banc d’essai.
  - `BanqueLecture`, `revision`, `fichier`, `charger_pages`, `regler_cache`, `inferer`
- **[installer_classifieur.py](installer_classifieur.py)** Télécharge le classifieur qualité local utilisé par le tri intelligent de la Fabrique.
  - `principal`
- **[kernels_cuda.py](kernels_cuda.py)** Kernels CUDA optionnels. Importés uniquement si Triton est disponible.
  - `lion4`, `Entropie`, `Rotation`, `Routage`, `Lineaires`, `experts`, `pages`, `decoder`, `ProjectionRoPE`
- **[lion_triton.py](lion_triton.py)** Lion avec un moment signé INT8 par bloc de 128 paramètres.
  - `lion8`
- **[modele.py](modele.py)** Architecture Transformer MoE généralisée à N étages locaux avec RoPE et KV-cache.
  - `verifier_phase`, `appliquer_rope`, `Experts`, `Bloc`, `compiler_etages`, `entrainer_etage`, `Modele`
- **[modeling_syncro.py](modeling_syncro.py)** Chargeur et génération autonomes pour les exports Syncro.
  - `construire_modele`, `charger_modele`, `jetons_prompt`, `SortieAdaptative`, `TamponKV`, `iterer_jetons`, `generer`
- **[moteurs_fabrique.py](moteurs_fabrique.py)** Tri local et apprentissage en ligne, sans exécuter le contenu du corpus.
  - `identifiant`, `domaine`, `local`, `express`, `vecteur`, `Eleve`, `cibles_encodeur`, `Encodeur`, `Moteurs`, `archives`, `amorcer`
- **[ollama_local/adapter_llama.py](ollama_local/adapter_llama.py)** Enregistre le graphe Syncro dans la révision llama.cpp utilisée par Ollama.
  - `ajouter`, `adapter`
- **[ollama_local/adapter_source.py](ollama_local/adapter_source.py)** Applique l’adaptateur à la version Ollama épinglée, avant compilation.
  - `adapter`, `precision_native`
- **[ollama_local/gguf_syncro.py](ollama_local/gguf_syncro.py)** Convertit un checkpoint texte Syncro en GGUF F32 ou Q8_0 pour le runner local.
  - `largeurs`, `ecrire_tokenizer`, `Pages`, `ecrire_poids`, `module_gguf`, `verifier_profil_gguf`, `exporter_gguf`, `nom_public`, `fiche_gguf`, `preparer_publication_gguf`
- **[ollama_local/serveur.py](ollama_local/serveur.py)** Lance le binaire Ollama modifié et son moteur Syncro sur un socket privé.
  - `lancer_ollama_local`
- **[optimiseurs.py](optimiseurs.py)** Choix de l’optimiseur par étage.
  - `checkpoint_sft`, `lr_couture`, `recommander_lr`, `adamw`, `deplacer_moments`, `migrer_modules`, `migrer_etat`, `modules_residents`, `type_optim`, `verifier_optim`, `LionCompact`, `Hybride`, `optimiser`
- **[outils_chat.py](outils_chat.py)** OpenAI Chat Completions function calls. Only the client executes tools.
  - `Fonction`, `Outil`, `Invocation`, `Appel`, `compact`, `verifier_refs`, `PlanOutils`, `historique`
- **[pertinence.py](pertinence.py)** FR dialogue v1. A response preference must flip with the context.
  - `preparer`, `mesurer`, `generer_controles`
- **[pilotage.py](pilotage.py)** Choix par opération et par forme, isolé pour chaque modèle.
  - `verifier_options`, `installer`, `chrono`, `Pilote`, `ajuster_tampon`, `MesureKernels`, `CommandeKernels`
- **[preparer_sft_propre.py](preparer_sft_propre.py)** Prépare un corpus SFT de développement en français.
  - `propre`, `est_valide`
- **[profils.py](profils.py)** Profils préconfigurés et pense-bête pour l'interface Syncro.
- **[progression_int4.py](progression_int4.py)** Extension progressive. Chaque séquence est découpée après tokenisation.
  - `memoire`, `etage_segment`, `flux_tokens`, `sonde`, `entrainer`
- **[projection_int4.py](projection_int4.py)** Kernels optionnels. Importés uniquement à la demande sur CUDA.
  - `repli_compilation`, `ouvrir`, `projeter`
- **[publication_corpus.py](publication_corpus.py)** Bibliothèque locale, audit indicatif et diffusion volontaire d’exports de la Fabrique.
  - `Selection`, `Preparation`, `Depot`, `Importation`, `Envoi`, `identifiant`, `dossier_export`, `lire_json`, `catalogue`, `signature`, `etat`, `licence`, `annotations`, `auditer`, `lire_texte`, `empreinte_fichier`, `fiche`, `preparer`, `resume`, `verifier_depot`, `paquet_local`, `correspond`, `envoyer`, `reconstituer`, `recuperer`, `installer`
- **[publication_modele.py](publication_modele.py)** Publication d'un paquet d'inférence produit par le Studio.
  - `PublicationModele`, `publier_modele`
- **[publication_space.py](publication_space.py)** Generate a Gradio Space from a public Synchro BF16 repository.
  - `OptionsSpace`, `verifier_predictions`, `preparer_space`, `publier_space`
- **[recits_synthetiques.py](recits_synthetiques.py)** Des scènes contrastées. Les deux versions sont séparées avant le mélange.
  - `scenes`, `construire`
- **[relay.py](relay.py)** Synchro Relay · rotations synchronisées sur une base paginée commune.
  - `lire`, `enregistrer`, `appareils`, `empreinte_locale`, `plan`, `ouvrir`, `remplacer`, `consolider`, `corpus_tour`, `entrainer_locaux`, `piloter`
- **[sauvegarde.py](sauvegarde.py)** Sauvegarde atomique, reprise de checkpoints et préparation du corpus.
  - `charger_token_reprise`, `greffe_vision`, `etat_rope`, `charger_poids`, `metadata_finetune`, `extraire_etage0`, `profil_extension_etages`, `charger_extension_etages`, `charger_reprise`, `tenseurs_etat`, `ecrire_checkpoint`, `Sauvegardes`, `sauver_run`, `chemin_checkpoint`, `lire_manifest`, `metadata`, `ecrire_atomique`, `poids_etage`, `lire_eclat`, `etat_eclate`, `assembler`, `sauver_eclate`, `recette_run`, `metriques`
- **[sonde_guide.py](sonde_guide.py)** Essai isolé de la configuration proposée. Ne lit ni corpus ni optimiseur sauvegardé.
  - `essai`
- **[sondes_domaines.py](sondes_domaines.py)** Contrastes fixes pour le banc d’essai, séparés du flux d’entraînement.
  - `contrastes`, `mesurer`
- **[sondes_progressives.py](sondes_progressives.py)** Parcours français v1. Un succès exige les deux variantes de chaque paire.
  - `questions`
- **[sondes_recits.py](sondes_recits.py)** Contrastes hors des canevas de fabrication du corpus.
  - `questions`, `mesurer`
- **[studio.py](studio.py)** API locale de Syncro Studio.
  - `presets_socles`, `presets_comparaison_etages`, `presets_pyramidaux`, `dernier_corpus_sft`, `EnvoiAnnule`, `chemin_eclat`, `CalibrageLR`, `ParcoursInt4`, `AjoutInt4`, `ConstructionInt4`, `OptionsCollectif`, `CalibrationCollectif`, `SortieCollective`, `AtelierCorpus`, `ModeKernels`, `RepriseDirecte`, `Entrainement`, `recette_int4`, `plan_continuation`, `controleur_integre`, `controleur_checkpoint`, `Calibration`, `Generation`, `AuditQualite`, `MesureCorpusSFT`, `chemin_audit`, `lire_audit`, `vram_audit`, `cible_auxiliaire`, `cartes_triton`, `ressources`, `IdentiteModele`, `chemin_identite`, `identite_modele`, `historique_chinchilla`, `recette_checkpoint`, `decrire`, `verifier_export`, `creer_studio`, `lancer_studio`, `creer_relais_collab`
- **[suivi_collectif.py](suivi_collectif.py)** Mesures auxiliaires sur un instantané immuable du checkpoint publié.
  - `historique`, `consulter`, `mesurer`, `suivre`, `initialiser`, `limite`, `echeance`, `figer`, `lancer_cpu`, `publier_checkpoint`, `terminer`, `courbes_dossier`, `travail`
- **[suivi_fabrique.py](suivi_fabrique.py)** Compteurs de la Fabrique, indépendants du tokenizer de Qwen.
  - `Mesures`
- **[taux_pages.py](taux_pages.py)** Calendrier en pas globaux pour AdamW et Lion paginé.
  - `options`, `Calendrier`, `appliquer`, `separer`, `etat`
- **[transport_etages.py](transport_etages.py)** Transport HTTP asynchrone (chevauchement calcul / réseau) et assemblage des étages.
  - `encoder`, `decoder`, `ouvrir_reponse`, `appeler`, `telecharger_eclat`, `poids_legacy`, `optim_legacy`, `PipelineDistant`
- **[ui_utils.py](ui_utils.py)** Utilitaires graphiques et surveillance système pour l'interface Gradio.
  - `axes_sombres`, `figure_live`, `figure_experts`, `ressources`, `cartes`, `cartes_workers`, `journal_lisible`
- **[validation.py](validation.py)** Fonctions de perte, métriques et évaluation sur N étages.
  - `entropie`, `supervision`, `entropie_supervisee`, `synchroniser`, `observer_charge`, `compter_routes`, `pourcentages_charges`, `valider`, `valider_phase`, `bilan_validation`, `valider_distant`
- **[vision.py](vision.py)** Extraction des patchs SigLIP et préparation du marqueur image.
  - `projecteur`, `charger_encodeur`, `extraire_patchs`, `preparer_prompt_image`
- **[windows_studio.py](windows_studio.py)** Install and start Studio on Windows without Bash or PowerShell scripts.
  - `main`
- **[worker.py](worker.py)** Worker HTTP d'un étage Syncro, avec loss locale et relais optionnel.
  - `Worker`, `main`
