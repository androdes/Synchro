# Synchro

**Permettre à chacun de créer son intelligence artificielle et à plusieurs de construire ensemble celle qu’aucun ne pourrait construire seul.**

Tu choisis les textes, tu gardes les poids du modèle et tu décides avec qui partager le travail.

[Essayer la démo femto](https://huggingface.co/spaces/Androde/synchro)

[English](README.md) · Français

Dans **Synchro Studio**, tu peux commencer sur ton ordinateur avec des textes que tu connais. Entraîne un premier étage, donne-lui une phrase à poursuivre, puis ajoute un étage et compare les deux réponses.

Avec **Synchro Relay**, plusieurs personnes peuvent partir de la même sauvegarde et entraîner chacune un étage. Le coordinateur réunit les contributions et réajuste les étages ensemble. Au tour suivant, les rôles changent.

---

## Architecture

```
tokens → table partagée → E0 → E1 → E2 → E3 → E4 → E5 → E6
                           ↓    ↓    ↓    ↓    ↓    ↓    ↓
                          p₀   p₁   p₂   p₃   p₄   p₅   p₆  → prochain token
```

Chaque étage transforme les états cachés du précédent et prédit le token suivant
avec sa propre normalisation et une projection liée à la table d'embeddings. Les
experts INT4 sont paginés hors du GPU et transférés par tranches, avec mise à jour
Lion. Le contrôleur de sortie combine les distributions de tous les étages.

---

## Installation

### Windows 10 et 11 · x64 natif

1. Installe [Python 3.12 pour Windows](https://www.python.org/downloads/windows/) avec le lanceur Python. La version 3.11 convient aussi.
2. Choisis **Code → Download ZIP**, décompresse dans un dossier court et accessible en écriture comme `C:\Synchro`, puis double-clique sur **Synchro.cmd**.
3. Laisse la console ouverte. Le Studio s’ouvre dans le navigateur dès qu’il est prêt. Réutilise le même fichier au prochain démarrage.

Le premier lancement installe les dépendances dans un environnement local. Le lanceur choisit CUDA 12.6 si `nvidia-smi` est présent, sinon le CPU. Dans PowerShell, force le CPU avec `.\Synchro.cmd --device cpu` ou passe au GPU avec `.\Synchro.cmd --device cuda` après mise à jour des pilotes NVIDIA. Le choix reste enregistré. Utilise `--update` pour réinstaller les dépendances et `--port 7865` si le port est occupé.

Demande un **arrêt propre** dans le Studio et attends la sauvegarde avant de fermer la console. Dans les exemples de commandes, utilise `.\venv\Scripts\python.exe`. Les tests Windows automatisés utilisent le CPU. Les performances NVIDIA, les kernels Triton facultatifs et les moteurs externes demandent des vérifications séparées.

### Linux

Télécharge et décompresse le dépôt, puis ouvre un terminal à sa racine.

```bash
bash install.sh
```

Le script vérifie Python 3.11+, crée l'environnement virtuel, installe PyTorch
(CUDA ou CPU selon votre matériel), installe les dépendances et lance le Studio
sur [http://127.0.0.1:7861](http://127.0.0.1:7861).

### Dépendances optionnelles

| Besoin | Commande |
|--------|----------|
| Inférence image + texte | `pip install -r requirements-vision.txt` |
| Optimiseur 8 bits | `pip install bitsandbytes` (installé automatiquement avec CUDA) |
| Export GGUF natif | Compilation C++ incluse dans `ollama_local/` |

---

## Premier essai en 2 minutes

1. Lancez le Studio :

   ```bash
   bash install.sh
   ```

   ou si l'environnement est déjà installé :

   ```bash
   venv/bin/python app.py studio
   ```

2. Ouvrez [http://127.0.0.1:7861](http://127.0.0.1:7861) dans votre navigateur.

3. Dans le panneau **Architecture**, sélectionnez le profil
   `1. Test rapide (2M · vérification technique)`.
   Ce profil entraîne un petit modèle pyramidal pendant quelques milliers de pas
   sans aucun fichier privé ni corpus externe.

4. Cliquez sur **Lancer l'entraînement**. Le cockpit estime la mémoire et le
   disque avant de démarrer. La télémétrie affiche la perte, le débit et la VRAM
   en direct.

5. Une fois l'entraînement terminé ou interrompu, ouvrez le **Banc d'essai**
   pour générer du texte avec le checkpoint produit.

Le test rapide utilise un corpus public Hugging Face et un budget de 2 millions
de tokens. Il permet de vérifier que votre installation fonctionne
correctement avant de lancer un entraînement plus long.

---

## Ton modèle garde-t-il le fil ?

Dans le **Banc d’essai**, lance le parcours français. Un détail change et la bonne réponse s’inverse. Observe les erreurs corrigées ou introduites par les étages et les arbitres. **Évaluation** compare les résultats complets sur cinq axes. **Télémétrie** peut suivre les sauvegardes tous les 500 ou 2 000 pas tant que le Studio est ouvert. L’historique reste dans le navigateur. Teste aussi la génération libre. En cas de répétition, rejoue la question sans historique avec la même graine.

## Retrouver ou partager un corpus

Dans la Fabrique, choisis une version enregistrée et vérifie les nombres de documents d’entraînement et de validation. Tu peux aussi importer un corpus Parquet Synchro avec son identifiant Hugging Face.

Pour partager une copie, examine les licences des sources, ajoute les crédits et relis la fiche anglaise. L’audit distingue les sources compatibles, sous conditions, incertaines et incompatibles. Seules les deux premières catégories permettent de partager les textes après vérification. Vérifie les droits de redistribution des textes eux-mêmes. L’envoi nécessite un jeton en écriture et crée un dépôt privé. La mise en public est facultative. Après une coupure, reprends la même version préparée et le même dépôt.

**Partager une recette sans les textes.** Choisis **Recette reproductible** pour partager références, empreintes exactes, scores et ordre des partitions. Vérifie que tu peux diffuser ces références. Dans **Mes corpus**, le lecteur saisit le dépôt et active la reconstruction. Prévoir un accès aux sources, du débit réseau et de l’espace temporaire. Si une source a changé ou si la limite de lecture est trop basse, Synchro refuse l’import incomplet.

## Crée ton assistant de code

Dans le **Banc d’essai**, sélectionne un checkpoint standard et ouvre **Connecter un assistant de code**. Choisis **Compatible OpenAI**, puis intègre le JSON à ta [configuration OpenCode](https://opencode.ai/docs/providers/). Garde le Studio ouvert. Colle une fonction et demande un test qui révèle un cas limite.

Le texte est activé par défaut. Pour tester les appels de fonctions, coche l’option OpenCode avant de copier la configuration. L’API Chat Completions standard vérifie le nom et les arguments JSON d’une fonction par tour. L’agent exécute la demande. Exige une confirmation et limite ses permissions. La réussite dépend du modèle et de son contexte. Les checkpoints INT4 paginés restent accessibles dans le banc d’essai. [Claude Code](https://code.claude.com/docs/en/llm-gateway) ne prend pas officiellement en charge les modèles tiers.

## Utilisation en ligne de commande

```bash
# Entraîner un modèle par étages
venv/bin/python app.py entrainer --data corpus --train-tokenizer --out essais/mon-run \
  --width 256 --layers 4 --etages 2 --experts 8 --top-k 2 --steps 1000

# Générer du texte
venv/bin/python app.py generer "Le matin" --out essais/mon-run

# Chat interactif
venv/bin/python app.py chat --run essais/mon-run

# Serveur API compatible OpenAI
venv/bin/python app.py serve --run essais/mon-run
```

---

## Fonctionnalités principales

- **Entraînement par étages** — chaque étage apprend indépendamment avec sa perte
  locale, sans rétropropagation complète dans la chaîne.
- **Pagination INT4** — les experts MoE sont quantifiés sur 4 bits, stockés hors
  GPU et transférés par tranches avec un cache LRU configurable.
- **Distribué** — un maître orchestre jusqu'à N workers distants, chacun avec son
  étage. Communication par HTTP avec token optionnel.
- **MoE** — routeur par token, experts partagés, top-k configurable par étage.
- **Contrôleur de sortie** — décide si le calcul peut s’arrêter à un étage intermédiaire.
- **Arbitre** — combine les prédictions déjà calculées, par vote ou attention contextuelle.
- **Fine-tuning SFT** — masqué sur le contenu Assistant, compatible checkpoint paginé.
- **Export Hugging Face** — poids safetensors BF16, tokenizer et config.
- **GGUF natif** — export Q8_0 pour l’Ollama adapté inclus dans le dépôt
  (ollama-syncro), et non l’Ollama officiel standard.
- **API OpenAI** — chat completions avec streaming SSE et NDJSON.
- **Extension de contexte & inférence locale** — entraîne vite sur des textes courts,
  puis élargis la mémoire de conversation (4k → 8k+) sans repartir de zéro ; le modèle
  construit peut aussi tourner directement sur ta machine via la pagination en lecture
  (RAM / NVMe). Le panneau « Comprendre l'architecture Synchro » du Studio schématise
  ce parcours.

---

## Collaborer avec un autre ordinateur

Dans **Collaborer**, choisis **Créer un projet**. Un nom suffit. Ouvre **Gérer** pour proposer du travail. Tu peux commencer par le corpus et rattacher ensuite une base paginée INT4 stable. Ce rattachement est définitif. Pour répartir 10 000 lignes, indique un début à 0 et quatre lots. Chacun pourra réserver 2 500 lignes. Pour partager le modèle, publie un lot par étage de la base.

**Synchro Hub** recherche les annonces publiques sur GitHub à ta demande. Après avoir créé un lot, prépare une annonce dans un dépôt où les issues sont activées. Relis le nom et le résumé avant de confirmer sur GitHub. Retire les chemins, liens privés et secrets. Actualise ou ferme manuellement l’annonce. Vérifie l’identité des participants avant de partager un accès.

**Connexion privée** — Sur le coordinateur, lance `venv/bin/python app.py collab-relais --port 7862`. Ne partage jamais le port 7861 du Studio. Depuis une autre machine autorisée, ouvre un tunnel avec `ssh -N -L 7862:127.0.0.1:7862 utilisateur@hote`. Dans ton Studio local, saisis `http://127.0.0.1:7862` et le jeton reçu en privé.

**Donner du temps de calcul** — Vérifie chaque kit, ajoute-le à la file et lance explicitement le calcul et l’envoi. Garde l’onglet ouvert. L’arrêt attend la fin du lot en cours. Une erreur suspend la file. Après un redémarrage du serveur, vérifie les résultats et les réservations avant de relancer. Le navigateur met les kits en mémoire tampon, les retours réseau sont limités à 1,6 Go. Prévois un échange de fichiers pour les gros volumes. Un kit d’évaluation peut contenir tout le dossier du checkpoint. Prépare une copie dédiée et contrôle son contenu.

**Projets accessibles** réunit les projets locaux et les invitations ouvertes dans cet onglet. Aucun projet n’est publié sur Internet. Pour rejoindre un autre Studio, utilise **Rejoindre par invitation** avec l’adresse du relais et le jeton via un tunnel privé. Choisis un lot libre et indique ton pseudo. **Réserver** bloque le lot pour six heures sans lancer de calcul. Dans **Ma participation**, récupère le kit ou libère le lot. La clé personnelle survit au rechargement de la page. Fermer l’onglet peut la faire perdre. Libère le lot avant de fermer si tu ne comptes pas le traiter.

Les ordinateurs doivent utiliser une version compatible de Synchro. Pour un projet INT4 créé avec l’ancienne empreinte partielle, recrée le projet depuis la base intacte et redistribue les kits. Les poids existants restent utilisables.

| Lot | À fournir | Résultat |
|---|---|---|
| Étage INT4 | Numéro d’étage, pas, batch, graine de la base et archive contenant un dossier avec `train.txt` et `validation.txt` | Branche vérifiée et prête à fusionner avec les autres étages de la même base. La couture reste une passe distincte. |
| Fabrique | Projet créé depuis la recette ou projet existant, recette dans le même ordre, seuil et plages par source | Annotations du lot. Le coordinateur réunit les textes et réexporte le corpus. |
| Évaluation | Profil, graines distinctes et checkpoint, par défaut la base | Rapport CPU par domaine avec scores et exemples, intégré au bilan du projet. |

Pour le corpus INT4, joins l’archive au kit ou transmets-la séparément avec son SHA-256. Dans ce dernier cas, indique le chemin du fichier reçu sur la machine du contributeur. L’empreinte porte sur l’archive entière. Une nouvelle compression change généralement cette empreinte.

Pour la Fabrique, `{"0":[100,200]}` ignore les 100 premières lignes de la première source et traite les 100 suivantes. Les doublons et les lignes vides comptent dans la plage. La reprise conserve les plages reçues en avance sans sauter les lignes manquantes. La réservation empêche les chevauchements dans ce projet collaboratif. Une collecte indépendante n’en connaît pas les réservations. Utilise des révisions de sources stables et conserve le même ordre de lecture.

Ne partage que des kits de confiance et vérifie les droits sur les données. Les empreintes détectent un changement de contenu sans authentifier l’auteur. Un kit peut inclure les poids et des textes. Le Studio écoute localement. Pour travailler hors de cette machine, privilégie le transfert de fichiers ou un tunnel privé. Importe le kit, lance le calcul et attends que le bouton d’envoi soit disponible. Un kit importé manuellement produit une archive à rendre au coordinateur.

## Documentation technique

| Document | Contenu |
|----------|---------|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Architecture du moteur, dimensions et gradients |
| [docs/genesis/protocole.md](docs/genesis/protocole.md) | Protocole reproductible du premier 7B |
| [MODEL_CARD.md](MODEL_CARD.md) | Fiche de modèle avec manifeste et mesures |
| [CAPABILITIES.md](CAPABILITIES.md) | Catalogue automatique des capacités |

Pour régénérer le catalogue des capacités :

```bash
python3 tools/capabilities.py
python3 tools/capabilities.py --check
```

Pendant le développement, `python3 tools/capabilities.py --watch` régénère le fichier à chaque modification des sources surveillées. Arrête la surveillance avec Ctrl+C. Le test `test_capabilities` signale un catalogue périmé sans le modifier.

---

## Structure du dépôt

```
Syncro/
├── app.py                  # Point d'entrée CLI et Studio
├── studio.py               # Serveur web FastAPI
├── studio_web/             # Frontend HTML/CSS/JS
├── modele.py               # Définition du modèle PyTorch
├── entrainement.py         # Boucle d'entraînement
├── hierarchie.py           # Moteur de pagination INT4
├── worker.py               # Processus worker distant
├── tools/                  # Outils de génération (catalogue)
├── docs/                   # Documentation technique
├── ollama_local/           # Runner Ollama adapté ollama-syncro (GGUF natif)
├── requirements.txt        # Dépendances Python
└── install.sh              # Installation automatique
```

---

## Prérequis

| Composant | Minimum |
|-----------|---------|
| Python | 3.11+ |
| GPU | NVIDIA ou CPU pour les tests ; la pagination INT4 s’adapte à la mémoire disponible |
| RAM | 16 Go recommandés |
| Disque | 20 Go pour l'environnement et les essais |

---

## Licence

Ce projet est fourni à des fins de recherche. Consultez les fichiers sources
pour les détails de licence.

### Le modèle suit-il la conversation ?

Dans **Données**, sélectionne un corpus SFT local prêt ou prépare un nouveau corpus. Pendant une adaptation masquée locale sur tous les étages sans déchargement, **Télémétrie → Pertinence conversationnelle** indique si le dernier étage change de réponse quand la question change. Lis aussi les quatre réponses courtes générées à chaque validation. La perte peut baisser alors que le modèle reste hors sujet. Seul le BPB de validation décide de l’arrêt anticipé.
