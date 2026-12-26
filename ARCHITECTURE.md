# Architecture de Synchro

[Catalogue des interfaces](CAPABILITIES.md) · [Fiche de checkpoint](MODEL_CARD.md) · [Architecture figée de Genesis](docs/genesis/architecture.md)

## Du texte au prochain token

```text
Sources locales ou Hugging Face → sélection → partition train / validation
         → tokenizer → fenêtres du lot → table de vocabulaire
                                            ↓
                                 E0 → E1 → … → dernier étage
                                  ↓    ↓             ↓
                                 p0   p1            pN
                                  └────┴─────────────┘
                                 sortie choisie ou vote → token
```

Un étage regroupe plusieurs blocs. À chaque position, le bloc combine l’attention causale et une transformation dense ou MoE. Dans le MoE, le routeur choisit les spécialistes de **cette couche** pour **ce token**. L’expert partagé intervient si configuré. Le Top-K fixe le nombre de spécialistes sollicités. La tranche INT4 règle combien sont traités ensemble. Changer la tranche ne change pas le Top-K.

Les flèches horizontales transportent des états cachés. La table de vocabulaire sert aussi à projeter les états normalisés de chaque sortie vers les logits. Le contexte direct et la mémoire des conclusions sont des chemins supplémentaires selon la configuration. Lire [Modele](modele.py), [collectif.py](collectif.py) et [la gestion des sorties](controleur_sortie.py).

## Où se décide le comportement

| Question | Première source | Vérification |
|---|---|---|
| Qu’a choisi l’utilisateur ? | [Studio](studio_web/index.html), [formulaire et simulateur](studio_web/studio.js) | Comparer le profil appliqué au corps de requête et à la commande effective. |
| Qu’accepte le serveur ? | [Studio Python](studio.py), [CLI](app.py) | Lire les contrôles croisés après la validation de chaque champ. |
| Quels textes entrent dans le lot ? | [Fabrique](fabrique.py), [moteurs](moteurs_fabrique.py), [délégation](delegation.py) | Vérifier les sources, seuils, positions et empreintes. Un décalage entre machines ne garantit pas des plages disjointes. |
| Où est appliquée la perte ? | [Données](donnees.py), [atelier](atelier_corpus.py), [flux](flux_donnees.py) | En SFT masqué, contrôler les cibles Assistant et EOS. Pour le packing, distinguer positions disponibles et tokens supervisés. |
| Pourquoi ce débit ? | [Optimiseurs](optimiseurs.py), [kernels](kernels_cuda.py), [Lion](lion_triton.py), [efficacité](efficacite.py) | Comparer calcul, attente des lots, transferts et sauvegardes. Vérifier le chemin réellement exécuté. |
| Que sait faire ce modèle ? | [Évaluation](evaluation.py), [récit](sondes_recits.py), [domaines](sondes_domaines.py) | Examiner les scores sur données tenues à part et les exemples d’échec. |

## Deux chemins d’entraînement

Le moteur [standard](entrainement.py) accepte notamment les architectures denses et MoE. Le [moteur paginé](hierarchie.py) stocke les spécialistes et leur état Lion en INT4, en RAM ou sur disque. Les poids communs suivent un autre chemin. [Le cache](experts_pages.py) et le préchargement amortissent les transferts. Les activations, l’attention et les poids communs continuent de consommer de la VRAM.

| Réglage | Effet | Limite à vérifier |
|---|---|---|
| Profondeur 1 | Apprentissage local avec frontière de gradient entre étages | La dernière perte ne corrige pas directement les étages précédents. |
| Profondeur N supérieure à 1 | Gradient partagé par groupes de N étages | Examiner les frontières et la mémoire de chaque groupe dans [gradients.py](gradients.py). |
| Profondeur 0 | Gradient global | En INT4, [gradient_pagine.py](gradient_pagine.py) choisit ou applique le placement. Le recalcul et les transferts coûtent du temps. |
| Croissance INT4 | [Ajouter un étage](construction_int4.py), geler le préfixe puis consolider | Une consolidation automatique peut être omise faute de mémoire. Vérifier le journal. |
| Branches INT4 | [Fusion et couture](fusion_int4.py) depuis une base commune | Contrôler les signatures et réaligner après assemblage. Les workers réseau classiques suivent un autre protocole. |
| SFT paginé | Corpus conversationnel local masqué | Incompatible avec streaming, atelier de packing et parcours segmenté dans ce chemin. |
| Vision ou workers réseau | [Projecteur](vision.py), [workers](worker.py) et [transport](transport_etages.py) | Le moteur paginé local rejette ces options ainsi que l’offload classique et la compilation. |
| Contexte long | [RoPE, fenêtres et KV](contexte_long.py), [progression INT4](progression_int4.py) | Une cible de 1 048 576 positions ne prouve pas le rappel à cette distance. Mesurer par palier. |

## Collaboration par lots

[Le coordinateur](collaboratif.py) conserve les réservations dans SQLite. Le catalogue associe les projets locaux aux invitations de la session du navigateur. Un projet peut démarrer sans poids. Les lots de corpus restent indépendants de la base INT4 rattachée ultérieurement. La publication refuse les plages qui se chevauchent sur une même source et les doublons d’étage. Une clé individuelle protège la réservation du Studio en complément du jeton de projet. La remise vérifie de nouveau le détenteur dans une transaction après validation de l’archive. [Le Studio](studio.py) importe chaque kit dans un espace distinct et suit [le travail local](execution_collab.py) via les jobs. L’interface [Collaborer](studio_web/collab.js) attend un résultat terminé avant de permettre l’envoi.

- **INT4** — la même fonction de [fusion_int4.py](fusion_int4.py) identifie le manifeste et les pages actives sur les deux machines. Le contributeur vérifie le SHA-256 du corpus, entraîne l’étage attribué et renvoie le manifeste, la table de vocabulaire et la page de cet étage. La fusion vérifie le vocabulaire avant réassemblage.
- **Fabrique** — les intervalles sont définis par des offsets à partir de zéro, fin exclue. Les rangs SQLite commencent à un. Le curseur atteint la borne finale même si les dernières lignes sont déjà connues. [La fusion](delegation.py) avance seulement sur les intervalles contigus.
- **Évaluation** — [l’audit](audit_qualite.py) diffuse la progression puis un objet JSON. Le travail local crée le rapport du lot une fois le processus terminé avec succès.

## Reprise, inférence et diffusion

Le [checkpoint standard](sauvegarde.py) peut être un fichier de poids avec métadonnées ou un manifeste avec éclats. En paginé, conserver le dossier et les pages correspondant à la génération publiée dans `hierarchie.json`. Éviter les copies pendant une rotation. Distinguer poursuite avec état d’optimisation et initialisation d’une nouvelle expérience à partir de poids.

Pour comparer les sorties, commencer par tous les étages sur les mêmes exemples. Le contrôleur estime l’accord avec la dernière sortie et peut économiser du calcul. Le vote et [l’arbitre continu](arbitre_continu.py) combinent plusieurs prédictions déjà calculées. Mesurer le taux de sortie, le débit et la qualité séparément.

- [Inférence INT4](inference_pages.py) et [serveur](api_inference.py) exposent les chemins natifs. Les routes de compatibilité client ne garantissent pas la portabilité des poids.
- [Export Hugging Face](export_hf.py) et [modèle exporté](modeling_syncro.py) définissent la configuration publique et la fiche produite pour un export.
- [GGUF](ollama_local/gguf_syncro.py) vérifie notamment le profil standard des étages, le texte seul, l’attention et l’absence de porte de contexte apprise. Les formats F32 et Q8_0 ciblent le runner adapté [ollama-syncro](ollama_local/serveur.py). Vérifier la compatibilité avant tout engagement de diffusion.

### Découverte et calcul volontaire

[Synchro Hub](studio_web/hub.js) utilise une issue publique marquée `synchro-hub-v1`. Le navigateur recherche les annonces sur demande. Le brouillon contient l’identifiant public, le nom, le résumé saisi et trois compteurs. Le coordinateur confirme sur GitHub. Les disponibilités réelles sont celles du relais privé `collab-relais` sur le port 7862. Le port du Studio donne accès à la gestion locale et doit rester privé.

Le relais restreint les routes au catalogue authentifié, à la réservation et au cycle de remise. Le jeton de projet donne accès aux lots. La clé personnelle protège les actions sur une réservation. Les empreintes des fichiers vérifient l’intégrité des nouveaux kits. Elles ne prouvent ni l’identité ni la qualité. Les anciens kits peuvent être dépourvus de ces empreintes. Utiliser des participants de confiance. La file approuvée reste dans la session de l’onglet et les jobs dans le processus du Studio. Le navigateur doit rester ouvert pour renouveler la réservation active et envoyer les résultats. Les lots en attente peuvent expirer.

### Fonctions proposées aux agents

[Le protocole de fonctions](outils_chat.py) complète la route standard `/v1/chat/completions`. Le modèle propose un appel unique balisé, validé par schéma avant émission, y compris en flux. Le client choisit de l’exécuter et renvoie le résultat associé à son identifiant. Le Studio ne lance aucune commande pour cet appel. Le modèle doit maîtriser le format et disposer du contexte nécessaire aux schémas. Le moteur paginé garde son parcours de génération distinct.

### Grands corpus locaux

En pré-entraînement texte, un dossier de 256 Mio ou plus passe automatiquement par l’atelier en flux, avec remplissage des fenêtres si aucun réglage explicite n’est fourni. Le lecteur sépare les documents sur une ligne vide, conserve les fins de ligne normalisées et calcule l’empreinte par blocs. Le parcours standard et le parcours paginé partagent ce lecteur. Le SFT en mémoire et les gros fichiers individuels demandent un découpage préalable. Pour reprendre une collecte, le Studio peut relire les réglages de la base d’annotations en lecture seule. La restauration ne modifie ni les données ni les identifiants de connexion.

À la reprise, le Studio conserve le dossier choisi explicitement dans la Fabrique ou saisi dans les données. Dans cet onglet, la sélection remplace les formulaires de sources par un récapitulatif jusqu’au clic sur « Changer de source ». Les sources Hugging Face et les mélanges par étage de la recette précédente sont alors écartés. Le contrôle final refuse une source divergente avant l’envoi à l’API.

## Continuer une sauvegarde dans le Studio

L’accueil propose la dernière sauvegarde et la télémétrie suit la source des courbes. La reprise directe relit le catalogue côté serveur, vérifie le pas durable et la cible, puis demande uniquement la différence. Les valeurs du formulaire courant sont ignorées. La reprise modifiable recharge les données du checkpoint à la place du dossier précédemment sélectionné. Les réglages de la machine restent modifiables.

Le chemin standard recharge le checkpoint et son optimiseur avec `--resume`. Le moteur INT4 conserve la recette dans `hierarchie.json` et utilise `--reprendre-pages` dans le même dossier avec le curseur enregistré. Un étage déjà ajouté ne doit jamais être ajouté de nouveau. La consolidation est limitée aux pas restants. Un ancien manifeste peut utiliser un fichier local facultatif `.reprise-studio.json` si son architecture et sa source correspondent. Les cibles inconnues ou atteintes, parcours segmentés, cycles, expériences figées, branches, fusions et entraînements répartis exigent un examen manuel. La reprise suppose le même corpus et ne promet pas une exécution bit à bit identique.

## Fabrique et diffusion des corpus

Le sélecteur de filtrage est indépendant de l’entraînement. Au démarrage, le Studio traduit le choix automatique en cible auxiliaire si un entraînement est actif, sinon il autorise deux GPU au maximum pour le classement et un pour la similarité. Une cible explicite limite les encodeurs à cette carte avec repli CPU, sans changer l’identité du corpus. Les règles restent sur CPU. Les périphériques réels figurent dans le suivi. Le démarrage ultérieur d’un entraînement ne déplace pas les encodeurs déjà chargés.

La bibliothèque locale de `publication_corpus.py` recense les exports terminés. Les nouveaux exports indiquent la longueur UTF-8 de chaque document. Pour les anciens, la lecture rapproche les paragraphes des empreintes des annotations. Une incohérence bloque la préparation, sans modifier le corpus local.

À la demande, l’audit consulte les fiches publiques des dépôts sources. La révision observée est celle de l’audit et peut différer de la collecte. Une licence reconnue autorise seulement l’examen manuel. L’utilisateur vérifie les droits sur les textes et renseigne les crédits. La détection de données sensibles reste heuristique.

La préparation écrit une copie Parquet compressée par partition et une fiche anglaise. Prévoir de la place supplémentaire sur disque. Seuls ces fichiers partent vers un nouveau dépôt privé après confirmation. La reprise compare les empreintes des fichiers. Le passage en public est explicite et intervient après vérification. L’import lit une révision figée, sans exécuter de script distant. Il sert à l’entraînement local et ne reconstitue pas les annotations originales.

La préparation accepte `mode=physical` par défaut ou `recipe`. Le serveur recalcule les conditions d’éligibilité à partir de l’audit mémorisé. CC0 est classé compatible, les licences reconnues avec obligations sont sous conditions. Une interdiction explicite de redistribution est incompatible. Les informations ambiguës, multiples ou indisponibles restent incertaines. Aucun nom d’organisation ne décide du résultat.

En mode recette, chaque ligne Parquet remplace le texte par sa référence de lecture et son empreinte SHA-256 exacte. Le rang commence à 1 ou vaut 0 pour les anciens exports sans rang. La révision consultée lors de l’audit ne certifie pas la version collectée. La sélection matérialisée conserve le résultat du filtrage sans réexécuter le juge. Seuls les documents qui passent les contrôles de qualité et de confidentialité sont référencés.

À l’import, `reconstruire=true` autorise la lecture des flux d’origine avec `limite` lignes par configuration et champ (250 000 par défaut, un million au maximum). Un index SQLite temporaire sur disque réordonne les textes retrouvés. Toute empreinte exacte manquante bloque la création de l’export local. Les empreintes peuvent révéler l’appartenance d’un document au corpus.

## Évaluation progressive FR-1

`POST /api/competences` avec `serie=progression` évalue les 15 paires fixes de [sondes_progressives.py](sondes_progressives.py) sur la sauvegarde chargée, standard ou INT4 paginée. Le moteur additionne les log-probabilités des tokens de chaque suite à amorce égale. Il faut deux marges strictement positives pour gagner la paire. Les égalités échouent. Une variante hors contexte, inconnue ou non discriminable exclut la paire. La note par niveau utilise le dernier étage. Le vote statistique et le reclassement contextuel sont comparés séparément si disponibles et compatibles avec un passage sans réinjection.

Le Banc d’essai donne les détails. La télémétrie peut déclencher une mesure sur le dernier checkpoint observé, tous les 500 ou 2 000 pas au minimum pendant qu’un onglet Studio est ouvert. Suivi désactivé initialement. Une évaluation charge un modèle supplémentaire sur l’appareil auxiliaire ou le CPU, sans modifier l’optimiseur. Le navigateur conserve les 100 derniers bilans complets et le radar compare les notes du dernier étage d’un même protocole. Les poids ne sont pas archivés. Toute modification des questions ou du calcul impose une nouvelle version. Le classement de suites n’évalue ni la génération libre ni la robustesse sur des problèmes inédits.

### Profils SFT locaux

Le Studio détecte les dossiers privés `sft_*/` contenant `profil.json`, `train.txt` et `validation.txt`. Pour une base dense au format « avec », le profil indique le nom du dossier de base, son pas, le titre, le batch, les fenêtres et la graine (`base`, `pas_base`, `titre`, `batch`, `fenetres`, `seed`). La base doit être dans le catalogue au pas prévu et sans fichier meilleur.pt prioritaire. Le budget initial vise un passage, recalculé par le Studio avec le tokenizer de la base. L’adaptation globale démarre avec un optimiseur neuf.

Pour le SFT masqué local sur tous les étages hors exécution distribuée, vision, cycles et apprentissage ciblé, le premier relevé après mise à jour initialise le meilleur BPB. Trois relevés consécutifs sans baisse sur la même validation arrêtent la boucle. Le fichier meilleur.pt conserve les poids pour export et adaptation. Le dernier checkpoint complet reste disponible pour la reprise. Cette règle ne concerne ni le pré-entraînement ni le moteur paginé.

## Pertinence conversationnelle

Pour le SFT masqué local standard sur tous les étages, sans offload, le moteur exécute le protocole français `dialogue-fr-1` à chaque validation, y compris au départ. Il exclut les cycles, le pré-entraînement, la vision, les workers distants et l’apprentissage ciblé. Le dernier étage compare deux réponses inversées pour chaque paire de contextes. Une réussite exige deux préférences correctes selon la perte moyenne par token. Les paires non encodables ou non finies sont exclues et le dénominateur est affiché. Quatre générations gloutonnes de douze tokens au plus complètent la mesure. Seules ces questions fixes et les sorties correspondantes sont enregistrées dans l’historique `pertinence`. Le modèle revient à son mode antérieur. Ces calculs supplémentaires n’influencent ni les gradients ni la sélection du meilleur BPB.

Un profil local peut demander les meilleurs poids en indiquant `meilleur: true`, avec `pas_base` égal au pas du meilleur BPB dans le manifeste. Le champ facultatif `lr` définit le taux manuel de cette nouvelle adaptation.

## Télémétrie des pertes

Le moteur standard conserve les BPB de validation dans `pertes_etages`. Le moteur INT4 conserve les erreurs d’entraînement en nats par token dans ce champ historique. Les nouveaux relevés distinguent `entrainement_nats`, `perte_temoin` et `validation_bpb_etages`. En INT4, la moyenne de validation sur les cibles non masquées est multipliée par leur nombre et divisée par les octets du lot témoin et par ln(2). Le lecteur attribue les octets au prorata pour les fragments de documents. Le témoin porte sur un lot fixe, plus restreint que la validation standard. Comparer les modèles sur les mêmes données et le même découpage.

Le routage décrit les choix du dernier bloc MoE de chaque étage sur les cibles valides du témoin. Le graphique utilise une moyenne glissante causale. Les moyennes par tranche de 100 millions de tokens et la comparaison des deux dernières séries de dix validations utilisent les observations brutes. Le seuil de 1 % est indicatif et ne déclenche aucun arrêt.

### Publication des modèles

Le Studio distingue les exports locaux de `POST /api/hf/publier`. Cette route produit un paquet Safetensors BF16 standard ou GGUF Q8_0/F32 (y compris INT4 compatible). Le jeton du Studio crée un nouveau dépôt modèle privé. Seuls les fichiers d’inférence autorisés sont envoyés en un commit. Le serveur compare les empreintes et la révision avant toute ouverture publique, puis contrôle la visibilité sans jeton. En cas d’échec, un dépôt privé peut subsister. Aucun dépôt existant n’est écrasé.

### Démonstrations Gradio sur Spaces

Depuis le Studio local, `POST /api/hf/space/test` télécharge uniquement les poids Safetensors et le tokenizer d’une révision publique. Le serveur compare les tenseurs BF16 au checkpoint d’inférence sélectionné (meilleur état disponible en priorité), vérifie le tokenizer et compare les logits du dernier étage sur trois amorces en FP32 après arrondi BF16. Le contrôle porte sur le chargement et le calcul local. Il ne garantit ni la qualité du texte ni une égalité bit à bit entre CPU et GPU.

`POST /api/hf/space/publish` répète ces contrôles avant de publier le code Gradio, les modules du moteur et la configuration de la démo. Le Space charge la révision du modèle par identifiant, sans jeton embarqué. Il accepte les modèles texte à attention standard, denses ou MoE, jusqu’à 500 M de paramètres. La génération conserve les tours complets qui tiennent dans la fenêtre. La complétion ignore l’historique. Le déploiement ne choisit aucun matériel payant. Une mise à jour conserve la visibilité du Space et utilise la révision courante comme parent.

## Mémoire adaptative et décodage expérimental

Les options sont désactivées par défaut. Elles ne changent ni le format des
pages ni l’état de Lion. Le Studio expose les réglages de l’entraînement dans
les transferts INT4 et les réglages de génération dans le banc d’essai.

- En entraînement, `--cache-adaptatif` limite le cache au solde du budget
  VRAM de démarrage (90 %). L’Atelier peut déjà basculer de la RAM au volume
  de sauvegarde. Il ne déplace pas les fichiers vers un autre disque.
  `--cache-predictif` protège les tranches fréquentes parmi les huit plus
  anciennes. Les compteurs décroissent et ne survivent pas au changement de banque.
- `--ouverture-fusionnee` compare le dépliage Triton au dépliage PyTorch par
  taille de tranche. Il exige l’égalité FP32 et un gain supérieur à 5 %.
  Les projections et le backward restent PyTorch. Pour la génération CUDA à
  un token, les deux projections lisent directement les codes INT4. La calibration
  locale tolère moins de 2 % d’écart relatif et exige plus de 5 % de gain.
  Un token peut changer. Le premier appel inclut la compilation.
- En lecture seule, le placement automatique privilégie les poids compressés
  en VRAM si le cache peut tout contenir sous la limite de 50 % de VRAM libre.
  Sinon, copie en RAM sous 25 % de RAM libre, puis fichiers mappés (hors Windows).
  Le préchargement inter-couches tente un expert absent choisi au token précédent.
  La prédiction est indépendante du routage réel. Les durées de copie CUDA
  échantillonnent au plus 32 transferts asynchrones terminés par relevé.
  Elles ne représentent pas le temps bloqué du GPU.
- En attention complète, le cache KV grandit par puissances de deux.
  Le brouillon glouton E0 (1 à 4 tokens) réutilise ses états, puis les autres
  étages vérifient le bloc causal. Au premier désaccord, les vues KV sont
  tronquées. Température zéro, plusieurs étages, sans contrôleur, jury ou image.
  Les fenêtres longues conservent leurs pages existantes. Les différences
  numériques du calcul par bloc peuvent influer sur les quasi-égalités.
- Le choix automatique auxiliaire évite les cartes à partir de 90 % de charge
  connue et exige au moins 1 Gio libre. Choix explicite possible. Aucune
  addition des VRAM ni migration d’un travail déjà lancé.

Pour comparer sur un checkpoint INT4 immobile, lancer
`python banc_adaptatif.py DOSSIER --tokens 256` puis répéter avec 64.
Les huit essais alternent les configurations par groupes ABBA. Le débit exclut
le chargement et quatre tokens de chauffe. Comparer aussi la durée totale
et la suite obtenue. La mesure porte sur l’ensemble des options compatibles,
sans attribuer le gain à chaque mécanisme séparément.

### MoE paginé en BF16 ou INT4

Avec le stockage paginé en RAM ou sur disque, `--precision-experts bf16` conserve les spécialistes et leur moment Lion en BF16 sans quantification entière. Les poids communs suivent leur propre précision. INT4 reste le défaut à la création. Une reprise hérite du format enregistré et refuse une conversion implicite. Pour 128 paramètres avec leur moment, compter 512 octets en BF16 et 136 en INT4. La projection fusionnée INT4 est réservée à ce format.

En correction globale paginée, chaque étage produit ses activations puis quitte le GPU. Le retour recalcule les étages dans l’ordre inverse et propage le gradient final à travers leurs frontières. Les pages KV déjà lues servent de contexte détaché. La relecture ne fait avancer la position qu’une fois. Le gradient traverse les étages du segment courant uniquement. En génération, le chargement dynamique déplace aussi les blocs communs étage par étage. Le vocabulaire et les normes de sortie restent résidents.

Le parcours historique `--parcours-int4` accepte les deux formats jusqu’à 1 048 576 positions. La précision des anciennes pages KV est indépendante (0 conserve les tenseurs, 4 ou 8 quantifient). Les fenêtres locales et le nombre de pages relues limitent le passé directement accessible. Mesurer le rappel sur des documents inédits à plusieurs distances avant de conclure sur le contexte utile.

#### Mesures synthétiques sur RTX 3060 12 Go

Lancer `OMP_NUM_THREADS=2 python banc_precision.py` sur GPU 0. MoE de 59 351 072 paramètres, deux étages, quatre couches, huit experts, top-2, batch 1 × 256, stockage en RAM avec cache GPU de 64 Mio pour les experts. Débit médian sur cinq pas après deux pas de chauffe, pic alloué PyTorch du dernier pas.

| Experts | Global résident | Global paginé |
| --- | --- | --- |
| INT4 | 1 335,5 tok/s · 273,7 Mio | 1 075,0 tok/s · 182,9 Mio |
| BF16 | 1 081,2 tok/s · 284,6 Mio | 963,5 tok/s · 219,3 Mio |

`OMP_NUM_THREADS=2 python banc_contexte_pagine.py` vérifie séparément le franchissement de 1 048 576 positions sur deux petits étages de largeur 64 en 256 pas de 4 096 tokens. Les deux formats ont atteint la dernière position. Ce contrôle ne mesure ni le rappel à longue distance ni les performances du 7B.

### Synchro Relay

[Relay](relay.py) orchestre un projet dédié entre participants de confiance. Dans Collaborations, créer un projet avec une base MoE BF16 ou INT4 alignée et au moins deux étages existants. Les bases segmentées, les branches non assemblées et le SFT sont exclus. Le simulateur compte les positions maximales par tour, y compris les répétitions, et les octets bruts des pages de base par kit. Prévoir aussi le corpus, les retours, la fusion et les checkpoints successifs.

1. Indiquer un pseudo par machine. Pour le tour T à partir de 1, l’étage i revient au participant (i + 1 − T) modulo le nombre de participants. Chaque kit contient la même base et le même corpus. Une réservation nominative reste protégée par la clé du lot. Le pseudo est une convention entre invités, sans authentification de la machine.
2. Chaque participant entraîne son seul étage avec le batch commun et renvoie sa page et le vocabulaire pour contrôle. Une réservation libérée ou expirée peut être réaffectée pour ce tour. Les numéros de lot ne sont jamais réutilisés entre tours.
3. Quand tous les retours sont reçus, le coordinateur déclenche la fusion et la correction globale paginée sur son appareil. Les pas de branches parallèles sont distincts du compteur global. La fusion vérifiée est réutilisable en cas d’échec de la consolidation. Les contrôles de format et d’empreinte ne mesurent pas la qualité et ne garantissent pas la bienveillance des participants.
4. Le checkpoint consolidé rejoint le catalogue local. Évaluer sa qualité avant de confirmer le tour suivant. La rotation reprend cette nouvelle base. SQLite conserve l’historique des affectations et les empreintes. Garder les sorties et l’archive de corpus immuables.

Seule la machine du coordinateur dispose de la route de gestion Relay. Partager le relais dédié par tunnel privé. Tester localement avec `python -m unittest test_relay` pour deux participants simulés et les deux précisions.

### Programmes automatiques Relay

Le Studio propose maintenant trois modes dans le même parcours. Le nombre de tours (1 à 100) borne le programme. Une ancienne invitation sans champ `auto` garde son fonctionnement manuel. La confirmation entre tours décrite précédemment concerne ce mode historique.

- **Solo** utilise une file sur CPU ou sur le GPU choisi. Chaque tour décale le premier étage traité. Les branches partent de la même base gelée. Changer leur ordre ne fait pas circuler les corrections avant la consolidation.
- **Multi-GPU local** attribue une file à chaque carte sélectionnée, décale les affectations à chaque tour et attend toutes les files avant la passe globale sur la carte principale. Chaque carte doit pouvoir traiter le plus gros étage qui lui reviendra. Les VRAM ne s’additionnent pas.
- **Distribué** conserve les invitations, contrôles et réservations. Le pilote attend tous les retours, puis consolide sans intervention. Le participant peut autoriser depuis un premier kit vérifié les lots suivants du même projet et corpus, à budget borné. Garder son onglet ouvert. Cette autorisation de session disparaît au rechargement. Réserver ce mode aux participants de confiance.

En local, les processus lisent la même base et le même dossier de textes. Chaque branche écrit ses propres pages temporaires. Elles sont supprimées après publication de la consolidation. Une archive fournie est extraite pour la lecture. Le simulateur partage le calcul des pics par étage du moteur et inclut le cache de 256 Mio et les relais de gradient. Les positions et volumes réseau sont des estimations. Les transferts de retour, le corpus, les fichiers temporaires et la contention ne sont pas inclus dans le volume des bases envoyées.

Le pilote tourne dans le Studio coordinateur, indépendamment de la file des contributions. Une pause attend la fin des calculs actifs et conserve les lots terminés. Après un redémarrage, utiliser Reprendre dans la gestion du projet. Les calculs interrompus avant remise sont à refaire. Un verrou SQLite interdit deux pilotes simultanés sur le même projet. Les mesures par appareil sont celles des processus locaux. La vue distribuée suit les retours, sans estimation du débit des cartes distantes.

### Coudre les étages

Dans Modèle, « Coudre les étages » prépare une passe globale sur un checkpoint texte complet de deux étages ou plus, avant SFT. La télémétrie propose cette action après un ajout terminé. Le Studio crée un dossier distinct et propose environ 10 millions de positions (batch × contexte × pas), un taux de base de 0,00002 et environ dix validations. Ce sont des réglages de départ modifiables.

Le champ HTTP `couture` utilise `--resume --couture` en standard avec une validation initiale et un nouveau calendrier de taux. En MoE paginé BF16 ou INT4, `--base-construction --couture-int4` accepte une base complète ou fusionnée. Le placement automatique peut rejouer les étages lors du retour pour limiter la VRAM. La comparaison paginée ne reprend la dernière mesure de la base que si le lot témoin a la même empreinte. Sinon elle indique la première et la dernière mesure du nouveau run. Les branches isolées et le contexte segmenté restent exclus.

### Pilotage des kernels

Le Studio choisit le mode adaptatif sur GPU CUDA local compatible avec Triton (Ampere ou plus récent), sauf choix explicite. Le processus relit les demandes de `POST /api/kernels` entre deux paquets. Le pilote change sans modifier les poids, les moments ni la file de préchargement. Les modes spécialisés peuvent modifier les arrondis. Un changement de mode ne modifie pas une sauvegarde déjà écrite.

La télémétrie compare les médianes de débit de calcul sur 3 à 20 paquets de même taille, en écartant le premier après bascule. En reprise paginée, le journal peut fournir la référence standard du même étage. Les validations témoins paginées sont exclues. Une variation de corpus, de concurrence GPU ou de cache affecte la comparaison. Le temps par million de tokens est une extrapolation.

En apprentissage d’un étage paginé, le cache persistant conserve aussi les experts gelés si les poids et moments de toutes les tranches tiennent dans son budget. Sinon il donne la priorité à l’étage actif. Le simulateur réserve déjà ce plafond.

### Projections des experts paginés

Le réglage `--mode-experts` est indépendant du pilote général des kernels. Il concerne les banques paginées en MoE INT4 et BF16. Le mode `standard` reproduit le chemin PyTorch. Le mode `cache` conserve les projections PyTorch et réutilise le BF16 natif ou des copies BF16 de tranches INT4 gelées. Seuls les poids immuables sont promus, lorsque toutes les tranches compactes tiennent déjà en cache. Les moments Lion et les poids actifs conservent leur précision. Le plafond de cache inclut les copies. Le mode prédictif favorise les tranches fréquentes.

Le mode `auto` teste aussi [les projections groupées](experts_groupes.py) sur CUDA Ampere ou plus récent avec Triton. Les largeurs doivent être multiples de 64. Les grandes tranches dépassant 2²⁴ éléments sur la dimension la plus large gardent le découpage PyTorch. Les tuiles traitent les lignes utiles de chaque expert. La première projection fusionne le biais et GELU. Les deux projections peuvent déquantifier les blocs INT4 à la lecture. Le simulateur prévoit jusqu’à 384 Mio supplémentaires pour les essais. Le pilote compare trois temps par variante et conserve Triton si le temps médian diminue de plus de 3 % et l’écart relatif L2 reste inférieur à 1 %. Le mode `groupe` ignore le seuil de vitesse, en gardant la vérification numérique. Ces essais locaux ne garantissent pas la convergence.

L’option expérimentale `--retour-direct` calcule par règle de chaîne les gradients des deux projections et de GELU pour les subdivisions à un expert sur CUDA. Les autres subdivisions utilisent autograd. La mise à jour Lion est commune. Les arrondis peuvent différer. Ces choix sont sauvegardés dans la recette et nécessitent le démarrage du moteur correspondant.

#### Mesure reproductible

Lancer `python banc_experts.py` dans l’environnement CUDA avec Triton. Exemple sur RTX 3060 12 Gio avec un autre entraînement en cours. Les chiffres ci-dessous sont des millisecondes médianes sur 21 répétitions en alternant l’ordre des variantes après chauffe. Une tranche de huit experts, largeur 2 048, largeur intermédiaire 256, 8 192 affectations synthétiques, graine 19. La phase active inclut le retour, sans mise à jour Lion. Aucun chargement de corpus ni coût d’attention. La concurrence GPU réduit la précision de la comparaison.

| Précision et phase | Standard | Cache | Auto | Auto + retour direct |
|---|---:|---:|---:|---:|
| INT4 gelé | 14,824 | 11,599 | 12,999 | — |
| INT4 actif | 17,740 | 17,448 | 17,893 | 15,522 |
| BF16 gelé | 5,057 | 4,667 | 3,830 | — |
| BF16 actif | 34,034 | 34,126 | 35,526 | 31,301 |

Comparer les tokens/s sur le même modèle et le même matériel avant de généraliser. Les modes peuvent sélectionner des projections différentes d’une exécution à l’autre.

### Taux d’apprentissage du MoE paginé BF16 et INT4

Le calendrier de `taux_pages.py` avance par pas d’optimisation, y compris au sein des paquets. En automatique, une nouvelle phase monte vers le taux cible sur environ 5 % des pas (500 au maximum), puis décroît en cosinus jusqu’à 25 % de la cible. Après la montée, quatre validations comparables sans amélioration relative supérieure à 0,1 % divisent le taux par deux, dans la limite du plancher. Un changement de témoin réinitialise la comparaison. Les paliers de contexte sans validation comparable utilisent le cosinus seul.

AdamW utilise le taux commun pour les poids partagés et la moitié pour le routage. Lion utilise par défaut le taux commun pour les experts. Les multiplicateurs sont réglables. Le manifeste conserve le calendrier et les groupes AdamW retrouvent leur ordre initial à la sauvegarde. Une reprise à l’identique conserve la durée initiale puis reste au plancher. Une ancienne sauvegarde sans calendrier reprend en automatique à taux fixe avec multiplicateurs unitaires. Les prévisions excluent les futures baisses sur plateau.
