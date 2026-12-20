# Genesis 7B · expérience 01

**Question.** À budget de tokens égal, ajouter cinq couches MoE puis réaligner toute la chaîne réduit-il l’erreur de prédiction par rapport à la poursuite du modèle existant ? On mesure séparément le coût en temps et en mémoire. Les budgets ci-dessous sont des choix expérimentaux à évaluer.

## Figer les entrées

Depuis la racine du dépôt, partir du tag annoté `v0.1.0` dans une copie propre. Utiliser Python 3.14.4 et une distribution PyTorch CUDA compatible avec le pilote. [Versions relevées](versions.txt) consigne les dépendances principales de la station de référence, sans verrouiller les dépendances transitives. Réserver la RTX 3060 12 Go comme GPU logique 0, avec 64 Go de RAM système. Ne pas lancer le filtrage en parallèle pendant les mesures de débit.

Prépare un export de ton corpus dans `corpus_qwen/pret/genesis` ou indique son chemin avec `--corpus` sur les deux scripts. Les données restent hors du dépôt. Fige les empreintes une seule fois après avoir vérifié cet export.

```bash
(cd corpus_qwen/pret/genesis && sha256sum train.txt validation.txt bilan.json annotations.jsonl > genesis.sha256)
```

Conserve une copie indépendante du manifeste. Sur une autre machine, transfère le même export avec son manifeste. Ne régénère pas les empreintes avant la vérification.

Dans un environnement virtuel activé, exécuter sous Bash les commandes suivantes. Le premier bloc ne lance aucun entraînement.

```bash
set -eo pipefail
export CUDA_VISIBLE_DEVICES=0
mkdir -p essais/genesis/mesures
M=essais/genesis/mesures
git rev-parse 'v0.1.0^{commit}' > "$M/commit.txt"
test "$(git rev-parse HEAD)" = "$(cat "$M/commit.txt")"
git status --porcelain > "$M/etat.txt"
python -VV > "$M/python.txt"
python -m pip freeze > "$M/paquets.txt"
nvidia-smi > "$M/gpu.txt"
python genesis.py --verifier > "$M/plan.txt"
```

Vérifier que l’état Git est propre. Le plan contient les commandes résolues des 13 phases. Graine 19, contexte 1 024, batch 8, LR demandé 0,00006, packing et déduplication exacte activés. Le recyclage autorise plusieurs lectures. Relever les tokens réellement lus, les répétitions et le remplissage. Trois milliards de positions ne garantissent pas trois milliards de tokens distincts.

## Exécuter un palier à la fois

| Phase | Pas supplémentaires | Fonction |
|---|---:|---|
| E0 | 366 211 | Apprendre le premier milliard de paramètres sur environ 3 Md de positions |
| Ei pour i de 1 à 6 | 12 208 chacune | Ajouter un étage sur environ 100 M de positions, consolidation automatique si la mémoire le permet |
| Gi après chaque Ei | 1 221 chacune | Réaligner toute la profondeur sur environ 10 M de positions, placement automatique |

Ordre strict **E0 → E1 → G1 → E2 → G2 → E3 → G3 → E4 → G4 → E5 → G5 → E6 → G6**. Total de 446 785 pas, soit 3 660 062 720 positions nominales. Le protocole isole la profondeur, sans SFT, arbitre ni sortie précoce.

```bash
phase=E0
python genesis.py --phase "$phase" --lancer 2>&1 | tee "$M/$phase.log"
python evaluer_genesis.py "essais/genesis/$phase" --device cuda:0 > "$M/$phase.json"
```

Changer uniquement la variable de phase pour le palier suivant après examen des résultats. Le lanceur vérifie les empreintes, le pas du parent et la disponibilité du dossier cible. Il refuse d’écraser une phase interrompue. Pour la rejouer, archiver le dossier incomplet hors de la série et repartir du parent intact. Conserver intégralement chaque checkpoint terminé, manifeste et pages ensemble. Vérifier la copie avant de libérer l’espace local. Prévoir les deux générations du palier courant et le parent. Les 13 dossiers cumulés peuvent dépasser le disque disponible.

## Décider si la croissance est utile

1. Mesurer chaque sortie sur les mêmes 128 fenêtres de validation, soit 131 072 cibles à contexte 1 024. Vérifier l’égalité des empreintes du tokenizer et des fenêtres, de la précision et du nombre de cibles. Le score principal est la perte en bits par token de la dernière sortie. Plus bas est meilleur.
2. Comparer Ei à son parent, puis Gi à Ei. Dans Gi, comparer aussi la dernière sortie à l’avant-dernière. Si la perte augmente, suspendre la croissance et vérifier le mélange, le routage et la consolidation réellement exécutée.
3. Pour attribuer un gain à la profondeur, créer un témoin séparé depuis le même parent, sans ajout, entraîné globalement pendant 13 429 pas supplémentaires. Rejouer les mêmes lots dans le même ordre et vérifier leurs empreintes avant comparaison. Ce témoin et la capture des lots restent à réaliser séparément du lanceur. Sans eux, rapporter uniquement l’évolution observée. Retenir la croissance si Gi bat le témoin sur la validation puis sur un jeu indépendant réservé avant toute décision.
4. Archiver pour chaque phase le pas, les tokens, la perte de chaque étage, le débit après 250 pas, la durée totale, les pics RAM et VRAM, les écritures et le placement effectif. Signaler toute variation de matériel, de noyau ou de consolidation. La graine seule ne garantit pas des poids identiques entre GPU.
5. Contrôler aussi les complétions sur des amorces inédites et fixes, à décodage identique, en aveugle. Compter séparément contradictions, répétitions et maintien des personnages. La perte moyenne ne suffit pas à démontrer la cohérence narrative ou le raisonnement.
