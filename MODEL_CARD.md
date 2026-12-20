# Fiche de modèle Synchro

**Statut du dépôt — modèle de fiche à compléter pour chaque checkpoint.** Le premier 7B est une cible du [protocole Genesis](docs/genesis/protocole.md). Cette fiche ne certifie aucun poids ni résultat. Pour un export Hugging Face, comparer avec la fiche générée par [export_hf.py](export_hf.py).

## Identifier le modèle

| Champ | Valeur à renseigner |
|---|---|
| Nom, révision, commit du moteur | À relever |
| Type et usage prévu | Base, poursuite, SFT ou vision · à préciser |
| Parent, génération, pas et empreintes | Manifeste, pages, tokenizer et éventuels contrôleurs |
| Architecture effective | Étages, couches, largeur, attention, vocabulaire, RoPE |
| MoE et précision | Experts par couche, Top-K, tailles, partage, poids et calcul |
| Budget | Paramètres totaux et actifs, tokens lus, uniques si connus et supervisés |
| Contexte | Longueur entraînée, fenêtre réelle, longueur testée et rappel |
| Corpus | Versions, proportions observées, langues, licences, filtrage, déduplication et recyclage |
| Apprentissage | Graine, batch, LR, optimiseur, gradient, gel et consolidation réellement effectués |
| Usage et diffusion | Matériel, mémoire, format, runner, licence des poids et restrictions |

**Repère de conception.** Genesis vise sept étages de cinq couches, 64 spécialistes par couche et deux sélectionnés par token. Avec 32 768 entrées de vocabulaire, le calcul théorique donne 7 014 844 608 paramètres. Remplacer ces valeurs par les mesures du checkpoint dans toute fiche publiée.

## Évaluer ce checkpoint

Conserver la révision du jeu tenu à part, les empreintes des fenêtres, l’effectif, les graines, le mode de sortie et les paramètres de génération. Vérifier l’absence de recouvrement avec l’entraînement. Dans le tableau, « non mesuré » signifie que cette fiche n’apporte aucune preuve pour la tâche.

| Critère | Protocole | Résultat |
|---|---|---|
| Prédiction par étage | Bits par token sur fenêtres identiques avec [l’évaluateur Genesis](evaluer_genesis.py) pour ce protocole | Non mesuré |
| Cohérence narrative | Amorces inédites par paires, maintien des personnages, contradictions et répétitions | Non mesuré |
| Langues, code, mathématiques | Rapport par domaine sur problèmes réservés avec critère de réussite explicite | Non mesuré |
| Dialogue | Respect de consignes inédites avec le gabarit du SFT | Non mesuré |
| Contexte long | Rappel par distance et position, avec distracteurs | Non mesuré |
| Contrôleur et arbitre | Comparaison au dernier étage à paramètres constants, qualité et vitesse | Non mesuré |
| Coût de service | Matériel, préremplissage, tokens/s, batch, longueur, VRAM et RAM maximales | Non mesuré |

## Limites et publication

Documenter au moins un échec reproductible, les biais des sources, les risques de mémorisation et les usages déconseillés. Une base de complétion peut poursuivre un dialogue sans suivre une instruction. Vérifier les droits de redistribution et retirer les identifiants privés avant de publier une fiche ou des exemples. Indiquer comment reproduire les résultats et quelles données restent privées.
