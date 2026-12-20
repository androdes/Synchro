# Synchro V0.1.0 — Genesis

Cette version fige le moteur, le Studio et le protocole de croissance. Le nom Genesis 7B désigne une cible expérimentale. Le dépôt ne fournit aucun checkpoint 7B validé.

## Comment une prédiction se construit

```text
tokens → table partagée → E0 → E1 → E2 → … → E6
                          ↓    ↓    ↓         ↓
                         p0   p1   p2        p6 → prochain token
```

Chaque flèche horizontale transporte les représentations cachées du texte, une par position. Chaque sortie verticale applique la normalisation de son étage puis la projection sur la table de vocabulaire commune. Un étage peut produire une prédiction même si les suivants ne sont pas encore construits. Avec le contexte direct de Genesis, chaque étage après E0 reçoit aussi la moitié du vecteur d’entrée initial. La porte apprise est désactivée.

Un bloc associe attention causale avec RoPE, connexions résiduelles et réseau d’experts. Le routeur sélectionne deux spécialistes parmi 64 **par token et par couche**. Le modèle additionne leurs contributions pondérées et celle de l’expert partagé. Les spécialistes d’une couche sont distincts de ceux de la couche suivante. Sur un lot entier, de nombreux spécialistes peuvent donc recevoir un gradient.

| Dimension | Départ E0 | Cible E0 à E6 |
|---|---:|---:|
| Étages × couches | 1 × 5 | 7 × 5 |
| Largeur du modèle | 1 024 | 1 024 |
| Largeur spécialiste / partagée | 1 472 / 1 024 | 1 472 / 1 024 |
| Vocabulaire ByteLevel visé | 32 768 | 32 768 |
| Contexte | 1 024 | 1 024 |
| Paramètres totaux | 1 030 881 600 | 7 014 844 608 |
| Paramètres actifs estimés par token | 95 564 480 | 467 624 768 |

Décompte sur le modèle PyTorch sans allocation des poids, pour un vocabulaire complet. L’estimation active retire 62 spécialistes par couche et conserve les poids communs. Elle ne prédit ni le débit, ni le nombre d’octets transférés, ni le niveau de raisonnement. Le manifeste du modèle entraîné fait foi si le tokenizer produit moins d’entrées.

## Où passe le gradient

| Phase | Paramètres entraînés | Signal |
|---|---|---|
| E0 | Premier étage et vocabulaire | Prédiction du token suivant |
| Ajout Ei | Nouvel étage, préfixe et table gelés | Perte de la nouvelle sortie |
| Consolidation locale | Deux derniers étages, si la mémoire le permet | Gradient commun à la paire |
| Passe Gi | Ensemble du modèle | Perte de la dernière sortie et régularisation des routeurs |
| SFT facultatif | Selon le plan SFT | Contenu Assistant et EOS, question visible mais masquée dans la perte |

En local, la frontière entre deux groupes coupe le gradient. En global, le moteur conserve les activations résidentes ou repasse sur les étages dans l’ordre inverse en rechargeant les pages et en restaurant les états aléatoires. Le placement automatique estime les budgets GPU et RAM. La version paginée économise de la VRAM en échange de calcul et de transferts supplémentaires.

Les branches indépendantes constituent une autre expérience. Elles partent de la même base déjà construite, gèlent aussi le vocabulaire en E0 et nécessitent une couture globale. Le protocole principal évite cette variable.

## Mémoire et sauvegardes

- Les poids des spécialistes et l’état Lion sont compressés en INT4 par blocs. Les poids communs utilisent AdamW. Le calcul décompresse seulement les tranches nécessaires. Le terme INT4 ne décrit donc pas toutes les opérations du modèle.
- En phase locale, le cache LRU peut garder les tranches actualisées de l’étage actif entre paquets. Une tranche contient huit experts dans le profil Genesis. Le Top-K reste deux.
- Le stockage RAM peut basculer sur disque en cas de pression mémoire. Deux générations de pages alternent. Le manifeste `hierarchie.json` publie la génération complète. Pour déplacer un checkpoint, attendre la fin d’une écriture et conserver le dossier cohérent.
- La RTX 3060 entraîne le modèle. La GTX 1650 est facultative pour les tâches auxiliaires compatibles du Studio. Leurs mémoires sont séparées. La commande de référence utilise uniquement `cuda:0`.

## Comment comparer les sorties

Le contrôleur de sortie estime si une prédiction précoce s’accordera avec le dernier étage. L’arbitre combine plusieurs avis après leur calcul. Une sortie précoce fréquente peut refléter un accord sur des tokens faciles. Le protocole principal mesure donc chaque sortie séparément et retient la dernière, sans contrôleur ni arbitre. Les comparaisons facultatives réutilisent le même checkpoint.

Le GGUF de diffusion utilise la sortie complète. Q8_0 écrit directement les matrices compatibles par morceaux. Le runner **ollama-syncro** connaît l’architecture Syncro. Un fichier GGUF n’ajoute pas cette compatibilité à Ollama officiel.

## Repères dans le dépôt

| Composant | Sources |
|---|---|
| Lecture, sélection, packing | `fabrique.py`, `moteurs_fabrique.py`, `atelier_corpus.py`, `flux_donnees.py` |
| Transformer et découpage | `modele.py`, `gradients.py`, `construction_int4.py` |
| Exécution et checkpoints | `hierarchie.py`, `experts_pages.py`, `gradient_pagine.py`, `fusion_int4.py` |
| Contrôle et vote | `controleur_sortie.py`, `collectif.py`, `arbitre_continu.py` |
| Inférence et export | `inference_pages.py`, `ollama_local/gguf_syncro.py` |
| Référence expérimentale | [Protocole](protocole.md), `genesis.py`, `evaluer_genesis.py` |
