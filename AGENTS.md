# Travailler dans Synchro

Synchro est un moteur expérimental de Transformers denses et MoE par étages. Les noms de fichiers et commandes historiques utilisent aussi « Syncro ». Répondre en français sauf demande contraire.

## Trouver la bonne source

1. Lire [l’architecture](ARCHITECTURE.md) pour identifier le moteur concerné. Dans [le catalogue](CAPABILITIES.md), chercher le drapeau CLI, le champ HTTP ou le contrôle du Studio. Pour une question sur un modèle précis, remplir [la fiche](MODEL_CARD.md) avec son manifeste et ses mesures.
2. Suivre la valeur jusqu’au code exécuté. Un profil peut être modifié dans le navigateur, une option rejetée par le serveur ou ignorée sur un matériel incompatible. Vérifier le chemin standard et le chemin paginé séparément.
3. Distinguer une estimation, une mesure sur petit modèle et un résultat sur le checkpoint demandé. Le protocole [Genesis](docs/genesis/protocole.md) fixe une expérience de référence. Le catalogue décrit le code courant.

## Modifier une capacité

- Suivre le trajet `studio_web/index.html` → `studio_web/studio.js` ou module spécialisé → `studio.py` → `app.py` → moteur. Aligner les valeurs par défaut et la validation. Expliquer l’effet sur le calcul, la mémoire et la qualité lorsque ces effets existent.
- Si le coût change, vérifier la prévision du Studio et le pic mesuré. Si la reprise change, vérifier les anciens manifestes, le tokenizer et l’état de l’optimiseur. Si la génération change, vérifier le banc d’essai, l’API et les deux formats de checkpoint.
- Pour chaque nouveau point d’entrée, vérifier qu’il apparaît dans le catalogue. Étendre [l’extracteur](tools/capabilities.py) pour les déclarations dynamiques qu’il ne reconnaît pas. Mettre à jour les compatibilités et les hypothèses dans ARCHITECTURE.md.
- Garder les données privées, clés, journaux de production et poids hors des fichiers générés. Préférer une copie temporaire pour les tests. Une inspection du code ne demande ni entraînement, ni requête payante, ni interruption d’un processus.

## Vérifier avant livraison

Depuis la racine, avec Python 3.11 ou plus récent pour les outils de documentation, exécuter les commandes suivantes.

```bash
python3 tools/capabilities.py
python3 tools/capabilities.py --check
python3 -m unittest test_capabilities
git diff --check
```

Ajouter seulement les tests du moteur touché. Utiliser l’environnement du projet pour PyTorch. Consulter [README.md](README.md) pour l’automatisation. Ne pas éditer CAPABILITIES.md à la main. Le contrôle vérifie les déclarations couvertes, sans valider le fonctionnement du GPU ou les performances d’un modèle.
