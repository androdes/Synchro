#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# --- Vérifier Python 3.11+ ---
PY=""
for candidate in python3.12 python3.11; do
    if command -v "$candidate" &>/dev/null; then
        PY="$candidate"
        break
    fi
done
if [ -z "$PY" ] && command -v python3 &>/dev/null; then
    VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    MAJOR=${VERSION%%.*}
    MINOR=${VERSION##*.}
    if [ "$MAJOR" -ge 3 ] && [ "$MINOR" -ge 11 ]; then
        PY="python3"
    fi
fi
if [ -z "$PY" ]; then
    echo "Erreur : Python 3.11 ou supérieur est requis." >&2
    echo "Installez-le depuis https://www.python.org/downloads/ ou avec votre gestionnaire de paquets." >&2
    exit 1
fi
echo "Python détecté : $($PY --version)"

# --- Créer l'environnement virtuel ---
if [ ! -d venv ]; then
    echo "Création de l'environnement virtuel venv/ ..."
    "$PY" -m venv venv
else
    echo "Environnement virtuel venv/ déjà existant."
fi

# --- Détecter GPU NVIDIA ---
GPU_CUDA=false
if command -v nvidia-smi &>/dev/null; then
    GPU_CUDA=true
    echo "GPU NVIDIA détecté."
else
    echo "Pas de GPU NVIDIA — installation PyTorch CPU."
fi

# --- Installer PyTorch ---
if $GPU_CUDA; then
    echo "Installation PyTorch avec support CUDA (cu124)..."
    venv/bin/python -m pip install --upgrade pip
    venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
    # Optionnel non bloquant : bitsandbytes et triton
    venv/bin/python -m pip install bitsandbytes triton 2>/dev/null || true
else
    echo "Installation PyTorch CPU..."
    venv/bin/python -m pip install --upgrade pip
    venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
fi

# --- Installer les dépendances ---
echo "Installation des dépendances depuis requirements.txt..."
venv/bin/python -m pip install -r requirements.txt

# --- Ouvrir le navigateur et lancer le Studio ---
echo ""
echo "Installation terminée. Lancement de Syncro Studio..."
echo "Le navigateur s'ouvrira dès que le Studio écoutera sur http://127.0.0.1:7861."
(
    for _ in $(seq 1 60); do
        if venv/bin/python -c "import socket; s=socket.create_connection(('127.0.0.1', 7861), 0.5); s.close()" 2>/dev/null; then
            if command -v xdg-open >/dev/null 2>&1; then
                xdg-open "http://127.0.0.1:7861" >/dev/null 2>&1 || true
            elif command -v open >/dev/null 2>&1; then
                open "http://127.0.0.1:7861" >/dev/null 2>&1 || true
            fi
            break
        fi
        sleep 0.5
    done
) &
exec venv/bin/python app.py studio