#!/usr/bin/env bash
# Installe Syncro Studio ou un worker dans une image de conteneur.
set -euo pipefail

VOL=${SYNCRO_VOLUME:-/workspace}
APP=${SYNCRO_APP:-$VOL/Syncro}
ETAGE=${ETAGE:-1}
WORKER_PORT=${WORKER_PORT:-8001}
WORKER_HOST=${WORKER_HOST:-127.0.0.1}
ROLE=${SYNCRO_ROLE:-worker}
STUDIO_PORT=${STUDIO_PORT:-7861}
case "$ROLE" in
    studio)
        SESSION="syncro-studio-$STUDIO_PORT"
        APP_FILE=app.py
        JOURNAL="$VOL/studio.log"
        ;;
    worker)
        SESSION="syncro-$ETAGE"
        APP_FILE=worker.py
        JOURNAL="$VOL/worker-$ETAGE.log"
        ;;
    *) echo "Rôle inconnu : $ROLE" >&2; exit 1 ;;
esac
mkdir -p "$VOL" "$VOL/.cache"/{huggingface,pip,torch}
exec > >(tee -a "$VOL/setup.log") 2>&1
export HF_HOME="$VOL/.cache/huggingface" PIP_CACHE_DIR="$VOL/.cache/pip" TORCH_HOME="$VOL/.cache/torch"

if [[ ! -f "$APP/$APP_FILE" ]]; then
    : "${REPO_URL:?Définis REPO_URL ou monte le dépôt Syncro}"
    git clone -- "$REPO_URL" "$APP"
fi
if ! command -v tmux >/dev/null; then
    apt-get update -qq
    apt-get install -y -qq tmux
fi
if tmux has-session -t "=$SESSION" 2>/dev/null; then
    echo "La session $SESSION tourne déjà."
    exit 0
fi
if [[ ! -x "$APP/venv/bin/python" ]]; then
    if ! python3 -m venv --system-site-packages "$APP/venv"; then
        apt-get update -qq
        apt-get install -y -qq python3-venv
        python3 -m venv --system-site-packages "$APP/venv"
    fi
fi
PYTHON="$APP/venv/bin/python"
if ! "$PYTHON" -c 'from importlib.util import find_spec; raise SystemExit(find_spec("torch") is None)'; then
    "$PYTHON" -m pip install --only-binary=:all: torch
fi

if ! SYNCRO_ROLE="$ROLE" "$PYTHON" - <<'PYTORCH'
import os
import torch

device = "cuda" if os.environ["SYNCRO_ROLE"] == "studio" else os.environ.get("WORKER_DEVICE") or "cuda"
if device.startswith("cuda"):
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise SystemExit("Syncro ne voit pas de GPU CUDA avec ce PyTorch.")
    torch.ones(1, device=device).add_(1).cpu()
print(f"PyTorch {torch.__version__} · CUDA {torch.version.cuda or 'absent'}")
PYTORCH
then
    echo "Vérifie le pilote et choisis une image Docker avec un PyTorch compatible avec ce GPU."
    exit 1
fi

# N'autorise pas pip à remplacer le build du conteneur lors de l'installation des dépendances.
CONTRAINTES=$(mktemp)
trap 'rm -f -- "$CONTRAINTES"' EXIT
"$PYTHON" -c 'from importlib.metadata import version; print("torch==" + version("torch"))' >"$CONTRAINTES"
for paquet in tokenizers bitsandbytes; do
    if ! "$PYTHON" -c "import $paquet" 2>/dev/null; then
        "$PYTHON" -m pip install --only-binary=:all: -c "$CONTRAINTES" "$paquet"
    fi
done

if [[ "$ROLE" == studio ]]; then
    "$PYTHON" -m pip install --only-binary=:all: -c "$CONTRAINTES" \
        'fastapi>=0.115' 'pydantic>=2' 'uvicorn>=0.30' 'tokenizers>=0.22.1' \
        'datasets>=4' matplotlib safetensors -r "$APP/requirements-vision.txt"
    (cd "$APP" && "$PYTHON" -c 'from tokenizers.decoders import DecodeStream; import studio, datasets, bitsandbytes, safetensors')
    cmd=("$PYTHON" -u app.py studio --distant --port "$STUDIO_PORT")
else
    cmd=("$PYTHON" -u worker.py --etage "$ETAGE" --host "$WORKER_HOST" --port "$WORKER_PORT" --out "$VOL/etage_$ETAGE")
    [[ -z "${NEXT_WORKER:-}" ]] || cmd+=(--suivant "$NEXT_WORKER")
    [[ -z "${WORKER_DEVICE:-}" ]] || cmd+=(--device "$WORKER_DEVICE")
fi
tmux new-session -d -s "$SESSION" -c "$APP" \
    bash -c 'journal=$1; shift; exec "$@" >>"$journal" 2>&1' _ "$JOURNAL" "${cmd[@]}"
echo "[setup] Session $SESSION · journal $JOURNAL"

if [[ "$ROLE" == studio ]]; then
    "$PYTHON" - "$STUDIO_PORT" <<'PYTHON'
import json
import sys
import time
from urllib.request import build_opener, ProxyHandler

url = f"http://127.0.0.1:{sys.argv[1]}/api/presets"
http = build_opener(ProxyHandler({}))
for _ in range(45):
    try:
        with http.open(url, timeout=1) as reponse:
            if "syncro420_pre" in json.load(reponse):
                print(f"[setup] Studio prêt sur {url.rsplit('/api/', 1)[0]}")
                break
    except (OSError, ValueError):
        pass
    time.sleep(1)
else:
    raise SystemExit("Studio n’a pas répondu. Consulte le journal studio.log.")
PYTHON
fi
