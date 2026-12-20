#!/usr/bin/env bash
set -euo pipefail

projet="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
travail="$projet/.ollama-syncro"
port="${1:-11436}"
etat="${2:-$travail/etat-natif}"
if [[ ! -x "$travail/bin/ollama-syncro" || ! -x "$travail/lib/ollama/llama-server" ]]; then
    printf '%s\n' 'Compile le runner avec bash ollama_local/compiler_natif.sh.' >&2
    exit 1
fi

mkdir -p "$etat"
etat="$(cd -- "$etat" && pwd)"
unset OLLAMA_SYNCRO_SOCKET
export HOME="$etat" XDG_CONFIG_HOME="$etat/config" XDG_DATA_HOME="$etat/data" XDG_CACHE_HOME="$etat/cache"
export GIN_MODE=release OLLAMA_HOST="127.0.0.1:$port" OLLAMA_MODELS="$etat/models"
export OLLAMA_NO_CLOUD=1 OLLAMA_VULKAN=0 OLLAMA_MAX_LOADED_MODELS=1
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
exec "$travail/bin/ollama-syncro" serve
