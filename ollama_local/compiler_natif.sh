#!/usr/bin/env bash
set -euo pipefail

projet="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
travail="$projet/.ollama-syncro"
source_llama="$travail/llama-src"
commit_llama=52f6e0247a5a7b0aecaa8e70ac128f6942899c4c

bash "$projet/ollama_local/compiler.sh"
if [[ ! -d "$source_llama/.git" ]]; then
    git clone --depth 1 --branch b12734 https://github.com/ggml-org/llama.cpp.git "$source_llama"
fi
if [[ "$(git -C "$source_llama" rev-parse HEAD)" != "$commit_llama" ]]; then
    printf '%s\n' "Le checkout llama.cpp doit être au commit $commit_llama." >&2
    exit 1
fi

python3 "$projet/ollama_local/adapter_llama.py" "$source_llama"
OLLAMA_LLAMA_CPP_SOURCE="$source_llama" cmake \
    -S "$travail/upstream/llama/server" -B "$travail/llama-build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$travail" \
    -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF -DLLAMA_OPENSSL=OFF
nice -n 10 cmake --build "$travail/llama-build" --target llama-server llama-quantize -j "${SYNCRO_BUILD_JOBS:-4}"
cmake --install "$travail/llama-build" --component llama-server
