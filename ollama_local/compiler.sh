#!/usr/bin/env bash
set -euo pipefail

projet="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
travail="$projet/.ollama-syncro"
source_ollama="$travail/upstream"
commit_ollama=8ae8acb81afba9c3c67adf08190964eb7d1207ef
go_local="$travail/toolchain/go/bin/go"
version_go=1.26.10
archive_go_sha=ccfe7ae822d2c2f41f4fe7c956199967a4dac22d0ee0d2b2bfdb440aab3b20c5
mkdir -p "$travail/bin" "$travail/toolchain"

if [[ ! -x "$go_local" ]]; then
    if [[ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]]; then
        go_local="$(command -v go)"
    else
        archive="$(mktemp "$travail/toolchain/go.XXXXXX")"
        trap 'rm -f -- "$archive"' EXIT
        curl --fail --silent --show-error --location \
            "https://go.dev/dl/go$version_go.linux-amd64.tar.gz" --output "$archive"
        printf '%s  %s\n' "$archive_go_sha" "$archive" | sha256sum --check
        tar -xzf "$archive" -C "$travail/toolchain"
    fi
fi
if [[ ! -d "$source_ollama/.git" ]]; then
    git clone --depth 1 --branch v0.40.19 https://github.com/ollama/ollama.git "$source_ollama"
fi
if [[ "$(git -C "$source_ollama" rev-parse HEAD)" != "$commit_ollama" ]]; then
    printf '%s\n' "Le checkout Ollama doit être au commit $commit_ollama." >&2
    exit 1
fi

python3 "$projet/ollama_local/adapter_source.py" "$source_ollama"
cd "$source_ollama"
export GOCACHE="$travail/cache/build" GOMODCACHE="$travail/cache/modules" GOMAXPROCS="${GOMAXPROCS:-3}"
export GOTOOLCHAIN=local
"$(dirname -- "$go_local")/gofmt" -w server/syncro_backend.go server/routes.go llm/llama_server.go
"$go_local" build -p "$GOMAXPROCS" -trimpath \
    -ldflags '-X github.com/ollama/ollama/version.Version=0.40.19-syncro' \
    -o "$travail/bin/ollama-syncro" .
printf 'Binaire local : %s\n' "$travail/bin/ollama-syncro"
