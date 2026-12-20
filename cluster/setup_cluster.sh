#!/usr/bin/env bash
# One-time setup for the RAG lab on a cluster. No admin rights needed.
# Run it from the RAG_V7 folder, on a node that has internet (usually the login node):
#     bash cluster/setup_cluster.sh
# It installs Ollama 0.17.7 and a Python environment in your home folder,
# downloads the two lab models, and runs the project's offline check.
# Optional settings (export before running):
#     OLLAMA_MODELS  where models are stored   (default ~/ollama-models, needs ~3 GB)
#     OLLAMA_DIR     where Ollama is installed (default ~/ollama, needs ~4 GB)
#     RAG_VENV       Python environment folder (default ~/rag-venv)
#     GPU=amd        also install the AMD (ROCm) libraries; default is NVIDIA
set -euo pipefail

OLLAMA_VERSION=0.17.7
OLLAMA_DIR="${OLLAMA_DIR:-$HOME/ollama}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/ollama-models}"
VENV="${RAG_VENV:-$HOME/rag-venv}"
ROOT="$(pwd)"
MODELS=("qwen3:4b-instruct-2507-q4_K_M" "nomic-embed-text")

if [ ! -f "$ROOT/LAB.md" ] || [ ! -d "$ROOT/harness" ]; then
  echo "ERROR: run this from the RAG_V7 folder (the one with LAB.md and harness/)." >&2
  exit 1
fi

echo "== 1/4 Python environment"
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  echo "ERROR: python3 is missing or older than 3.10." >&2
  echo "Load a newer one first (for example: module avail python; module load python/3.11), then rerun." >&2
  exit 1
fi
[ -x "$VENV/bin/python" ] || python3 -m venv --system-site-packages "$VENV"
PY="$VENV/bin/python"
if ! "$PY" -c "import numpy, sys; sys.exit(0 if tuple(map(int, numpy.__version__.split('.')[:2])) >= (1, 24) else 1)" 2>/dev/null; then
  "$PY" -m pip install --quiet --upgrade "numpy>=1.24"
fi
"$PY" -c 'import sys, numpy; print("Python", sys.version.split()[0], "| numpy", numpy.__version__)'

echo "== 2/4 Ollama $OLLAMA_VERSION"
case "$(uname -m)" in
  x86_64) ARCH=amd64 ;;
  aarch64|arm64) ARCH=arm64 ;;
  *) echo "ERROR: unsupported CPU type $(uname -m)" >&2; exit 1 ;;
esac

unpack() {  # unpack a .tar.zst into OLLAMA_DIR, with zstd if present, else with Python
  if command -v zstd >/dev/null 2>&1; then
    zstd -dc "$1" | tar -x -C "$OLLAMA_DIR"
  else
    "$PY" -m pip install --quiet zstandard
    "$PY" - "$1" "$OLLAMA_DIR" <<'PYEOF'
import sys, tarfile, zstandard
with open(sys.argv[1], "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as r:
    with tarfile.open(fileobj=r, mode="r|") as t:
        t.extractall(sys.argv[2])
PYEOF
  fi
}

fetch() {  # download one release archive and unpack it
  local name="$1" file="$OLLAMA_DIR/$1"
  if [ -f "$file" ]; then
    echo "Using $name already in $OLLAMA_DIR"
  else
    echo "Downloading $name ..."
    curl -fL --retry 3 -o "$file.part" "https://github.com/ollama/ollama/releases/download/v$OLLAMA_VERSION/$name"
    mv "$file.part" "$file"
  fi
  unpack "$file"
  rm -f "$file"
}

if [ -x "$OLLAMA_DIR/bin/ollama" ] && "$OLLAMA_DIR/bin/ollama" --version 2>/dev/null | grep -q "$OLLAMA_VERSION"; then
  echo "Already installed in $OLLAMA_DIR"
else
  mkdir -p "$OLLAMA_DIR"
  fetch "ollama-linux-$ARCH.tar.zst"
  if [ "${GPU:-nvidia}" = "amd" ] && [ "$ARCH" = amd64 ]; then
    fetch "ollama-linux-amd64-rocm.tar.zst"
  fi
fi
"$OLLAMA_DIR/bin/ollama" --version 2>/dev/null || true

echo "== 3/4 Models (into $OLLAMA_MODELS)"
mkdir -p "$OLLAMA_MODELS"
PORT=$((11400 + RANDOM % 500))
export OLLAMA_HOST="127.0.0.1:$PORT"
"$OLLAMA_DIR/bin/ollama" serve > "$HOME/ollama-setup.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do
  "$PY" -c "import urllib.request; urllib.request.urlopen('http://$OLLAMA_HOST/api/version', timeout=2)" 2>/dev/null && break
  sleep 1
done
for m in "${MODELS[@]}"; do
  if "$OLLAMA_DIR/bin/ollama" show "$m" >/dev/null 2>&1; then
    echo "$m already present"
  else
    echo "Pulling $m ..."
    "$OLLAMA_DIR/bin/ollama" pull "$m"
  fi
done
"$OLLAMA_DIR/bin/ollama" list
kill $SERVER 2>/dev/null || true
trap - EXIT

echo "== 4/4 Offline check of the project (no model needed)"
PYTHONUTF8=1 "$PY" submissions/my-team/run_lab.py check

echo
echo "SETUP DONE. Next: a 5-question test on a GPU node:"
echo "    sbatch cluster/rag_job.sh smoke"
