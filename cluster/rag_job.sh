#!/usr/bin/env bash
#SBATCH --job-name=rag-lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=rag-%j.log
#
# Runs the RAG lab on one GPU, then packs everything to send back into
#     send_back/rag_<job id>.tar.gz
#
# Submit from the RAG_V7 folder:
#     sbatch cluster/rag_job.sh                                   full evaluation, 200 questions (default)
#     sbatch cluster/rag_job.sh smoke                             5-question test, do this first
#     sbatch cluster/rag_job.sh sweep                             compare many settings on all dev questions
#     sbatch cluster/rag_job.sh quick --task sql_qa --limit 100   diagnostic subset
#     sbatch cluster/rag_job.sh final --members "Name 1, Name 2"  official submission run
# Without Slurm, on a machine that has a GPU:  bash cluster/rag_job.sh [same arguments]
#
# Many clusters also need a partition or account line here, for example:
#     #SBATCH --partition=gpu
#     #SBATCH --account=your_project
set -euo pipefail

# If setup needed "module load ...", put the same line here, for example:
# module load python/3.11

OLLAMA_DIR="${OLLAMA_DIR:-$HOME/ollama}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/ollama-models}"
VENV="${RAG_VENV:-$HOME/rag-venv}"
PY="$VENV/bin/python"
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"

if [ ! -f LAB.md ] || [ ! -d harness ]; then
  echo "ERROR: submit from the RAG_V7 folder (the one with LAB.md and harness/)." >&2
  exit 1
fi
if [ ! -x "$PY" ] || [ ! -x "$OLLAMA_DIR/bin/ollama" ]; then
  echo "ERROR: run 'bash cluster/setup_cluster.sh' first." >&2
  exit 1
fi

RUN_ID="${SLURM_JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}"
if [ -z "${SLURM_JOB_ID:-}" ]; then
  exec > >(tee -a "$ROOT/rag-$RUN_ID.log") 2>&1   # Slurm already writes rag-<id>.log
fi

[ $# -eq 0 ] && set -- evaluate
case "$1" in
  check|quick|evaluate|smoke|compare|experiment|final|verify|sweep) ;;
  *) echo "ERROR: unknown action '$1'. Use smoke, sweep, quick, evaluate or final." >&2; exit 1 ;;
esac

echo "== Run $RUN_ID on $(hostname) at $(date)"
if [ "$1" = sweep ]; then CMD=(cluster/sweep.py "${@:2}"); else CMD=(submissions/my-team/run_lab.py "$@"); fi
echo "Command: ${CMD[*]}"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "nvidia-smi not found"

# Private Ollama server on this node, on its own port so other users are not disturbed.
PORT=$((11400 + ${SLURM_JOB_ID:-$$} % 500))
export OLLAMA_HOST="127.0.0.1:$PORT"
export OLLAMA_NUM_PARALLEL=1      # one request at a time, like a laptop
export OLLAMA_KEEP_ALIVE=30m
export PYTHONUTF8=1
OLOG="$ROOT/ollama-$RUN_ID.log"
"$OLLAMA_DIR/bin/ollama" serve > "$OLOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

READY=0
for _ in $(seq 1 120); do
  if "$PY" -c "import urllib.request; urllib.request.urlopen('http://$OLLAMA_HOST/api/version', timeout=2)" 2>/dev/null; then
    READY=1; break
  fi
  sleep 1
done
if [ "$READY" -ne 1 ]; then
  echo "ERROR: Ollama did not start. Last lines of $OLOG:" >&2
  tail -20 "$OLOG" >&2
  exit 1
fi
echo "Ollama $("$OLLAMA_DIR/bin/ollama" --version 2>/dev/null | tail -1) on port $PORT"

mkdir -p submissions/my-team/.cache
MARK="$(mktemp "$ROOT/.run-start-XXXXXX")"
STATUS=0
"$PY" "${CMD[@]}" || STATUS=$?
echo "== ${CMD[0]} finished with exit code $STATUS"

echo "== Device used by the model"
grep -i "inference compute" "$OLOG" | tail -3 || true
if grep -i "inference compute" "$OLOG" | grep -qi "library=cpu" && ! grep -i "inference compute" "$OLOG" | grep -qiv "library=cpu"; then
  echo "WARNING: the model ran on CPU, not GPU. Check the GPU request and drivers." >&2
fi

set +e   # always pack what exists, even after a failure
echo "== Packing results"
OUT="$ROOT/send_back/rag_$RUN_ID"
mkdir -p "$OUT"
find "$ROOT" -maxdepth 1 -name 'RAG_V7_*.zip' -newer "$MARK" -exec cp {} "$OUT/" \;
( cd submissions/my-team && find .cache -newer "$MARK" -type f \
    \( -name '*.json' -o -name '*.jsonl' -o -name '*.zip' -o -name '*.md' \) -print0 \
  | tar --null -cf - -T - ) | tar -xf - -C "$OUT"
[ -d "$OUT/.cache" ] && mv "$OUT/.cache" "$OUT/details"
{
  echo "run_id: $RUN_ID"
  echo "host: $(hostname)"
  echo "command: ${CMD[*]}"
  echo "exit_code: $STATUS"
  echo "python: $("$PY" --version 2>&1)"
  echo "ollama: $("$OLLAMA_DIR/bin/ollama" --version 2>/dev/null | tail -1)"
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} > "$OUT/run_info.txt"
cp "$OLOG" "$OUT/"
[ -f "$ROOT/rag-$RUN_ID.log" ] && cp "$ROOT/rag-$RUN_ID.log" "$OUT/"
rm -f "$MARK"
( cd "$ROOT/send_back" && tar -czf "rag_$RUN_ID.tar.gz" "rag_$RUN_ID" )

echo
echo "SEND THIS FILE BACK: $ROOT/send_back/rag_$RUN_ID.tar.gz"
exit $STATUS
