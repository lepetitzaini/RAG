"""Fixed settings for the lab. Do not change these in a submission.

Every team uses the same model, embedding model and generation settings, so the
only thing that differs between submissions is the harness each team builds.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Models (served by Ollama on the student's own machine).
MODEL = "qwen3:4b-instruct-2507-q4_K_M"
EMBED_MODEL = "nomic-embed-text"

_host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if not _host.startswith("http"):
    _host = "http://" + _host
if _host.startswith("http://0.0.0.0"):
    _host = _host.replace("0.0.0.0", "localhost")
OLLAMA_URL = _host.rstrip("/")

# Generation settings forced on every call.
NUM_CTX = 8192
SEED = 42
MAX_TOKENS_CAP = 1024  # a single call can never generate more than this

# A question that takes longer than this (raw wall-clock) is scored as wrong.
QUESTION_TIME_LIMIT_S = 180

# Setup (building indexes, embedding the corpus) is not timed in the score,
# but it must finish within this budget on the student's machine.
SETUP_TIME_LIMIT_S = 20 * 60

# Scoring weights (see LAB.md).
QUALITY_GATE_MARGIN = 0.05
TOKEN_EXPONENT = 0.2

TASKS = ("doc_qa", "sql_qa")
