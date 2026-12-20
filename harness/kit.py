"""Helpers you may use (or copy and change) in your submission.

Nothing here is traced on its own. If a helper is a step of your pipeline or a
tool your model calls, wrap it with `@tool` in your own code.
"""

from __future__ import annotations

import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config

DOC_DIR = config.DATA_DIR / "doc_qa"
DB_DIR = config.DATA_DIR / "sql_qa" / "dbs"


# ---------------------------------------------------------------- documents


@lru_cache(maxsize=1)
def load_corpus() -> list[dict]:
    """The Doc QA corpus: a list of {"id": title, "title": ..., "text": ...}."""
    with open(DOC_DIR / "corpus.jsonl") as f:
        return [json.loads(line) for line in f]


def build_fts(docs: list[dict]) -> sqlite3.Connection:
    """An in-memory SQLite FTS5 index over the corpus, ranked with BM25."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, title, text)")
    conn.executemany("INSERT INTO docs VALUES (?, ?, ?)", [(d["id"], d["title"], d["text"]) for d in docs])
    return conn


def fts_search(conn: sqlite3.Connection, query: str, k: int = 5) -> list[str]:
    """BM25 keyword search. Returns document ids, best first."""
    terms = re.findall(r"\w+", query.lower())
    if not terms:
        return []
    match = " OR ".join(f'"{t}"' for t in terms)
    rows = conn.execute(
        "SELECT id FROM docs WHERE docs MATCH ? ORDER BY bm25(docs) LIMIT ?", (match, k)
    ).fetchall()
    return [r[0] for r in rows]


def topk(matrix: np.ndarray, query_vec: np.ndarray, k: int = 5) -> list[int]:
    """Exact cosine top-k (rows of `matrix` must be L2-normalised)."""
    scores = matrix @ query_vec.reshape(-1)
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])].tolist()


# ---------------------------------------------------------------- SQL


def db_path(db_id: str) -> Path:
    return DB_DIR / f"{db_id}.sqlite"


def connect(db_id: str) -> sqlite3.Connection:
    """Read-only connection to one of the task databases."""
    return sqlite3.connect(f"file:{db_path(db_id)}?mode=ro", uri=True, check_same_thread=False)


@lru_cache(maxsize=None)
def schema_sql(db_id: str) -> str:
    """All CREATE TABLE statements of a database, as one string."""
    with connect(db_id) as conn:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    return "\n\n".join(r[0].strip() for r in rows)


def table_names(db_id: str) -> list[str]:
    with connect(db_id) as conn:
        return [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]


def run_query(db_id: str, sql: str, max_rows: int = 20, timeout_s: float = 10.0) -> tuple[list[str], list[tuple]]:
    """Runs a query read-only with a timeout. Returns (column names, rows)."""
    import time

    conn = connect(db_id)
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        cur = conn.execute(sql)
        cols = [d[0] for d in cur.description or []]
        return cols, cur.fetchmany(max_rows)
    finally:
        conn.close()


def extract_sql(text: str) -> str:
    """Pulls SQL out of a model answer (```sql blocks first, then a bare SELECT)."""
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"((?:WITH|SELECT)\b.*)", text, re.S | re.I)
    return m.group(1).strip().rstrip(";") if m else text.strip()
