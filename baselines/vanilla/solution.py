"""Baseline 1: vanilla RAG and one-shot text-to-SQL.

doc_qa: embed the question, take the 5 closest passages, ask once.
sql_qa: put the whole schema in the prompt, ask once for the SQL.

No routing, no retries, no tools for the model. This is the reference point:
your submission must reach its quality (minus 5 points) to get a score.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from harness import kit, llm
from harness.trace import tool

CACHE = Path(__file__).parent / ".cache"
K = 5

DOCS: list[dict] = []
EMB: np.ndarray | None = None


@tool
def retrieve(question: str, k: int = K) -> list[dict]:
    q = llm.embed("search_query: " + question, label="query")[0]
    return [DOCS[i] for i in kit.topk(EMB, q, k)]


class Solution:
    def setup(self) -> None:
        global DOCS, EMB
        DOCS = kit.load_corpus()
        CACHE.mkdir(exist_ok=True)
        path = CACHE / f"doc_emb_{len(DOCS)}.npy"
        if path.exists():
            EMB = np.load(path)
        else:
            texts = [f"search_document: {d['title']}. {d['text']}" for d in DOCS]
            EMB = llm.embed(texts, label="index corpus")
            np.save(path, EMB)

    def answer(self, task: str, q: dict) -> dict:
        return self.doc_qa(q) if task == "doc_qa" else self.sql_qa(q)

    def doc_qa(self, q: dict) -> dict:
        docs = retrieve(q["question"])
        context = "\n\n".join(f"[{d['title']}]\n{d['text']}" for d in docs)
        resp = llm.chat(
            [
                {
                    "role": "system",
                    "content": "Answer the question using the passages. Reply with the answer only: "
                    "a short phrase of a few words, or yes/no. No explanation.",
                },
                {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {q['question']}"},
            ],
            max_tokens=32,
            label="answer",
        )
        return {"answer": resp.content.strip(), "sources": [d["id"] for d in docs]}

    def sql_qa(self, q: dict) -> dict:
        prompt = (
            f"SQLite database schema:\n{kit.schema_sql(q['db_id'])}\n\n"
            f"Hint: {q['evidence']}\n\nQuestion: {q['question']}\n\n"
            "Write one SQLite query that answers the question. Return only the SQL in a ```sql block."
        )
        resp = llm.chat([{"role": "user", "content": prompt}], max_tokens=400, label="sql")
        return {"sql": kit.extract_sql(resp.content)}
