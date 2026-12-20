"""Baseline 2: a naive tool-calling agent for both tasks.

The model gets tools and loops until it stops calling them (at most 8 steps).
It is deliberately simple: tools return long outputs, every question goes
through the agent even when one retrieval would do, and there is no early
stopping. Each of those is something you can improve.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from harness import kit, llm
from harness.trace import tool

CACHE = Path(__file__).parent / ".cache"
MAX_STEPS = 8

DOCS: list[dict] = []
BY_ID: dict[str, dict] = {}
EMB: np.ndarray | None = None
FTS = None
SEEN: list[str] = []  # documents shown to the model for the current question
DB_ID = ""            # database of the current SQL question
LAST_OK_SQL = ""      # last query that ran without error


# ---------------------------------------------------------------- doc tools


def _show(ids: list[str]) -> str:
    SEEN.extend(i for i in ids if i not in SEEN)
    return "\n\n".join(f"[{i}]\n{BY_ID[i]['text']}" for i in ids) or "No results."


@tool
def search_docs(query: str) -> str:
    """Semantic search over the corpus."""
    q = llm.embed("search_query: " + query, label="query")[0]
    return _show([DOCS[i]["id"] for i in kit.topk(EMB, q, 5)])


@tool
def keyword_search(query: str) -> str:
    """BM25 keyword search over the corpus."""
    return _show(kit.fts_search(FTS, query, 5))


# ---------------------------------------------------------------- SQL tools


@tool
def get_schema() -> str:
    return kit.schema_sql(DB_ID)


@tool
def run_sql(sql: str) -> str:
    global LAST_OK_SQL
    try:
        cols, rows = kit.run_query(DB_ID, sql, max_rows=20)
    except Exception as exc:
        return f"Error: {exc}"
    LAST_OK_SQL = sql
    return json.dumps({"columns": cols, "rows": rows}, default=str)


def _fn(name, desc, params):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": params, "required": list(params)},
        },
    }


DOC_TOOLS = [
    _fn("search_docs", "Semantic search over Wikipedia passages. Returns 5 passages.", {"query": {"type": "string"}}),
    _fn("keyword_search", "Keyword (BM25) search over Wikipedia passages. Returns 5 passages.", {"query": {"type": "string"}}),
]
SQL_TOOLS = [
    _fn("get_schema", "Returns the CREATE TABLE statements of the database.", {}),
    _fn("run_sql", "Runs a SQLite query and returns up to 20 rows.", {"sql": {"type": "string"}}),
]
DISPATCH = {"search_docs": search_docs, "keyword_search": keyword_search, "get_schema": get_schema, "run_sql": run_sql}


def agent_loop(system: str, user: str, tools: list[dict]) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for step in range(MAX_STEPS):
        resp = llm.chat(messages, tools=tools, max_tokens=512, label=f"step {step}")
        messages.append(resp.message)
        if not resp.tool_calls:
            return resp.content
        for call in resp.tool_calls:
            fn = DISPATCH.get(call.name)
            try:
                result = fn(**call.arguments) if fn else f"Unknown tool {call.name}"
            except Exception as exc:
                result = f"Error: {exc}"
            messages.append({"role": "tool", "tool_name": call.name, "content": result})
    resp = llm.chat(messages + [{"role": "user", "content": "Give your final answer now."}], max_tokens=256, label="final")
    return resp.content


class Solution:
    def setup(self) -> None:
        global DOCS, BY_ID, EMB, FTS
        DOCS = kit.load_corpus()
        BY_ID = {d["id"]: d for d in DOCS}
        CACHE.mkdir(exist_ok=True)
        path = CACHE / f"doc_emb_{len(DOCS)}.npy"
        if path.exists():
            EMB = np.load(path)
        else:
            EMB = llm.embed([f"search_document: {d['title']}. {d['text']}" for d in DOCS], label="index corpus")
            np.save(path, EMB)
        FTS = kit.build_fts(DOCS)

    def answer(self, task: str, q: dict) -> dict:
        return self.doc_qa(q) if task == "doc_qa" else self.sql_qa(q)

    def doc_qa(self, q: dict) -> dict:
        SEEN.clear()
        out = agent_loop(
            "You answer questions about Wikipedia using the search tools. Questions may need facts from two "
            "passages: search for each part. When you know the answer, reply with the answer only: a short "
            "phrase of a few words, or yes/no.",
            q["question"],
            DOC_TOOLS,
        )
        return {"answer": out.strip(), "sources": SEEN[:10]}

    def sql_qa(self, q: dict) -> dict:
        global DB_ID, LAST_OK_SQL
        DB_ID, LAST_OK_SQL = q["db_id"], ""
        out = agent_loop(
            "You write SQLite queries. Use get_schema to see the tables and run_sql to test queries. "
            "When the query is right, reply with only the final SQL in a ```sql block.",
            f"Hint: {q['evidence']}\nQuestion: {q['question']}",
            SQL_TOOLS,
        )
        sql = kit.extract_sql(out)
        if not sql.lstrip().upper().startswith(("SELECT", "WITH")):
            sql = LAST_OK_SQL  # the model ended with prose, not SQL
        return {"sql": sql}
