"""Your submission. Copy this folder to submissions/<your-team>/ and start here.

The harness calls:
    Solution().setup()                 once, before any question (not timed in the score)
    Solution().answer(task, question)  once per question (timed)

task == "doc_qa":  question = {"id", "question"}
                   return {"answer": "short answer", "sources": ["doc id", ...]}
task == "sql_qa":  question = {"id", "question", "evidence", "db_id"}
                   return {"sql": "SELECT ..."}

Rules (full list in LAB.md):
  - Call the model only through harness.llm.chat / harness.llm.embed.
  - Decorate your tools and pipeline steps with @tool so they show in your trace.
  - No network, no other models, no hardcoded answers.

A good first step: copy baselines/vanilla/solution.py or baselines/agent/solution.py
here, run it, read your traces with scripts/show_trace.py, and improve from there.
"""

from __future__ import annotations

from harness import kit, llm
from harness.trace import tool


@tool
def example_tool(query: str) -> str:
    return "replace me"


class Solution:
    def setup(self) -> None:
        # Build indexes, embed the corpus, cache things under this folder (.cache/ is git-ignored).
        pass

    def answer(self, task: str, q: dict) -> dict:
        if task == "doc_qa":
            resp = llm.chat([{"role": "user", "content": q["question"]}], max_tokens=32, label="answer")
            return {"answer": resp.content.strip(), "sources": []}
        resp = llm.chat(
            [{"role": "user", "content": f"{kit.schema_sql(q['db_id'])}\n\n{q['question']}\nSQL only:"}],
            max_tokens=300,
            label="sql",
        )
        return {"sql": kit.extract_sql(resp.content)}
