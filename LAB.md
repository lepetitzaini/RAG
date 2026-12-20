# Lab: ship two assistants on a laptop-sized model

## The situation

You have just joined the AI team of a company whose data is not allowed to leave its own
machines. No cloud APIs: every assistant must run on a small model, locally, on the
ordinary laptops staff already have.

Management wants two assistants:

- **Ask the Wiki** (`doc_qa`). Staff ask research questions and get a short, correct
  answer from the internal knowledge base (about 2,000 encyclopedia passages). Many
  questions need two facts from two different passages.
- **Ask the Data** (`sql_qa`). Non-technical staff ask questions about five operational
  databases (schools, clinic lab results, a student club, chemistry, superheroes) in plain
  language. The assistant writes the SQL so they don't have to.

People will only use an assistant that is **right**, and that answers **in a few seconds**.
Every token also costs time on a laptop CPU.

## What the team has built so far

Two prototypes, both on the same model (Qwen3 4B), measured on the 100 dev questions of
each task:

| Prototype | How it works | Ask the Wiki | Ask the Data |
|-----------|--------------|--------------|--------------|
| `baselines/vanilla` | one search, one model call; one-shot SQL with the whole schema | F1 **0.64**, 2.2 s, 708 tokens | accuracy **0.52**, 2.1 s, 686 tokens |
| `baselines/agent` | the model calls search / SQL tools in a loop | F1 **0.33**, 3.1 s, 1,213 tokens | accuracy **0.39**, 6.4 s, 2,791 tokens |

The team expected the agent to win, because it can search twice and test its queries. It
lost on both tasks: it is slower **and** worse. Nobody has had time to find out why.

## Your mission

Take over both prototypes and ship the best assistant you can for each task:

1. **Diagnose.** Read the traces of both prototypes and explain why the agent loses. The
   hints below point at the obvious problems; finding the rest is part of the job.
2. **Improve.** Build your own harness: better tools, retrieval, prompts and control flow.
3. **Decide.** Find out when an agent is worth its extra time and when one call is enough,
   and build an assistant that uses each where it pays off.
4. **Report.** Show with numbers what each change did, in `NOTES.md`.

### Product targets

| | Ask the Wiki | Ask the Data |
|--|--------------|--------------|
| Quality | F1 ≥ 0.70 | accuracy ≥ 0.60 |

The targets set the bar for "ready to ship"; your grade comes from the continuous score
below, so going past the targets still counts. Time is not part of the score, but your
report shows it, and an assistant that takes 30 s per question would not ship.

You may not change the model. What you can change is the **harness**: the code, tools and
prompts around it.

## What is fixed

| Fixed | Value |
|-------|-------|
| Model | `qwen3:4b-instruct-2507-q4_K_M` through Ollama, temperature and seed set by the harness |
| Embeddings | `nomic-embed-text` |
| Context window | 8,192 tokens |
| Data | `data/doc_qa`, `data/sql_qa` (dev split public, test split held by the instructor) |
| Harness | everything in `harness/` |

## What you change

Everything in `submissions/<your-team>/`. Ideas, roughly from easy to hard:

**Retrieval and context**
- chunk size and what goes in a chunk (title + text, sentences, windows)
- keyword (BM25) vs vector vs hybrid search, and how you merge the results
- number of passages and how much of each you show the model
- query rewriting, or splitting a multi-hop question into two lookups
- a re-ranking step (the lab model can score passages, but that costs calls)

**Tools**
- what tools exist, how fine-grained they are, how they are named and described
- what a tool returns: a whole passage, the best sentence, a short summary, a row count
- tools that do work for the model: `lookup_entity`, `compare_dates`, `sample_rows(table)`
- caching tool results across steps or questions

**SQL**
- schema linking: show only the tables and columns that matter instead of the whole schema
- example values from columns, so the model uses `'M'` instead of `'Male'`
- validating the query before returning it (`EXPLAIN`, a test run, an empty-result check)
- one retry with the error message

**The agent loop**
- maximum steps, stopping as soon as an answer is good enough
- parallel tool calls
- a router: one cheap call (or a rule) that picks the fast path or the agent
- structured output (`json_schema=`) so the final answer is clean

**Tokens and time**
- shorter system prompts, fewer few-shot examples
- `max_tokens` set to what the answer needs
- keeping a stable prompt prefix: Ollama reuses its cache for identical prefixes, so those tokens are not recomputed and not counted

## Hints: why the agent loses

Run both prototypes and compare their traces. The agent scores about half of vanilla on Ask the Wiki and
well below it on Ask the Data, with the same model, so the model is not the problem: the agent's harness is.

These hints are the low-hanging fruit. Fixing all of them should bring the agent roughly
level with vanilla, which is where the real work starts. The targets, and the top of the
leaderboard, need your own ideas: the "What you change" list above is a menu, not a limit.

Some places to look, from easiest to hardest:

**Doc QA**
1. Compare the agent's answers with the gold answers. F1 counts every extra word against you.
2. Count the questions where the agent called no tool at all. Where did its answer come from?
3. Look at which search tool it picks, and at the `source_recall` of each baseline. Does the
   model know when each tool is better? Only the tool descriptions can tell it.
4. HotpotQA questions need two facts. How many searches does the agent usually make?

**SQL QA**
5. Most of the agent's wrong queries run without an error. Look at what it was missing when
   it wrote them: column names, example values, how tables join.
6. Find a question where the agent had a correct query and then changed it.
7. The agent returns its last query. Is that always its best one?

**Both**
8. Vanilla answers in one call. For each task, which questions actually need an agent, and
   can you tell them apart before you start?

Use `python scripts/show_trace.py <traces.jsonl> --failed` to read the failures one by one.

## The interface

Your `solution.py` defines a `Solution` class:

```python
class Solution:
    def setup(self) -> None: ...                       # once; not part of the score
    def answer(self, task: str, q: dict) -> dict: ...  # once per question; timed
```

| task | `q` contains | return |
|------|--------------|--------|
| `doc_qa` | `id`, `question` | `{"answer": "short answer", "sources": ["doc id", ...]}` |
| `sql_qa` | `id`, `question`, `evidence`, `db_id` | `{"sql": "SELECT ..."}` |

Doc ids are passage titles. `sources` is not scored, but the report shows how often it
contains the gold passages (`source_recall`), which tells you if retrieval is the problem.

Call the model with `harness.llm.chat(...)` and `harness.llm.embed(...)`. Put `@tool` from
`harness.trace` on every tool and pipeline step. Use anything in `harness.kit`.

## Scoring

For each task:

```
gate:   if quality < baseline_quality - 0.05  ->  score = 0

score = quality x (baseline_tokens / your_tokens) ^ 0.2
```

- **quality**: mean F1 (doc_qa) or execution accuracy (sql_qa). A question that errors or
  takes over 180 s counts as 0.
- **tokens**: mean prompt + completion tokens per question, over all LLM calls. Tokens are
  the same on every laptop, so no one gains or loses from their hardware.
- **baseline**: `baselines/vanilla`, numbers in `harness/baseline.json`.

Your overall score is the mean of the two task scores. Quality dominates: using half the
tokens of the baseline is worth ×1.15.

**Time is not scored.** Your report still shows it (median seconds per question, raw and
normalized to the reference machine with `harness/calibrate.py`), because it tells you
where your harness is slow. Fewer tokens usually means faster answers anyway.

## Rules

1. Do not modify anything in `harness/` or `data/`. The report contains a fingerprint of the harness.
2. Call models only through `harness.llm`. No other models, no API calls, no network during a run.
3. No hardcoded answers, gold SQL or question ids. Your code must work on questions it has not seen:
   the final ranking uses a hidden test split.
4. `setup()` must finish in under 20 minutes. It may build any index you like and cache it under your folder.
5. Run the full dev split (no `--limit`) for the report you submit.

## Submitting

1. Run `python -m harness.run submissions/<your-team>` (both tasks, full dev split).
2. Fill in `submissions/<your-team>/NOTES.md`.
3. Open a pull request that adds only `submissions/<your-team>/`, including `results/dev/`.

The instructor checks that each report matches its traces (`python -m harness.verify`),
re-runs a few questions, and updates `LEADERBOARD.md`. The final ranking runs every
submission on the hidden test split.

## Grading

| Part | Weight |
|------|--------|
| Test-split score relative to the class | 50% |
| Beats both baselines on the dev split | 20% |
| NOTES.md: measured changes, a failed idea, where the time goes | 30% |
