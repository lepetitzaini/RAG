# RAG Harness Lab

Your company's data cannot leave its machines, so its assistants must run on a small
local model on ordinary laptops. Two prototypes exist, a vanilla RAG and an agent, and
the agent is losing. Your job: find out why, and ship assistants that are **right and fast**.

Everyone gets the same model (Qwen3 4B, running locally with Ollama), the same data
and the same scoring. What you change is everything around the model: the tools it
calls, how you retrieve, when you call the model at all, and how much text you feed it.
Your score combines answer quality with the tokens used; time is reported but not scored.
The full brief is in [LAB.md](LAB.md).

There are two tasks:

| Task | Question | You return | Quality metric |
|------|----------|------------|----------------|
| **doc_qa** | Multi-hop questions about Wikipedia (HotpotQA), over a corpus of ~2,000 passages | a short answer and the passages you used | F1 against the gold answer |
| **sql_qa** | Questions about 5 SQLite databases (BIRD mini-dev) | one SQL query | execution accuracy: same rows as the gold query |

The assignment, rules and scoring are in **[LAB.md](LAB.md)**.

## Setup (about 10 minutes)

You need Python 3.10+ and about 4 GB of free disk. No GPU, no Docker.

1. Install Ollama from https://ollama.com and pull the two models:

   ```bash
   ollama pull qwen3:4b-instruct-2507-q4_K_M
   ollama pull nomic-embed-text
   ```

2. Install the one Python dependency:

   ```bash
   pip install -r requirements.txt
   ```

3. Check that everything works with a 5-question run of the baseline:

   ```bash
   python -m harness.run baselines/vanilla --limit 5
   ```

   The first run embeds the corpus (1–3 minutes), then caches it.

## Workflow

```bash
cp -r submissions/_template submissions/<your-team>        # start from the template or a baseline
python -m harness.run submissions/<your-team> --task doc_qa --limit 10   # iterate fast
python scripts/show_trace.py submissions/<your-team>/results/dev/traces/doc_qa.jsonl
python -m harness.run submissions/<your-team>                 # full dev run = your submission
```

Then open a pull request that adds only `submissions/<your-team>/`.

## Repository layout

```
harness/            fixed: model access, tracing, calibration, scoring, runner (do not modify)
  run.py            python -m harness.run <submission>
  llm.py            chat() and embed(): the only way to call the model
  trace.py          @tool decorator and per-question traces
  kit.py            helpers you may use: corpus loading, BM25, top-k, schema, SQL runner
  calibrate.py      measures your machine so times are comparable
  scoring.py        quality metrics and the score
  verify.py         instructor check that a report matches its traces
  leaderboard.py    builds LEADERBOARD.md
baselines/
  vanilla/          one retrieval + one LLM call; one-shot SQL. The reference score.
  agent/            naive tool-calling agent for both tasks
data/
  doc_qa/           corpus.jsonl + dev.jsonl
  sql_qa/           dbs/*.sqlite + dev.jsonl
scripts/
  show_trace.py     where did the time go?
submissions/
  _template/        copy this
```

## Data sources

- **doc_qa**: 200 questions and their passages from the HotpotQA distractor validation set
  (Yang et al., 2018), CC BY-SA 4.0.
- **sql_qa**: questions and databases from BIRD mini-dev (Li et al., 2023), CC BY-SA 4.0. Five
  databases are included: `california_schools`, `superhero`, `student_club`, `toxicology`,
  `thrombosis_prediction`.

The instructor builds `data/` from the original files with a private script.
