"""Quality metrics, the per-run report and the final score."""

from __future__ import annotations

import collections
import re
import sqlite3
import statistics
import string
import time
from pathlib import Path

from . import config

# ---------------------------------------------------------------- doc_qa


def normalize_answer(s: str) -> str:
    """HotpotQA / SQuAD normalisation: lower case, no punctuation, no articles."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_em(pred: str, gold: str) -> tuple[float, float]:
    p, g = normalize_answer(pred), normalize_answer(gold)
    em = float(p == g)
    # yes/no/noanswer must match exactly, as in the official HotpotQA script
    if p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer"):
        return em, em
    pt, gt = p.split(), g.split()
    common = collections.Counter(pt) & collections.Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0, em
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec), em


def score_doc(output: dict, gold: dict) -> dict:
    answer = str(output.get("answer", "")) if isinstance(output, dict) else ""
    f1, em = f1_em(answer, gold["answer"])
    sources = output.get("sources", []) if isinstance(output, dict) else []
    gold_titles = set(gold["gold_titles"])
    recall = len(gold_titles & set(map(str, sources or []))) / len(gold_titles) if gold_titles else 0.0
    return {"quality": f1, "em": em, "source_recall": recall}


# ---------------------------------------------------------------- sql_qa


def run_sql(db_path: Path, sql: str, timeout_s: float = 30.0) -> list[tuple]:
    """Run a query read-only, aborting it after `timeout_s` seconds."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def score_sql(output: dict, gold: dict, db_dir: Path) -> dict:
    sql = str(output.get("sql", "")) if isinstance(output, dict) else ""
    db = db_dir / f"{gold['db_id']}.sqlite"
    if not sql.strip():
        return {"quality": 0.0, "sql_error": "empty"}
    try:
        pred = run_sql(db, sql)
    except Exception as exc:
        return {"quality": 0.0, "sql_error": f"{type(exc).__name__}: {exc}"[:200]}
    want = run_sql(db, gold["sql"])
    # BIRD execution accuracy: same set of result rows
    return {"quality": float(set(pred) == set(want)), "sql_error": None}


# ---------------------------------------------------------------- report


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, round(q * (len(values) - 1))))
    return values[idx]


def summarize(records: list[dict], calib: dict, baseline: dict | None) -> dict:
    """Builds the report for one task from its per-question trace records."""
    n = len(records)
    ref = (baseline or {}).get("ref_calib_seconds") or calib["calib_seconds"]
    factor = ref / calib["calib_seconds"]

    def events(r, kind):
        return [e for e in r["events"] if e["type"] == kind]

    qualities, raw, prompt_t, compl_t, llm_calls, tool_calls = [], [], [], [], [], []
    tool_counter: collections.Counter = collections.Counter()
    tool_seconds = []
    extra = collections.defaultdict(list)
    for r in records:
        s = r["score"]
        ok = r["seconds"] <= config.QUESTION_TIME_LIMIT_S and not r.get("error")
        qualities.append(s["quality"] if ok else 0.0)
        for key in ("em", "source_recall"):
            if key in s:
                extra[key].append(s[key])
        raw.append(r["seconds"])
        llm = events(r, "llm")
        prompt_t.append(sum(e["prompt_tokens"] for e in llm))
        compl_t.append(sum(e["completion_tokens"] for e in llm))
        llm_calls.append(len(llm))
        tools = events(r, "tool")
        tool_calls.append(len(tools))
        tool_seconds.append(sum(e["seconds"] for e in tools))
        tool_counter.update(e["name"] for e in tools)

    total_tokens = [p + c for p, c in zip(prompt_t, compl_t)]
    mean = lambda xs: round(statistics.fmean(xs), 4) if xs else 0.0  # noqa: E731
    report = {
        "n_questions": n,
        "quality": mean(qualities),
        **{k: mean(v) for k, v in extra.items()},
        "errors": sum(1 for r in records if r.get("error")),
        "over_time_limit": sum(1 for r in records if r["seconds"] > config.QUESTION_TIME_LIMIT_S),
        "time": {
            "median_raw_s": round(statistics.median(raw), 3) if raw else 0.0,
            "p90_raw_s": round(_pct(raw, 0.9), 3),
            "total_raw_s": round(sum(raw), 1),
            "median_normalized_s": round(statistics.median(raw) * factor, 3) if raw else 0.0,
            "normalization_factor": round(factor, 4),
            "mean_tool_s": mean(tool_seconds),
        },
        "tokens": {
            "mean_prompt": mean(prompt_t),
            "mean_completion": mean(compl_t),
            "mean_total": mean(total_tokens),
        },
        "calls": {
            "mean_llm_calls": mean(llm_calls),
            "mean_tool_calls": mean(tool_calls),
            "tool_usage": dict(tool_counter.most_common()),
        },
    }
    report["score"] = compute_score(report, baseline)
    return report


def compute_score(report: dict, baseline: dict | None) -> float | None:
    """score = quality x tokens, with a quality gate. Time is reported, not scored. See LAB.md."""
    if not baseline:
        return None
    q = report["quality"]
    if q < baseline["quality"] - config.QUALITY_GATE_MARGIN:
        return 0.0
    tok = max(report["tokens"]["mean_total"], 1.0)
    cost = (baseline["mean_total_tokens"] / tok) ** config.TOKEN_EXPONENT
    return round(q * cost, 4)
