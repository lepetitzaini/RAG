"""Instructor check: does a submitted report match its traces?

    python -m harness.verify submissions/team-07            # dev split
    python -m harness.verify submissions/team-07 --rerun 5  # also re-run 5 questions here

It re-scores every answer in the traces against the gold data, recomputes the
report from the traces alone, and compares it with the submitted report.json.
With --rerun it runs a few questions again on your machine and compares the
answers and token counts with the submitted traces.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from . import kit, scoring, trace
from .run import harness_hash, load_baseline, load_questions, load_solution, public_view


def _close(a, b, tol=0.02) -> bool:
    if a is None or b is None:
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", type=Path)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--rerun", type=int, default=0, help="re-run N random questions per task")
    args = ap.parse_args(argv)

    res = args.submission / "results" / args.split
    report = json.loads((res / "report.json").read_text())
    problems = []

    if report["harness_hash"] != harness_hash():
        problems.append(f"harness hash {report['harness_hash']} != current {harness_hash()} (modified harness?)")
    if report.get("partial"):
        problems.append("report comes from a partial run (--limit)")

    baseline = load_baseline()
    for task, rep in report["tasks"].items():
        gold = {q["id"]: q for q in load_questions(task, args.split)}
        records = [json.loads(l) for l in open(res / "traces" / f"{task}.jsonl")]
        if {r["qid"] for r in records} != set(gold):
            problems.append(f"{task}: traces do not cover exactly the {len(gold)} questions of the split")
        for r in records:
            q = gold.get(r["qid"])
            if q:
                r["score"] = scoring.score_doc(r["output"], q) if task == "doc_qa" else scoring.score_sql(r["output"], q, kit.DB_DIR)
        again = scoring.summarize(records, report["calibration"], baseline.get(task))
        for key, a, b in [
            ("quality", rep["quality"], again["quality"]),
            ("median_raw_s", rep["time"]["median_raw_s"], again["time"]["median_raw_s"]),
            ("mean_total_tokens", rep["tokens"]["mean_total"], again["tokens"]["mean_total"]),
            ("score", rep["score"], again["score"]),
        ]:
            if not _close(a, b, 0.001):
                problems.append(f"{task}: {key} in report = {a}, recomputed from traces = {b}")
        # sanity: time spent in LLM calls cannot exceed the question's wall-clock time
        for r in records:
            llm_s = sum(e["seconds"] for e in r["events"] if e["type"] == "llm")
            if llm_s > r["seconds"] * 1.05 + 0.5:
                problems.append(f"{task} {r['qid']}: LLM time {llm_s:.1f}s > wall time {r['seconds']:.1f}s")
        print(f"{task}: quality {again['quality']:.3f}, score {again['score']}")

        if args.rerun:
            sol = load_solution(args.submission.resolve())
            if hasattr(sol, "setup"):
                sol.setup()
            for r in random.sample(records, min(args.rerun, len(records))):
                q = gold[r["qid"]]
                trace.begin(q["id"])
                out = sol.answer(task, public_view(task, q))
                ev = trace.end().events
                tok_now = sum(e.get("completion_tokens", 0) for e in ev)
                tok_then = sum(e.get("completion_tokens", 0) for e in r["events"])
                same = json.dumps(out, sort_keys=True, default=str) == json.dumps(r["output"], sort_keys=True, default=str)
                flag = "ok" if same and _close(tok_now, tok_then, 0.25) else "DIFFERENT"
                print(f"  rerun {r['qid']}: output {'same' if same else 'changed'}, "
                      f"completion tokens {tok_then} -> {tok_now}  [{flag}]")

    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  -", p)
        return 1
    print("\nReport matches its traces.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
