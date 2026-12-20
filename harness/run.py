"""Runs a submission on a task and writes its report.

    python -m harness.run submissions/my-team                 # both tasks, dev split
    python -m harness.run submissions/my-team --task doc_qa --limit 10   # quick check

Results go to <submission>/results/<split>/: one report.json for the run and
one traces/<task>.jsonl per task with every call made for every question.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from . import calibrate, config, kit, llm, scoring, trace

BASELINE_FILE = Path(__file__).with_name("baseline.json")


def harness_hash() -> str:
    """Fingerprint of the harness code, so a report shows it ran unmodified."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def load_questions(task: str, split: str) -> list[dict]:
    if split == "test":
        base = os.environ.get("RAG_LAB_TEST_DIR")
        if not base:
            sys.exit("The test split is held by the instructor. Set RAG_LAB_TEST_DIR to its folder.")
        path = Path(base) / task / "test.jsonl"
    else:
        path = config.DATA_DIR / task / f"{split}.jsonl"
    with open(path) as f:
        return [json.loads(line) for line in f]


def public_view(task: str, q: dict) -> dict:
    """What the submission sees: the question, never the gold answer."""
    keys = ("id", "question") if task == "doc_qa" else ("id", "question", "evidence", "db_id")
    return {k: q[k] for k in keys}


def load_solution(sub_dir: Path):
    path = sub_dir / "solution.py"
    if not path.exists():
        sys.exit(f"No solution.py in {sub_dir}")
    sys.path.insert(0, str(sub_dir))
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Solution()


def load_baseline() -> dict:
    return json.loads(BASELINE_FILE.read_text()) if BASELINE_FILE.exists() else {}


def run_task(sol, task: str, questions: list[dict], trace_path: Path) -> list[dict]:
    records = []
    with open(trace_path, "w") as out:
        for i, q in enumerate(questions, 1):
            trace.begin(q["id"])
            t0 = time.perf_counter()
            error, output = None, {}
            try:
                output = sol.answer(task, public_view(task, q))
            except Exception:
                error = traceback.format_exc(limit=3)[-800:]
            seconds = time.perf_counter() - t0
            t = trace.end()
            score = (
                scoring.score_doc(output, q) if task == "doc_qa" else scoring.score_sql(output, q, kit.DB_DIR)
            )
            rec = {
                "task": task,
                "qid": q["id"],
                "question": q["question"],
                "output": output,
                "seconds": round(seconds, 4),
                "error": error,
                "score": score,
                "events": t.events if t else [],
            }
            records.append(rec)
            out.write(json.dumps(rec, default=str) + "\n")
            out.flush()
            ntok = sum(e.get("prompt_tokens", 0) + e.get("completion_tokens", 0) for e in rec["events"])
            mark = "ERR" if error else f"{score['quality']:.2f}"
            print(f"  [{task} {i:>3}/{len(questions)}] {mark:>4}  {seconds:6.1f}s  {ntok:>6} tok  {q['id']}")
    return records


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission", type=Path, help="folder that contains solution.py")
    ap.add_argument("--task", choices=[*config.TASKS, "all"], default="all")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (quick checks; not a valid submission)")
    ap.add_argument("--set-baseline", action="store_true", help=argparse.SUPPRESS)  # instructor only
    args = ap.parse_args(argv)

    sys.stdout.reconfigure(line_buffering=True)  # show progress live, even when piped to a file
    sub = args.submission.resolve()
    tasks = list(config.TASKS) if args.task == "all" else [args.task]

    for m in (config.MODEL, config.EMBED_MODEL):
        if not llm.model_available(m):
            sys.exit(f"Model {m} is not in Ollama. Run: ollama pull {m}")

    print(f"Calibrating {config.MODEL} on this machine...")
    calib = calibrate.calibrate()
    print(f"  {calib['calib_seconds']}s for the fixed workload "
          f"({calib['prefill_tok_per_s']} prefill tok/s, {calib['decode_tok_per_s']} decode tok/s)")

    sol = load_solution(sub)
    print("Running setup() (not part of the score)...")
    t0 = time.perf_counter()
    if hasattr(sol, "setup"):
        sol.setup()
    setup_s = time.perf_counter() - t0
    print(f"  setup took {setup_s:.1f}s")
    if setup_s > config.SETUP_TIME_LIMIT_S:
        print(f"  WARNING: setup is over the {config.SETUP_TIME_LIMIT_S}s limit")

    out_dir = sub / "results" / args.split
    (out_dir / "traces").mkdir(parents=True, exist_ok=True)
    baseline = load_baseline()

    report = {
        "team": sub.name,
        "split": args.split,
        "partial": args.limit is not None,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": config.MODEL,
        "embed_model": config.EMBED_MODEL,
        "harness_hash": harness_hash(),
        "hardware": calib["hardware"],
        "calibration": calib,
        "setup_seconds": round(setup_s, 1),
        "tasks": {},
    }
    for task in tasks:
        qs = load_questions(task, args.split)[: args.limit]
        print(f"\n{task}: {len(qs)} questions")
        records = run_task(sol, task, qs, out_dir / "traces" / f"{task}.jsonl")
        report["tasks"][task] = scoring.summarize(records, calib, baseline.get(task))

    scores = [r["score"] for r in report["tasks"].values() if r.get("score") is not None]
    report["score"] = round(sum(scores) / len(config.TASKS), 4) if len(scores) == len(config.TASKS) else None

    if args.set_baseline:
        new = {
            t: {
                "quality": r["quality"],
                "median_normalized_s": r["time"]["median_raw_s"],
                "mean_total_tokens": r["tokens"]["mean_total"],
                "ref_calib_seconds": calib["calib_seconds"],
                "hardware": calib["hardware"],
            }
            for t, r in report["tasks"].items()
        }
        baseline = {**baseline, **new}
        BASELINE_FILE.write_text(json.dumps(baseline, indent=2) + "\n")
        for t, r in report["tasks"].items():
            r["score"] = scoring.compute_score(r, baseline.get(t))
        report["score"] = round(sum(r["score"] for r in report["tasks"].values()) / len(config.TASKS), 4)
        print(f"\nBaseline written to {BASELINE_FILE}")

    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print_summary(report)
    print(f"\nReport: {out_dir / 'report.json'}")


def print_summary(report: dict) -> None:
    print("\n" + "=" * 72)
    print(f"{'task':<8} {'quality':>8} {'median s':>9} {'norm s':>8} {'tokens':>8} {'llm':>5} {'tools':>6} {'score':>7}")
    for task, r in report["tasks"].items():
        s = "-" if r["score"] is None else f"{r['score']:.3f}"
        print(
            f"{task:<8} {r['quality']:>8.3f} {r['time']['median_raw_s']:>9.2f} {r['time']['median_normalized_s']:>8.2f} "
            f"{r['tokens']['mean_total']:>8.0f} {r['calls']['mean_llm_calls']:>5.1f} {r['calls']['mean_tool_calls']:>6.1f} {s:>7}"
        )
    if report.get("score") is not None:
        print(f"overall score: {report['score']:.3f}")
    if report["partial"]:
        print("(partial run with --limit: fine for testing, not a valid submission)")


if __name__ == "__main__":
    main()
