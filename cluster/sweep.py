"""Compare settings of the team solution on the full public dev split. Meant for the GPU cluster.

    python3 cluster/sweep.py                                   # the plan below
    python3 cluster/sweep.py --task doc_qa --variants default,reason

Each setting runs through `run_lab.py quick` (the official runner, no calibration). The summary,
with quality, tokens, the lab score and paired gains and losses against `default`, is written to
submissions/my-team/.cache/sweep-<time>/summary.md and printed at the end.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT / "submissions" / "my-team"
# Most important first, so a job that runs out of time still answers the main question.
# For sql_qa, "v7" differs from "default" only by the empty-result retry.
PLAN = [
    ("doc_qa", "default"), ("sql_qa", "default"), ("doc_qa", "v7"), ("sql_qa", "v7"),
    ("doc_qa", "reason"), ("doc_qa", "best-last"), ("doc_qa", "reason-best-last"),
    ("doc_qa", "no-fallback"), ("doc_qa", "retry-3"), ("sql_qa", "one-shot"), ("sql_qa", "no-review"),
    ("doc_qa", "passages-3"), ("doc_qa", "passages-5"), ("doc_qa", "trim"), ("doc_qa", "dense"),
    ("sql_qa", "full-schema"), ("sql_qa", "no-relational"), ("sql_qa", "no-values"), ("sql_qa", "no-plans"),
    ("doc_qa", "no-snap"), ("doc_qa", "no-polar-kinds"), ("doc_qa", "no-alias"),
    ("sql_qa", "hint-check"), ("sql_qa", "formulas"), ("sql_qa", "prune"),
]
LIMIT_S = 180  # harness.config.QUESTION_TIME_LIMIT_S


def score(quality, tokens, base):
    if quality < base["quality"] - 0.05:
        return 0.0
    return quality * (base["mean_total_tokens"] / max(tokens, 1.0)) ** 0.2


def per_question(trace_file):
    out = {}
    for line in trace_file.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        ok = not r["error"] and r["seconds"] <= LIMIT_S
        out[r["qid"]] = r["score"]["quality"] if ok else 0.0
    return out


def run_one(task, variant, limit):
    cmd = [sys.executable, str(TEAM / "run_lab.py"), "quick", "--task", task,
           "--limit", str(limit), "--variant", variant]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    seconds = time.time() - t0
    m = re.search(r"Diagnostic run only\. No calibration or submission report\. (\S.*)", proc.stdout)
    if proc.returncode or not m:
        tail = (proc.stdout[-600:] + proc.stderr[-1200:]).strip()
        return {"task": task, "variant": variant, "error": tail, "seconds": round(seconds)}
    folder = Path(m[1].strip())
    summary = json.loads((folder / "quick_summary.json").read_text(encoding="utf-8"))["tasks"][task]
    return {"task": task, "variant": variant, "folder": str(folder), "seconds": round(seconds),
            "trace": str(folder / f"{task}.jsonl"), **summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["all", "doc_qa", "sql_qa"], default="all")
    ap.add_argument("--variants", help="comma-separated names; default: the built-in plan")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--no-baselines", action="store_true",
                    help="skip the final run of both prototypes (vanilla and agent) for the diagnosis")
    args = ap.parse_args()
    if args.variants:
        names = args.variants.split(",")
        tasks = ["doc_qa", "sql_qa"] if args.task == "all" else [args.task]
        plan = [(t, v) for v in names for t in tasks]
        plan = [p for p in plan if p[1] == "default"] + [p for p in plan if p[1] != "default"]
    else:
        plan = [p for p in PLAN if args.task in ("all", p[0])]
    base = json.loads((ROOT / "harness" / "baseline.json").read_text(encoding="utf-8"))
    out_dir = TEAM / ".cache" / time.strftime("sweep-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for n, (task, variant) in enumerate(plan, 1):
        print(f"[{n}/{len(plan)}] {task} {variant} ...", flush=True)
        r = run_one(task, variant, args.limit)
        results.append(r)
        if "error" in r:
            print("   FAILED:", r["error"][-400:], flush=True)
        else:
            r["score"] = round(score(r["quality"], r["mean_tokens"], base[task]), 4)
            print(f"   quality {r['quality']:.4f}  tokens {r['mean_tokens']:.0f}  score {r['score']:.4f}  "
                  f"({r['seconds']}s)", flush=True)
        (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = ["# Sweep on the public dev split", "",
             f"Baseline (vanilla): doc_qa {base['doc_qa']['quality']} at {base['doc_qa']['mean_total_tokens']} tokens, "
             f"sql_qa {base['sql_qa']['quality']} at {base['sql_qa']['mean_total_tokens']} tokens.",
             "Score = quality x (baseline tokens / tokens)^0.2, and 0 below baseline quality - 0.05.", ""]
    for task in ("doc_qa", "sql_qa"):
        rows = [r for r in results if r["task"] == task]
        if not rows:
            continue
        ref = next((per_question(Path(r["trace"])) for r in rows if r["variant"] == "default" and "trace" in r), None)
        lines += [f"## {task}", "", "| variant | quality | tokens | score | vs default (gains/losses) | errors | median s |",
                  "|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: -r.get("score", -1)):
            if "error" in r:
                lines.append(f"| {r['variant']} | failed | | | | | |")
                continue
            paired = ""
            if ref and r["variant"] != "default":
                cur = per_question(Path(r["trace"]))
                common = ref.keys() & cur.keys()
                paired = f"+{sum(cur[q] > ref[q] for q in common)} / -{sum(cur[q] < ref[q] for q in common)}"
            lines.append(f"| {r['variant']} | {r['quality']:.4f} | {r['mean_tokens']:.0f} | {r['score']:.4f} | "
                         f"{paired} | {r['errors']} | {r['median_s']} |")
        lines.append("")
    text = "\n".join(lines)
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    print("Summary written to", out_dir / "summary.md")

    if not args.no_baselines and not args.variants:
        # Matched prototype runs for the "why the agent loses" part of NOTES.md.
        print("\nRunning both prototypes (vanilla and agent) on all dev questions ...", flush=True)
        proc = subprocess.run([sys.executable, str(TEAM / "run_lab.py"), "compare", "--limit", str(args.limit)],
                              cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        tail = proc.stdout.strip().splitlines()[-3:]
        print("compare exit code", proc.returncode, "|", " ".join(tail) or proc.stderr[-800:], flush=True)


if __name__ == "__main__":
    main()
