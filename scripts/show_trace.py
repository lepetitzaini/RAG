"""Shows where the time and tokens went, question by question.

    python scripts/show_trace.py submissions/my-team/results/dev/traces/doc_qa.jsonl
    python scripts/show_trace.py <traces.jsonl> --qid 5a7b2a2255429927d897bf4c   # one question, step by step
    python scripts/show_trace.py <traces.jsonl> --worst 10                         # 10 slowest questions
    python scripts/show_trace.py <traces.jsonl> --failed                           # wrong answers only

You may change this script as you like; it is not part of the harness.
"""

from __future__ import annotations

import argparse
import collections
import json


def bar(seconds: float, total: float, width: int = 30) -> str:
    n = int(round(width * seconds / total)) if total else 0
    return "#" * n + "." * (width - n)


def show_one(r: dict) -> None:
    print(f"\n=== {r['qid']}  quality={r['score']['quality']:.2f}  {r['seconds']:.2f}s")
    print(f"Q: {r['question']}")
    print(f"A: {json.dumps(r['output'], ensure_ascii=False)[:300]}")
    if r.get("error"):
        print(f"ERROR: {r['error']}")
    prev = 0.0
    for e in r["events"]:
        start = e["t_end"] - e["seconds"]
        gap = start - prev
        if gap > 0.05:
            print(f"   {'(your code)':<28} {gap:6.2f}s  {bar(gap, r['seconds'])}")
        if e["type"] == "llm":
            what = f"llm {e.get('label') or ''}".strip()
            detail = f"{e['prompt_tokens']:>5} in / {e['completion_tokens']:>4} out"
        elif e["type"] == "tool":
            what = f"tool {e['name']}"
            detail = f"{e['output_chars']:>6} chars out" + (f"  ERROR {e['error']}" if e.get("error") else "")
        else:
            what = f"embed {e.get('label') or ''}".strip()
            detail = f"{e['n_texts']} texts"
        print(f"   {what:<28} {e['seconds']:6.2f}s  {bar(e['seconds'], r['seconds'])}  {detail}")
        prev = e["t_end"]


def summary(records: list[dict]) -> None:
    by_kind: dict[str, float] = collections.defaultdict(float)
    count: collections.Counter = collections.Counter()
    for r in records:
        for e in r["events"]:
            key = e["type"] if e["type"] != "tool" else f"tool:{e['name']}"
            by_kind[key] += e["seconds"]
            count[key] += 1
    total = sum(r["seconds"] for r in records)
    accounted = sum(by_kind.values())
    print(f"{len(records)} questions, {total:.1f}s total, mean quality "
          f"{sum(r['score']['quality'] for r in records) / max(1, len(records)):.3f}\n")
    print(f"{'where the time went':<30} {'seconds':>8} {'share':>6} {'calls':>6}")
    for key, s in sorted(by_kind.items(), key=lambda kv: -kv[1]):
        print(f"{key:<30} {s:>8.1f} {100 * s / total:>5.1f}% {count[key]:>6}")
    other = total - accounted
    print(f"{'(your code, outside calls)':<30} {other:>8.1f} {100 * other / total:>5.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("--qid")
    ap.add_argument("--worst", type=int)
    ap.add_argument("--failed", action="store_true")
    a = ap.parse_args()
    records = [json.loads(line) for line in open(a.traces)]
    if a.qid:
        records = [r for r in records if r["qid"] == a.qid]
    elif a.failed:
        records = [r for r in records if r["score"]["quality"] < 0.5]
    elif a.worst:
        records = sorted(records, key=lambda r: -r["seconds"])[: a.worst]
    else:
        summary(records)
        return
    for r in records:
        show_one(r)


if __name__ == "__main__":
    main()
