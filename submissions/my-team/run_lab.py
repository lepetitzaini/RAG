"""Cross-platform launcher. Stage experiments separately and publish only verified full runs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

TEAM = Path(__file__).resolve().parent
ROOT = TEAM.parents[1]
sys.path.insert(0, str(ROOT))
from harness import config, llm
from harness.run import harness_hash, load_questions

CACHE = TEAM / ".cache"
TASKS = ("doc_qa", "sql_qa")
SOURCES = ("solution.py", "sql_plans.py", "grounding.py")
V8_OFF = {"snap_choice": False, "empty_retry": False, "polar_kinds": False, "comma_alias": False}
VARIANTS = {"default": {}, "v7": dict(V8_OFF), "reason": {"reason": True}, "no-snap": {"snap_choice": False},
            "no-empty-retry": {"empty_retry": False}, "no-polar-kinds": {"polar_kinds": False},
            "best-last": {"best_last": True}, "trim": {"trim": 2}, "passages-3": {"passages": 3},
            "passages-5": {"passages": 5}, "no-fallback": {"fallback": False},
            "reason-best-last": {"reason": True, "best_last": True},
            "retry-3": {"retry_passages": 3}, "no-alias": {"comma_alias": False},
            "adaptive-dense": {"adaptive_dense": True}, "no-relational": {"relational": False}, "v6": {"relational": False, "semantic_review": False, "answer_shape": True, "retry_passages": 3, **V8_OFF}, "no-plans": {"safe_plans": False},
            "prune": {"prune": True}, "no-key-check": {"ground_keys": False},
            "no-syntax-fix": {"fix_syntax": False}, "short-retry": {"keep_evidence": False},
            "no-shape": {"answer_shape": False}, "hint-check": {"hint_check": True},
            "all-tables": {"join_focus": False}, "formulas": {"formulas": True}, "no-hint-check": {"hint_check": False}, "full-schema": {"compact": False}, "dense": {"dense": True}, "no-bridge": {"bridge": False},
            "no-values": {"sql_values": False}, "one-shot": {"retry": False, "fallback": False},
            "plain-sql": {"structured": False}, "no-repair": {"local_repair": False}, "no-review": {"review": False}}


def run(*args, cfg=None, capture=False):
    env = dict(os.environ, PYTHONUTF8="1", RAG_CFG=json.dumps(cfg or {}))
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True,
                          stdout=subprocess.PIPE if capture else None, encoding="utf-8").stdout


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def traces(folder, task):
    path = folder / "results" / "dev" / "traces" / f"{task}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify(folder):
    report = read(folder / "results/dev/report.json")
    if (report.get("partial") is not False or report["split"] != "dev" or report["team"] != TEAM.name
            or set(report["tasks"]) != set(TASKS) or report["model"] != config.MODEL
            or report["embed_model"] != config.EMBED_MODEL or report["setup_seconds"] >= config.SETUP_TIME_LIMIT_S):
        raise SystemExit("Expected a complete run of both tasks with the lab models and setup below 20 minutes.")
    for task in TASKS:
        rows = traces(folder, task)
        expected = [q["id"] for q in load_questions(task, "dev")]
        if [r["qid"] for r in rows] != expected or report["tasks"][task]["n_questions"] != len(expected):
            raise SystemExit(f"Incorrect trace coverage for {task}")
        if any(r["task"] != task for r in rows):
            raise SystemExit("Inconsistent task labels")
        if report["tasks"][task]["errors"]:
            raise SystemExit(f"Fix runtime errors in {task} before packaging. See {folder}/results/dev.")
    run("-m", "harness.verify", folder)
    return report


def diagnosis():
    # Optional matched baseline runs. Do not present class reference numbers as local measurements.
    paths = [CACHE / "comparison" / name for name in ("vanilla", "agent")]
    if not all((p / "results/dev/report.json").exists() for p in paths):
        return ""
    vanilla, agent = paths
    stats = []
    for task in TASKS:
        vr, ar = (traces(p, task) for p in paths)
        if not vr or [r["qid"] for r in vr] != [r["qid"] for r in ar]:
            return ""
        if any(r["error"] for r in ar + vr):
            return ""
        def calls(rs):
            return sum(e["type"] == "llm" for r in rs for e in r["events"]) / len(rs)
        if task == "doc_qa":
            skipped = sum(not any(e.get("name") in ("search_docs", "keyword_search")
                                  for e in r["events"]) for r in ar)
            stats.append(f"On {len(ar)} matched Wiki questions the agent averaged {calls(ar):.1f} calls vs "
                         f"{calls(vr):.1f} for vanilla and skipped search {skipped} times.")
        else:
            wrong = [r for r in ar if not r["score"]["quality"]]
            executable = sum(not r["score"].get("sql_error") for r in wrong)
            stats.append(f"On {len(ar)} SQL questions the agent made {calls(ar):.1f} calls on average. "
                         f"Of {len(wrong)} incorrect queries, {executable} ran without an SQL error.")
    return " ".join(stats)


def make_notes(folder, report, members):
    notes = (TEAM / "NOTES.md").read_text(encoding="utf-8")
    before, sep, rest = notes.partition("<!-- live -->")
    if not sep or "<!-- end -->" not in rest:
        raise SystemExit("Keep the live and end markers in NOTES.md to insert the measured results.")
    if members:
        before = "\n".join("Team members — " + members if line.startswith("Team members —") else line
                           for line in before.splitlines()) + "\n"
    lines = ["## Full dev measurements", "", "Task | Quality | Median seconds (normalized) | Mean tokens | Score",
             "---|---:|---:|---:|---:"]
    ref = read(ROOT / "harness/baseline.json")
    timing, flags = [], []
    for task in TASKS:
        r = report["tasks"][task]
        b = ref[task]
        lines.append(f"{task} vanilla → ours | {b['quality']:.3f} → {r['quality']:.3f} | "
                     f"{b['median_normalized_s']:.2f} → {r['time']['median_normalized_s']:.2f} | "
                     f"{b['mean_total_tokens']:.0f} → {r['tokens']['mean_total']:.0f} | {r['score']:.3f}")
        rows = traces(folder, task)
        sec = sum(row["seconds"] for row in rows)
        chat = [e for row in rows for e in row["events"] if e["type"] == "llm"]
        model = sum(e["seconds"] for e in chat)
        timing.append(f"{task} used {len(chat)} model calls ({model:.1f} of {sec:.1f} s), "
                      f"with {r['over_time_limit']} timeouts.")
        if r["quality"] < (0.70 if task == "doc_qa" else 0.60):
            flags.append(task)
    lines += ["", f"Overall score {report['score']:.4f}. Reference values come from harness/baseline.json.", ""]
    detail = diagnosis()
    if detail:
        lines.extend([detail, ""])
    lines.extend(["## Time breakdown", "", " ".join(timing),
                  "Next we would compare shorter prompts against the errors they introduce. "
                  "Full show_trace.py summaries are in TIMING.md.", ""])
    if flags:
        print("Below the product target:", ", ".join(flags), "— review failures before submitting.")
    return before + "<!-- live -->\n" + "\n".join(lines) + "<!-- end -->" + rest.split("<!-- end -->", 1)[1]


def publish(folder, members):
    report = verify(folder)
    if any((TEAM / f).read_bytes() != (folder / f).read_bytes() for f in SOURCES):
        raise SystemExit("Source changed during the run. Rerun with the intended version.")
    rendered = make_notes(folder, report, members)
    timing = "# Harness timing summaries\n\n"
    for t in TASKS:
        trace = folder / f"results/dev/traces/{t}.jsonl"
        summary = run("scripts/show_trace.py", trace, capture=True)
        timing += f"## {t}\n\n```text\n{summary}```\n\n"
    (folder / "TIMING.md").write_text(timing, encoding="utf-8")
    (folder / "NOTES.md").write_text(rendered, encoding="utf-8")
    files = [*SOURCES, "NOTES.md", "TIMING.md",
             "results/dev/report.json", *[f"results/dev/traces/{t}.jsonl" for t in TASKS]]
    archive = folder.parent / f"{TEAM.name}-submission.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for file in files:
            source = folder / file
            z.write(source, f"submissions/{TEAM.name}/{file}")
    for file in files:
        if file in SOURCES:
            continue
        dst = TEAM / file
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            backup = folder.parent / "previous" / file
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, backup)
        shutil.copy2(folder / file, dst)
    print("Verified full evaluation. Review NOTES.md and TIMING.md before opening the pull request.")
    print("Submission copy:", archive)


def quick(args):
    """Run a diagnostic subset with the real model and runner, without calibration."""
    import statistics
    from harness.run import load_solution, run_task
    tasks = TASKS if args.task == "all" else (args.task,)
    cfg = VARIANTS[args.variant]
    os.environ["RAG_CFG"] = json.dumps(cfg)
    folder = Path(tempfile.mkdtemp(prefix="quick-", dir=CACHE))
    print("Diagnostic run only. No calibration or submission report.", folder, flush=True)
    sol = load_solution(TEAM)
    sol.setup()
    details = {"version": "V8", "variant": args.variant, "offset": args.offset, "partial": True, "tasks": {}}
    for task in tasks:
        questions = load_questions(task, "dev")[args.offset:args.offset + (args.limit or 5)]
        if not questions:
            raise SystemExit("No questions in that range.")
        rows = run_task(sol, task, questions, folder / f"{task}.jsonl")
        quality = [r["score"]["quality"] if not r["error"] and r["seconds"] <= config.QUESTION_TIME_LIMIT_S
                   else 0 for r in rows]
        toks = [sum(e["prompt_tokens"] + e["completion_tokens"] for e in r["events"]
                    if e["type"] == "llm") for r in rows]
        summary = {"n": len(rows), "quality": round(statistics.mean(quality), 4),
                   "mean_tokens": round(statistics.mean(toks), 1),
                   "median_s": round(statistics.median(r["seconds"] for r in rows), 2),
                   "timeouts": sum(r["seconds"] > config.QUESTION_TIME_LIMIT_S for r in rows),
                   "errors": sum(bool(r["error"]) for r in rows)}
        if task == "sql_qa":
            summary["sql_errors"] = sum(bool(r["score"].get("sql_error")) for r in rows)
            summary["wrong_rows"] = sum(not r["error"] and not r["score"].get("sql_error")
                                         and not r["score"]["quality"] for r in rows)
            summary["retries"] = sum(e.get("label") == "sql retry" for r in rows for e in r["events"])
            summary["direct"] = sum(not r["error"] and not any(e["type"] == "llm" for e in r["events"])
                                    for r in rows)
        print(task, summary, flush=True)
        details["tasks"][task] = summary
    (folder / "quick_summary.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    # Keep the upload outside the team folder so it cannot enter the pull request.
    interval = f"{args.offset+1:03d}-{args.offset+len(rows):03d}"
    archive = ROOT / f"RAG_V7_{args.task}_{interval}_{args.variant}_{folder.name}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for file in sorted(folder.glob("*.json*")):
            bundle.write(file, file.name)
    print("Diagnostic ZIP:", archive)


def load_previous(archive_path):
    """Only for offline comparison. Read three files, without extracting arbitrary paths."""
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive_path) as bundle:
        sub = Path(tmp) / "old"
        root = sub / "results/dev"
        (root / "traces").mkdir(parents=True)
        paths = {"report.json", "traces/doc_qa.jsonl", "traces/sql_qa.jsonl"}
        for filename in paths:
            hits = [n for n in bundle.namelist() if n.replace(chr(92), "/").endswith("dev/"+filename)]
            if len(hits) != 1:
                raise SystemExit("Expected a complete previous dev results ZIP.")
            (root/filename).write_bytes(bundle.read(hits[0]))
        prior = read(root / "report.json")
        if prior["split"] != "dev" or set(prior["tasks"]) != set(TASKS) or prior["model"] != config.MODEL:
            raise SystemExit("The previous report must use the lab model and contain both dev tasks.")
        run("-m", "harness.verify", sub)
        return {t: traces(sub, t) for t in TASKS}


def paired(previous, folder):
    """Display differences within each task and data group, including regressions."""
    from statistics import mean

    def quality(row):
        if row["error"] or row["seconds"] > config.QUESTION_TIME_LIMIT_S:
            return 0.
        return row["score"]["quality"]

    out = ["Paired public dev results. Gains and losses count per-question changes."]
    for task in TASKS:
        prior = {r["qid"]: quality(r) for r in previous[task]}
        current = {r["qid"]: quality(r) for r in traces(folder, task)}
        rows = load_questions(task, "dev")
        assert current.keys() == prior.keys() == {q["id"] for q in rows}
        key = "type" if task == "doc_qa" else "db_id"
        for group in ["all", *sorted({q[key] for q in rows})]:
            selected = [q["id"] for q in rows if group == "all" or q[key] == group]
            a = [prior[i] for i in selected]
            b = [current[i] for i in selected]
            up = sum(y > x for x,y in zip(a,b))
            down = sum(y < x for x,y in zip(a,b))
            out.append(f"{task} {group:<24} {len(a):3}   {mean(a):.4f} -> {mean(b):.4f}   "
                       f"{up} gains, {down} losses")
    return "\n".join(out)


def evaluation_copy(folder, previous):
    """Keep the full evaluation separate from files intended for a pull request."""
    verify(folder)
    for f in SOURCES:
        if (folder/f).read_bytes() != (TEAM/f).read_bytes():
            raise SystemExit("The solution changed during evaluation. Use the staged files to reproduce it.")
    summary = paired(previous, folder) if previous else ""
    archive = ROOT / f"RAG_V7_Full_{folder.parent.name}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("report.json", "traces/doc_qa.jsonl", "traces/sql_qa.jsonl"):
            z.write(folder/"results/dev"/name, "dev/"+name)
        if summary:
            z.writestr("comparison.txt", summary+"\n")
    if summary:
        print(summary)
    print("Verified evaluation ZIP:", archive)
    print("Your team folder's official results are unchanged.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["check", "quick", "evaluate", "smoke", "compare", "experiment", "final", "verify"])
    ap.add_argument("--members", help="Full team names for final notes")
    ap.add_argument("--limit", type=int, help="Only for quick, smoke, compare or experiment")
    ap.add_argument("--task", choices=["all", *TASKS], default="all")
    ap.add_argument("--variant", choices=list(VARIANTS), default="default")
    ap.add_argument("--offset", type=int, default=0, help="Questions to skip for quick only")
    ap.add_argument("--previous", type=Path, help="Optional verified dev ZIP for paired evaluation")
    args = ap.parse_args()
    if args.previous and args.action != "evaluate":
        ap.error("--previous applies to evaluate only")
    previous = None
    if args.action == "evaluate":
        if args.limit or args.task != "all" or args.variant != "default":
            ap.error("evaluate uses both complete tasks and default settings")
        if args.previous:
            previous = load_previous(args.previous.resolve())
    if args.offset < 0 or (args.offset and args.action != "quick"):
        ap.error("--offset is nonnegative and applies only to quick")
    if args.action == "check":
        run(TEAM / "diagnostics.py")
        run(TEAM / "transfer_checks.py")
        return
    if args.action == "verify":
        verify(TEAM)
        return
    if args.limit is not None and args.limit <= 0:
        ap.error("Use a positive limit")
    if args.action == "final":
        if args.limit or args.task != "all" or args.variant != "default":
            ap.error("Final always evaluates both complete tasks with defaults.")
        if not (args.members or "").strip() and "[enter full names]" in (TEAM / "NOTES.md").read_text(encoding="utf-8"):
            ap.error("Supply --members with the real team names, or fill in the first line of NOTES.md.")
    if args.action == "compare" and (args.task != "all" or args.variant != "default"):
        ap.error("compare uses both tasks and the supplied baseline settings")
    if harness_hash() != "19b843d7c196c2c0":
        print("Warning: harness bytes differ from the original lab ZIP. Check line endings and instructor version.")
    try:
        for model in (config.MODEL, config.EMBED_MODEL):
            if not llm.model_available(model):
                raise SystemExit("Download the required model with ollama pull " + model)
    except OSError as exc:
        raise SystemExit("Open Ollama locally and retry. " + str(exc)) from None
    CACHE.mkdir(exist_ok=True)
    if args.action == "quick":
        quick(args)
        return
    if args.action == "compare":
        # Keep incomplete comparisons out of the submission and previous results.
        stage = Path(tempfile.mkdtemp(dir=CACHE, prefix="comparison-"))
        for name in ("vanilla", "agent"):
            sub = stage / name
            sub.mkdir()
            shutil.copy2(ROOT / "baselines" / name / "solution.py", sub)
            run("-m", "harness.run", sub, "--limit", args.limit or 5)
        dest = CACHE / "comparison"
        if dest.exists():
            dest.rename(stage / "previous")
        dest.mkdir()
        for name in ("vanilla", "agent"):
            (stage / name).rename(dest / name)
        print(diagnosis())
        return
    stage = Path(tempfile.mkdtemp(dir=CACHE, prefix=args.action+"-"))
    sub = stage / TEAM.name
    sub.mkdir()
    for f in SOURCES:
        shutil.copy2(TEAM / f, sub)
    cfg = VARIANTS[args.variant]
    (stage / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    cmd = ["-m", "harness.run", sub, "--task", args.task]
    if args.action not in ("final", "evaluate"):
        cmd.extend(["--limit", args.limit or 5])
    print("Run folder:", sub, flush=True)
    run(*cmd, cfg=cfg)
    if args.action == "final":
        publish(sub, args.members)
    elif args.action == "evaluate":
        evaluation_copy(sub, previous)
    else:
        print("Experimental results only. Official output is unchanged.")


if __name__ == "__main__":
    main()
