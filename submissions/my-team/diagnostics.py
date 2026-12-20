"""Standalone offline tests. Never imported by the evaluated solution.

No model score or harness report is generated here. References are used only for
offline evaluation. The evaluated solution has no access to these checks.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

TEAM = Path(__file__).resolve().parent
sys.path.insert(0, str(TEAM.parents[1]))
os.environ.pop("RAG_CFG", None)
from harness import kit, llm, trace
from harness.run import load_questions, load_solution, public_view
from harness.scoring import run_sql


def retrieval(wiki, module):
    questions = load_questions("doc_qa", "dev")
    result = {}
    defaults = module["CFG"].copy()
    try:
        for label, title, graph, k in [
            ("BM25", False, False, 4),
            ("+ titles", True, False, 4),
            ("+ links", True, True, 4),
            ("two only", True, True, 2),
            ("adaptive", True, True, None)]:
            module["CFG"].update(title_match=title, bridge=graph)
            recall, both, counts, lengths = [], 0, [], []
            for q in questions:
                text = public_view("doc_qa", q)["question"].strip()
                ranked = wiki.retrieve(text)
                ids = ranked[:k] if k else wiki.select(text, ranked)
                used = {wiki.docs[i]["id"] for i in ids}
                targets = set(q["gold_titles"])
                recall.append(len(used & targets) / len(targets))
                both += int(targets <= used)
                counts.append(len(ids))
                lengths.append(len(wiki.passages(ids).split()))
            result[label] = dict(recall=statistics.mean(recall), all_sources=both,
                                 words=round(statistics.mean(lengths), 1), two=counts.count(2))
            print(label, result[label])
    finally:
        module["CFG"].update(defaults)
    return result


def sql_roundtrip(sol):
    """Isolated parser/validation regression. Never use this count as accuracy."""
    qs = load_questions("sql_qa", "dev")
    before, after = [], []
    for q in qs:
        db = sol.dbs[q["db_id"]]
        data = public_view("sql_qa", q)
        before.append(len(kit.schema_sql(db.name)))
        after.append(len(db.context(data["question"], data["evidence"])))
        expected = q["sql"]
        sql, error = db.candidate(json.dumps({"sql": expected}))
        assert not error, (error, sql)
        assert sql == expected.strip().removesuffix(";").strip(), "SQL was unexpectedly changed"
        revised = db.finalize_sql(data["question"], data["evidence"], sql, error)
        if revised != sql:
            path = kit.db_path(db.name)
            assert set(run_sql(path, revised)) == set(run_sql(path, sql)), "Postprocessing changed reference rows"
    print(f"Parser and execution check passed for {len(qs)} reference queries.")
    print(f"Mean schema context, characters: full DDL {statistics.mean(before):.1f}, compact {statistics.mean(after):.1f}")


def routing(sol):
    """Simulate model replies to exercise the router on synthetic inputs."""
    def run(task, question, replies, n):
        with patch.object(llm, "chat", side_effect=[SimpleNamespace(content=s) for s in replies]) as chat:
            trace.begin("offline")
            try:
                out = sol.answer(task, question)
            finally:
                recorded = trace.end()
            assert chat.call_count == n
            assert any(e["type"] == "tool" for e in recorded.events)
            if task == "sql_qa":
                assert chat.call_args.kwargs["json_schema"]["required"] == ["sql"]
            return out

    q = {"question": "Are two mountains mentioned?", "id": "offline"}
    assert run("doc_qa", q, ["Yes, indeed."], 1)["answer"] == "yes"
    out = run("doc_qa", q, ["SEARCH: river", "No."], 2)
    assert out["answer"] == "no" and len(set(out["sources"])) == len(out["sources"])
    data = {"db_id": "superhero", "question": "Check a constant", "evidence": "", "id": "offline"}
    # V8: an empty result gets one retry; the original stays unless the retry returns rows.
    assert run("sql_qa", data, ['{"sql":"SELECT 1 WHERE 0"}', '{"sql":"SELECT 1 WHERE 0"}'], 2)["sql"] == "SELECT 1 WHERE 0"
    assert run("sql_qa", data, ['{"sql":"SELECT 1 WHERE 0"}', '{"sql":"SELECT 5"}'], 2)["sql"] == "SELECT 5"
    assert run("sql_qa", data, ['{"sql":"SELECT 0"}', '{"sql":"SELECT broken"}'], 2)["sql"] == "SELECT 0"
    assert run("sql_qa", data, ['{"sql":"SELECT unknown_column"}', '{"sql":"SELECT 3"}'], 2)["sql"] == "SELECT 3"
    ordered = dict(data, question="List colours in ascending order")
    wrong_order = '{"sql":"SELECT colour FROM colour ORDER BY colour DESC"}'
    right_order = '{"sql":"SELECT colour FROM colour ORDER BY colour ASC"}'
    assert run("sql_qa", ordered, [wrong_order], 1)["sql"].endswith(" ASC")
    unordered = "SELECT colour FROM colour"
    assert run("sql_qa", ordered, [unordered, right_order], 2)["sql"].endswith(" ASC")
    assert run("sql_qa", ordered, [unordered, "SELECT broken"], 2)["sql"] == unordered
    bad_cast = "SELECT CAST(strftime('%Y','2011-01-01') AS INTEGER')"
    corrected = run("sql_qa", data, [bad_cast], 1)["sql"]
    assert kit.run_query("superhero", corrected)[1] == [(2011,)]
    pair = {"question": "Who arrived first, Kim or Elena?"}
    assert run("doc_qa", pair, ["Elena arrived first."], 1)["answer"] == "Elena"
    # V8: a clear pick is returned exactly as the question writes it (the HotpotQA gold form).
    assert run("doc_qa", pair, ["Elena Garcia"], 1)["answer"] == "Elena"
    assert run("doc_qa", pair, ["Someone else"], 1)["answer"] == "Someone else"
    dated = dict(data, evidence="use current_timestamp")
    assert run("sql_qa", dated, ["SELECT 1999", "SELECT CURRENT_DATE"], 2)["sql"] == "SELECT CURRENT_DATE"
    assert run("sql_qa", data, ['{"sql":', '{"sql":"SELECT 4"}'], 2)["sql"] == "SELECT 4"
    db = sol.dbs["superhero"]
    case = "SELECT c.id FROM colour c WHERE c.colour='bLuE'"
    fixed = run("sql_qa", data, [json.dumps({"sql": case})], 1)["sql"]
    assert "'Blue'" in fixed and kit.run_query(db.name, fixed)[1]
    changed, error = db.candidate("SELECT superhero.`full name` FROM superhero LIMIT 1")
    assert not error and "full_name" in changed
    assert db.candidate("SELECT superhero.no_such_name FROM superhero")[1]
    dt = "SELECT YEAR('2011-05-06'), YEAR(NOW()), 'YEAR(x)'"
    fixed = run("sql_qa", data, [json.dumps({"sql": dt})], 1)["sql"]
    row = run_sql(kit.db_path(db.name), fixed)[0]
    assert row[0] == 2011 and row[2] == "YEAR(x)"
    assert db.candidate("SELECT 'two  spaces';")[0] == "SELECT 'two  spaces'"
    assert db.candidate("WITH a(x) AS (SELECT 1) SELECT x FROM a")[1] == ""
    assert db.candidate("SELECT 1; SELECT 2")[1]
    assert db.candidate("DELETE FROM colour")[1]
    assert db.candidate("with irrelevant prose about SQL")[0] == ""
    assert db.candidate('Here is SQL\n```sql\nSELECT 3;\n```')[0] == "SELECT 3"
    assert db.candidate("SELECT colour FROM colour WHERE colour LIKE 'bLuE'")[0].endswith("'bLuE'")
    print("Routing, SQL safety, formatting, case and date regression tests passed.")


def schema_coverage(sol):
    """Check the shortened schema against actual column reads. Offline only."""
    import sqlite3
    from contextlib import closing
    from harness.scoring import score_sql
    rows = load_questions("sql_qa", "dev")
    scope, solved, routed = 0, 0, 0
    plan = sol.setup.__globals__["aggregate_plan"]
    for q in rows:
        meta = sol.dbs[q["db_id"]]
        text, hint = q["question"], q["evidence"]
        schema = meta.context(text, hint)
        exposed = set()
        for t, cols in meta.tables.items():
            line = next((s for s in schema.splitlines() if s.startswith(t+"(")), "")
            names = line[len(t)+1:-1].split(",")
            exposed.update((t, c) for c in cols if c in names or f'"{c}"' in names)
        used = set()
        def record(action, table, column, db_name, source):
            if action == sqlite3.SQLITE_READ and column and table:
                used.add((table, column))
            return sqlite3.SQLITE_OK
        with closing(kit.connect(meta.name)) as conn:
            conn.set_authorizer(record)
            conn.execute("EXPLAIN " + q["sql"])
        scope += int(used <= exposed)
        generated = plan(meta, text, hint)
        if generated:
            routed += 1
            solved += int(score_sql({"sql": generated}, q, kit.DB_DIR)["quality"])
    print(f"Shortened schemas exposing every reference column: {scope}/{len(rows)}")
    print(f"Direct aggregate and min/max plans: {routed} triggered, {solved} matched reference rows.")


def replay(sol, path):
    """Replay a saved V2 smoke archive as an offline regression test only."""
    import zipfile
    from harness import scoring
    with zipfile.ZipFile(path) as archive:
        for task in ("doc_qa", "sql_qa"):
            questions = {q["id"]: q for q in load_questions(task, "dev")}
            source = next(n for n in archive.namelist() if n.endswith(f"traces/{task}.jsonl"))
            before, after = [], []
            for line in archive.read(source).splitlines():
                row = json.loads(line)
                q = questions[row["qid"]]
                replies = [e["output"] for e in row["events"] if e["type"] == "llm"]
                if any(v.endswith(" chars]") for v in replies):
                    if task == "sql_qa" and len(replies) == 1:
                        # The event preview is truncated, but the complete answer survives.
                        replies = [json.dumps(row["output"])]
                    else:
                        raise SystemExit("Missing complete replies for replay.")
                with patch.object(llm, "chat", side_effect=[SimpleNamespace(content=v) for v in replies]):
                    try:
                        result = sol.answer(task, public_view(task, q))
                    except StopIteration:
                        raise SystemExit("Replay needs a new model call. Use quick instead.") from None
                def measure(output):
                    if task == "doc_qa":
                        return scoring.score_doc(output, q)["quality"]
                    return scoring.score_sql(output, q, kit.DB_DIR)["quality"]
                before.append(measure(row["output"]))
                after.append(measure(result))
                print(row["qid"], f"{before[-1]:.3f} -> {after[-1]:.3f}")
            print(f"Reused V2 replies, {task}: {statistics.mean(before):.4f} -> {statistics.mean(after):.4f}")
    print("Offline regression only. No live generation, timing or official score.")


def test_sql_changes(sol):
    """Synthetic questions. No evaluation examples or stored answers."""
    mod = sol.setup.__globals__
    db = sol.dbs["student_club"]
    q, hint = "How many members hold this position?", "position = 'Treasurer'"
    base = "SELECT COUNT(*) FROM member m WHERE m.position='Treasurer'"
    extra = base.replace(" WHERE", " JOIN income i ON i.link_to_member=m.member_id WHERE")
    assert db.finalize_sql(q, hint, extra, "") == extra
    with patch.dict(mod["CFG"], {"prune": True}):
        assert db.finalize_sql(q, hint, extra, "") == base
    for safe in [extra.replace("JOIN", "LEFT JOIN"),
                 extra.replace("COUNT(*)", "COUNT(i.income_id)"),
                 extra + " AND i.amount>3", extra + " GROUP BY m.position",
                 extra.replace("=m.member_id", "=m.member_id AND i.amount>3")]:
        assert db.finalize_sql(q, hint, safe, "") == safe
    assert db.finalize_sql(q + " Include income.", hint, extra, "") == extra
    assert db.finalize_sql("How many members without payments?", hint, extra, "") == extra
    ratio = "SELECT 100.0 * SUM(spent) / SUM(amount) AS share FROM budget"
    assert db.finalize_sql("What is the ratio?", "", ratio, "").startswith("SELECT 1.0 *")
    assert db.finalize_sql("What percentage?", "", ratio, "") == ratio
    names = sol.dbs["california_schools"]
    raw = r'SELECT f.`\"School Code\"` FROM frpm f'
    assert names.candidate(raw) == ('SELECT f."School Code" FROM frpm f', "")
    text = "Which member has the highest expense?"
    evidence = "member refers to first_name; highest expense means MAX(cost)"
    sql = db.direct(text, evidence)
    assert sql and "JOIN" in sql and "DESC LIMIT 1" in sql and not db.check(sql)[0]
    assert not db.direct("Which member has the highest expense per month?", evidence)
    assert not db.direct(text, evidence.replace("cost", "nonexistent_field"))
    assert not db.direct("What percentage?", "DIVIDE(SUM(position='unknown_value'), COUNT(member_id))")
    assert not db.direct("What percentage?", "DIVIDE(SUM(position='Member'), COUNT(member_id)) WHERE zip > 0")
    assert not mod["unique_path"](sol.dbs["superhero"], "superhero", "colour")
    print("Join, ratio, quoted identifier and fallback tests passed.")


def replay_quick(sol, paths):
    """Score saved final SQL with local rules. No new model responses or timings."""
    import zipfile
    from harness.scoring import score_sql
    questions = {q["id"]: q for q in load_questions("sql_qa", "dev")}
    seen = set()
    old = now = gained = lost = expired = 0
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            records = archive.read("sql_qa.jsonl").splitlines()
        for line in records:
            row = json.loads(line)
            key = row["qid"]
            q = questions[key]
            if key in seen or q["question"] != row["question"] or row["task"] != "sql_qa":
                raise SystemExit(f"Unexpected or repeated question {key}")
            seen.add(key)
            db = sol.dbs[q["db_id"]]
            text, hint = q["question"], q["evidence"]
            original = row["output"].get("sql", "")
            plan = db.direct(text, hint)
            if not plan:
                sql, err = db.candidate(original)
                plan = db.finalize_sql(text, hint, sql, err)
            a = int(score_sql({"sql": original}, q, kit.DB_DIR)["quality"])
            b = int(score_sql({"sql": plan}, q, kit.DB_DIR)["quality"])
            if a != b:
                print(key, a, "->", b, "(old timeout)" if row["seconds"] > 180 else "")
            gained += int(b > a)
            lost += int(b < a)
            old += a
            now += b
            expired += int(row["seconds"] > 180)
    print(f"Saved SQL result matches only: {old}/{len(seen)} -> {now}/{len(seen)}. "
          f"Gains {gained}, losses {lost}. Prior timeouts {expired}.")
    print("No new model calls. This comparison ignores time limits and cannot predict live performance.")


def main():
    if not __debug__:
        raise SystemExit("Run without -O so checks are active.")
    sol = load_solution(TEAM)
    start = time.perf_counter()
    with patch.object(llm, "_post", side_effect=AssertionError("Unexpected model request")):
        sol.setup()
        print(f"Setup {time.perf_counter()-start:.2f} s, {len(sol.wiki.docs)} passages, {len(sol.dbs)} databases")
        retrieval(sol.wiki, sol.setup.__globals__)
        sql_roundtrip(sol)
        schema_coverage(sol)
        routing(sol)
        test_sql_changes(sol)
        if len(sys.argv) >= 3 and sys.argv[1] == "--replay-quick":
            replay_quick(sol, sys.argv[2:])
        if len(sys.argv) == 3 and sys.argv[1] == "--replay":
            replay(sol, sys.argv[2])
    print("Offline tests complete. Run the official harness for answer quality and tokens.")


if __name__ == "__main__":
    main()
