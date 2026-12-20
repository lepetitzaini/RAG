"""Independent tests on generated records. Never imported by solution.py.

Run with --live for an extra, unofficial model test. Only the synthetic
fixtures are redirected here. Calls use the unmodified harness.llm.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path
import random
import sqlite3
import statistics
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from harness import kit, llm, scoring, trace
from harness.run import load_solution


def setup_case(folder, seed, index):
    """Each case uses new values, shuffled columns, decoys and different names."""
    rng = random.Random(seed + 1009 * index)
    primary, child, key, status, measure, group = [
        ("parcels", "scans", "barcode", "destination", "weight (kg)", "depot"),
        ("instruments", "repairs", "serial", "location", "cost (USD)", "category"),
        ("ships", "visits", "registration", "port", "length (m)", "fleet"),
    ][index]
    db_name = f"example_{index}"
    rows = [(f"{rng.choice('RST')}{rng.randrange(10000,99999)}-{k}",
             f"Place{rng.randrange(500)}_{k}", 3*k+2, "Blue" if k%2 == 0 else "Gold") for k in range(7)]
    rng.shuffle(rows)
    fields = [f"{key} TEXT PRIMARY KEY", f"{status} TEXT", f'"{measure}" INTEGER', f"{group} TEXT"]
    rng.shuffle(fields)
    with closing(sqlite3.connect(folder / (db_name + ".sqlite"))) as db:
        db.execute(f"CREATE TABLE {primary}({','.join(fields)})")
        db.execute(f"CREATE TABLE {child}(record_no INTEGER PRIMARY KEY, ref TEXT REFERENCES {primary}({key}))")
        db.execute(f"CREATE TABLE archive(previous_code TEXT PRIMARY KEY, {status} TEXT)")
        db.executemany(f'INSERT INTO {primary} ({key},{status},"{measure}",{group}) VALUES(?,?,?,?)', rows)
        db.executemany(f"INSERT INTO {child}(ref) VALUES (?)", [(r[0],) for r in rows[:4]]*2)
        db.execute("INSERT INTO archive VALUES (?,?)", (rows[1][0], rows[0][0]))
        db.commit()
    code, value, _, _ = rows[0]
    sql = [
        (f"Which {status} is listed for {code} in {primary}?", "", {(value,)}),
        (f"Find the {status} of the item with {key} {code}.", "", {(value,)}),
        (f"What is the mean {measure} for the Blue {group} in {primary}?", f"{group} = 'Blue'",
         {(statistics.mean(r[2] for r in rows if r[3] == "Blue"),)}),
        (f"How many different {primary} have at least one entry in {child}?", "Count unique entities.", {(4,)}),
        (f"How many {primary} have no matching row in {child}?", "", {(3,)}),
    ]
    words = rng.sample(["Aven", "Talis", "Nerel", "Lumis", "Ravon", "Sibo", "Kirel", "Zali"], 6)
    item, maker, city, other, maker2, city2 = words
    first, second = rng.sample(range(1810, 1960), 2)
    docs = [(item, f"The {item} telescope was built by {maker} in {first}."),
            (maker, f"{maker} is an optical workshop located in {city}."),
            (other, f"The {other} telescope was built by {maker2} in {second}."),
            (maker2, f"{maker2} makes optics at a workshop in {city2}."),
            ("Old Observatory", f"{city2} put the {item} telescope on display in 1984."),
            ("Trade Fair", f"The {other} telescope was demonstrated in {city} in 2008."),
            ("Optical History", "Mirror telescopes have a long history.")]
    rng.shuffle(docs)
    docs = [dict(id=t, title=t, text=body) for t,body in docs]
    wiki = [(f"In which town is the workshop that built the {item} telescope located?",city),
            (f"Where is the maker of {item} based?",city),
            (f"Which was built earlier, {item} or {other}?",item if first < second else other),
            (f"Were {item} and {other} built by the same workshop?","no"),
            (f"Was the {other} telescope built by {maker2}?","yes")]
    meta = (primary, child, key, status, measure, rows, group)
    return db_name, meta, docs, sql, wiki


def mechanics(sol, name, meta, docs):
    """Validate behavior on unseen input structures, including negative cases."""
    primary, child, key, col, measure, rows, attr = meta
    code, value, _, _ = rows[0]
    mod = sol.setup.__globals__
    db = sol.dbs[name]
    hits = mod["key_matches"](db, f"Item {code}", "")
    assert hits == [(primary, key, code)]
    assert mod["key_matches"](db, rows[1][0], "") == []  # same key in two tables
    wrong = f"SELECT p.{col} FROM {primary} p WHERE p.{col}='{code}'"
    right = f"SELECT p.{col} FROM {primary} p WHERE p.{key}='{code}'"
    assert mod["key_conflict"](db, wrong, hits)
    assert not mod["key_conflict"](db, right, hits)
    assert not mod["key_conflict"](db, wrong + " OR 1=1", hits)
    assert not mod["key_conflict"](db, wrong.replace(primary, "archive"), hits)
    good = f'SELECT "{measure}" FROM {primary}'
    broken = good.replace(')"', '")')
    assert db.candidate(broken) == (good, "")
    lookup = f'SELECT COUNT(*) FROM {primary} p WHERE (p."{measure}" > 1)'
    damaged = lookup.replace(')"', '")')[:-1]
    assert db.candidate(damaged) == (lookup, "")
    assert db.candidate(good + "}") == (good, "")
    assert db.candidate("SELECT 'example}'") == ("SELECT 'example}'", "")
    assert db.candidate("SELECT 1; SELECT 2")[1]
    assert db.candidate("SELECT DIVIDE(1,2,3)")[1]
    out, err = db.candidate("SELECT DIVIDE(COALESCE(NULL,3), 2), DIVIDE_ME FROM nowhere")
    assert err
    for denom, expected in [(2,1.5), (0,None)]:
        sql, err = db.candidate(f"SELECT DIVIDE(COALESCE(NULL,3), {denom})")
        assert not err and kit.run_query(name,sql)[1] == [(expected,)]
    formula = f"DIVIDE(SUM({attr}='Blue'), COUNT({key}))"
    plan = db.direct("What percentage is blue?", formula)
    assert plan and abs(kit.run_query(name, plan)[1][0][0] - 400/7)<1e-8
    assert db.direct("What percentage is blue per month?", formula) is None
    relation = f"SELECT COUNT(*) FROM {primary} p JOIN {child} c ON c.ref=p.{key} WHERE p.{key}='{code}'"
    assert db.finalize_sql("How many items have a record?", "", relation, "") == relation
    for question, expected in [(f"How many different {primary} have at least one entry in {child}?",4), (f"How many {primary} have no matching row in {child}?",3)]:
        planned = db.direct(question, "")
        assert planned and kit.run_query(name, planned)[1] == [(expected,)]
    assert db.direct(f"How many {primary} have a row in {child}?", "extra filter") is None
    # Force a search after the first four passages. The second model prompt
    # must still contain every originally selected article.
    w = sol.wiki
    with patch.object(w, "retrieve", side_effect=[[0,1,2,3],[4,5,6]]), \
         patch.object(llm, "chat", side_effect=[SimpleNamespace(content=t) for t in ["SEARCH: extra", "word"]]) as chat:
        result = w.answer("Where is the workshop?")
        prompt = chat.call_args.args[0][-1]["content"]
        assert all(docs[i]["text"] in prompt for i in range(4))
        assert len(set(result["sources"])) == len(result["sources"]) == 5
    # A retry that deletes the requested identifier must be rejected.
    with patch.object(llm, "chat", side_effect=[SimpleNamespace(content=t) for t in
                     [wrong, f"SELECT {col} FROM {primary}"]]) as chat:
        assert db.answer(f"Find {code}", "")["sql"] == wrong and chat.call_count == 2
    with patch.object(llm, "chat", side_effect=[SimpleNamespace(content=t) for t in [wrong,right]]) as chat:
        assert db.answer(f"Find {code}", "")["sql"] == right and chat.call_count == 2
    assert kit.run_query(name, right)[1] == [(value,)]


def live(sol, name, sql, wiki):
    result = {}
    for task, cases in (("sql_qa",sql),("doc_qa",wiki)):
        marks, tokens = [], []
        for i, case in enumerate(cases):
            q = {"id":f"generated-{i}", "question":case[0]}
            if task == "sql_qa":
                q.update(db_id=name,evidence=case[1])
            trace.begin(q["id"])
            try:
                response = sol.answer(task,q)
            finally:
                rec = trace.end()
            if task == "sql_qa":
                try:
                    predicted = set(scoring.run_sql(kit.db_path(name), response["sql"], timeout_s=3))
                    marks.append(float(predicted == case[-1]))
                except sqlite3.Error:
                    marks.append(0.)
            else:
                marks.append(scoring.f1_em(response["answer"], case[-1])[0])
            tokens.append(sum(e["completion_tokens"]+e["prompt_tokens"] for e in rec.events if e["type"]=="llm"))
        print(name,task,"mean",round(statistics.mean(marks),3),"tokens",round(statistics.mean(tokens),1),
              "both rephrasings exact",min(marks[:2])==1)
        result[task] = marks
    return result


def main():
    if not __debug__:
        raise SystemExit("Please run without -O.")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true", help="Use the lab model for extra synthetic cases")
    ap.add_argument("--seed", type=int, default=197)
    ap.add_argument("--team", type=Path, default=HERE, help="Optional other solution for --live")
    args=ap.parse_args()
    if not args.live and args.team.resolve()!=HERE:
        ap.error("--team applies to --live")
    os.environ.pop("RAG_CFG",None)
    print("Generated fixtures only. No public questions or official outputs. Seed",args.seed)
    scores={"doc_qa":[], "sql_qa":[]}
    for index in range(3):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            name, meta, docs, sql, wiki=setup_case(folder,args.seed,index)
            # Temporary test data only. No edits to any harness file or course data.
            with patch.object(kit, "DB_DIR", folder), patch.object(kit, "load_corpus", return_value=docs):
                sol=load_solution(args.team.resolve())
                sol.setup()
                if args.live:
                    for task, marks in live(sol,name,sql,wiki).items():
                        scores[task].extend(marks)
                else:
                    with patch.object(llm, "_post", side_effect=AssertionError("Unexpected model call")):
                        mechanics(sol,name,meta,docs)
                sol.wiki.fts.close()
    if args.live:
        for task, marks in scores.items():
            print("Unofficial",task,"mean",round(statistics.mean(marks),3),"n",len(marks))
    else:
        print("PASS. Three generated SQLite schemas and shuffled article sets. Offline mechanics only.")


if __name__=="__main__":
    main()
