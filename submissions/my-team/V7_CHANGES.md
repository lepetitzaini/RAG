# V7 candidate (reconstructed from V6)

Default changes: conservative schema-driven count/existence planning (including absence), unique-entity join review, shorter document answer prompt and one additional passage on retry. Original evidence is retained. The optional adaptive-dense quick variant uses the existing embedding index only for queries without recognized titles or lexical hits. It is experimental and off by default. No general LLM-generated intermediate representation or full document entailment verifier is implemented yet. The relational planner intentionally abstains on unsupported wording, extra filters and ambiguous foreign keys. This is not the previously reported V7 archive.

Offline: run_lab.py check passed; transfer checks passed for seeds 197, 1, 8247, 99991, 713, 42 (three schemas each). Diagnostics reported 7/7 direct plans matching reference rows on public dev; this is not overall accuracy. No live model evaluation performed. The shorter document prompt and retry budget are unvalidated design choices.

Run from project root:

    python submissions/my-team/run_lab.py check
    python submissions/my-team/transfer_checks.py --live --seed 8247
    python submissions/my-team/run_lab.py evaluate

Optional controlled comparisons:

    python submissions/my-team/run_lab.py quick --task doc_qa --limit 100 --variant adaptive-dense
    python submissions/my-team/run_lab.py quick --task doc_qa --limit 100 --variant v6
    python submissions/my-team/run_lab.py quick --task sql_qa --limit 100 --variant no-relational

START_HERE.md retains V6 instructions and historical metrics; use V7_CHANGES.md for the new defaults. Do not submit until live comparison is complete.
