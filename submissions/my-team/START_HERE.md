# RAG V6 | Testing on new inputs

This is a candidate for comparison with V5. All 200 public dev questions have been seen during development. No portion of that set can now be described as an untouched test. The professor holds the hidden evaluation. Keep the best verified prior version until V6 has live results.

## Windows PowerShell

Extract RAG_V6.zip on your Desktop. Open the extracted directory containing LAB.md, harness and submissions. You can use the Python environment already active in your V5 terminal.

```powershell
$env:PYTHONUTF8 = "1"
$env:OLLAMA_HOST = "http://127.0.0.1:11434"
python submissions/my-team/run_lab.py check
```

The check needs Python 3.10 or newer and NumPy. In a new terminal without an environment, follow README.md. For the live commands, Ollama must have both lab models. Do not start simultaneous evaluations.

## Compare V5 and V6 on generated examples

The following path matches the V5 terminal directory in the previous full run. Edit it only if your V5 folder is elsewhere. Use the same seed for both versions. Choose the seed before seeing the answers.

```powershell
$v5 = "$HOME\Desktop\RAG_V5\RAG_V5"
$seed = Get-Random -Minimum 1 -Maximum 1000000
Write-Output $seed
python submissions/my-team/transfer_checks.py --live --seed $seed --team "$v5\submissions\my-team"
python submissions/my-team/transfer_checks.py --live --seed $seed
```

Each version sees 15 SQL and 15 Wiki questions. Three synthetic schemas vary the field names, primary keys, related rows, distractors and column order. The passages use invented entities, dates and links. The two phrasing variants should both give the same underlying answer. The tests also check existence joins and averages. A new seed changes data and answer values but reuses question templates. This small challenge can expose brittle behavior. It cannot estimate hidden-test accuracy.

Without --live the tests check mechanics only, including ambiguous keys, malformed identifiers, empty results, preservation of joins and evidence, and retry selection. Those checks use simulated replies where needed. The live mode calls only the lab model through harness.llm. Temporary fixtures are isolated from course data. Neither mode writes a submission report.

## Evaluate both complete dev tasks

If your earlier ZIP is still in the V5 project, run this command to have the launcher verify it first and display paired gains and losses by database and question type.

```powershell
python submissions/my-team/run_lab.py evaluate --previous "$v5\RAG_V5_Full_Results.zip"
```

If the ZIP is elsewhere, supply its actual path or omit --previous. Run only one evaluation. The launcher copies the candidate modules to a fresh folder, runs the original harness on all 200 questions, verifies the output and prints the path to a results ZIP. It leaves earlier reports untouched.

```powershell
python submissions/my-team/run_lab.py evaluate
```

Compare V6 with V5 on mean F1, SQL execution accuracy, tokens, errors and timeouts. V5 achieved 0.6547 Wiki F1, 0.5400 SQL accuracy and 0.6318 overall. Published vanilla quality is 0.6424 and 0.5200. The lab targets are 0.70 and 0.60. The quick file covering SQL questions 41–50 overlaps the full run and contributes no extra observations.

A higher score on one familiar dataset alone is weak evidence. Examine gains and regressions in each group. If the old version wins on fresh examples or V6 loses ground on a task, investigate before replacing V5. Use only the professor's dev evaluation for the official report. Do not combine outputs from different runs.

## What changed

- Wiki keeps the original passages in the second prompt, asks for the expected answer form and can retry a yes/no response to an open question.
- SQL checks candidate identifiers against declared single-column keys using bound parameters. If an equality filter cannot match its column but the value exists as a key, the model can reconsider it. No table-specific answers are supplied.
- SQL repair checks quoted names against the schema, understands balanced expressions and converts a two-argument division into SQLite arithmetic. A failed query can trigger a fresh draft. The old heuristic for removing apparently unused joins is off by default. A relationship may be a necessary filter.
- The old percentage plan for two child tables with a shared parent remains optional. The default planner abstains on ambiguous paths. Explicit formulas can still be misleading when the natural-language question and evidence disagree.

## Isolate a change

The quick command reports diagnostics without affecting official results. Compare the same questions, with one setting changed at a time.

```powershell
python submissions/my-team/run_lab.py quick --task doc_qa --limit 100
python submissions/my-team/run_lab.py quick --task doc_qa --limit 100 --variant short-retry
python submissions/my-team/run_lab.py quick --task sql_qa --limit 100
python submissions/my-team/run_lab.py quick --task sql_qa --limit 100 --variant no-key-check
```

Other variants include no-shape, no-syntax-fix, no-plans, no-values, one-shot, no-bridge and prune. Quick runs are experimental even when the limit is 100.

## Prepare a submission only after choosing a version

Use the assigned team directory name and update the commands if required. Compare both prototypes and inspect traces under submissions/my-team/.cache/comparison. Add specific findings and any measured ablations to NOTES.md. Replace the placeholder names below.

```powershell
python submissions/my-team/run_lab.py compare --limit 5
python submissions/my-team/run_lab.py final --members "Full name 1, Full name 2"
python submissions/my-team/run_lab.py verify
```

The final command launches a fresh, unlimited run of both tasks, verifies it and packages the runtime modules, notes, timing summary, report and traces. The package uses the files as they stood when the command finished. Review the measurements, update the notes as needed and open a pull request adding only the team folder. Exclude the full project, caches, local tests, diagnostic archives and virtual environment. Keep solution.py, sql_plans.py and grounding.py together.
