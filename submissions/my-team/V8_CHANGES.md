# V8 changes (from V7)

## New defaults

| Change | Task | Why | Evidence so far |
|---|---|---|---|
| Snap a choice answer to the option exactly as the question writes it | Wiki | F1 counts every missing or extra word | On dev, the gold answer is the option as written in 8 of 8 parsed choice questions |
| Offer "yes/no" only for yes/no questions | Wiki | The model answered "no" to a "What choreographer...?" question | Seen in a local trace |
| Treat the part of a title before a comma as a name ("Salisbury") | Wiki | Link following missed "Salisbury, Nassau County, New York" | Both gold passages in the prompt: 87 to 88 of 100, offline |
| One retry when a query returns no rows, only NULL, or a single 0, naming the filter values that do not exist and real values of that column | SQL | Such results are almost always wrong | Gold results on dev are never empty, NULL or 0 |

## Options measured by the sweep, off by default

- `reason`: the Wiki model returns JSON with the linking facts first, then the answer. About 35 more output tokens.
- `best_last`: the best passage is placed next to the question.
- `trim`: passages beyond the best two keep only their first and best-matching sentences.
- `retry-3`, `passages-3`, `passages-5`, `no-fallback`, `dense`: retrieval and fallback settings.
- SQL ablations of existing V7 features: `one-shot`, `no-review`, `full-schema`, `no-relational`, `no-values`, `no-plans`, `hint-check`, `formulas`, `prune`.

## Checks

- `run_lab.py check` passes. Two tests were updated to the new intended behaviour.
- A replay of all 200 dev questions with a stand-in model raised no errors for any option.
- With the real model on the Mac: the snapped answers, the JSON format and the empty-result retry work.

## Findings that affect the design

- Ollama 0.17.7 counts the whole prompt even when its prefix is cached: a repeated prompt took 1 s instead of 47 s but still reported 614 prompt tokens. LAB.md says cached tokens are not counted; that is not true for this version, so every prompt token is treated as a cost.
- Shrinking Wiki passages to their best sentences cuts few tokens: passages are short (median 80 words), and keeping 2 sentences per passage loses the answer text on 4 more questions.

## How to measure

    sbatch cluster/rag_job.sh sweep      # on the cluster: 25 settings on all dev questions, plus both prototypes
