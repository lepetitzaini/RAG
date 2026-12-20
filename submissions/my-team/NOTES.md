# Local question answering

Team members — [enter full names]

Wiki ranks title-weighted BM25 matches and follows article links. Qwen can ask for one extra lookup. SQL uses schema and example values, checks proposed queries in read-only SQLite and permits one retry. Local plans handle explicit formulas or a single minimum or maximum with an unambiguous join path.

## What we measured

The verified V5 dev run achieved 0.6547 Wiki F1 and 0.5400 SQL accuracy at 649 and 415 mean tokens. Its score was 0.6318. On Wiki, a fixed two-passage limit retrieved both sources on 62 of 100 questions. Adaptive selection reached 87 with a mean of 282 words.

V5 discarded some earlier evidence on a second lookup. Reusing the same 19 search requests, keeping earlier passages raised the number of final prompts containing both supporting articles from 9 to 15. Extra context can cost tokens and introduce distractions.

Of 46 SQL misses, 35 queries ran and 11 failed in SQLite. On the saved final SQL, V6 syntax repairs made six more queries executable. Two returned the correct rows. We also check primary keys when an identifier appears in a question, and leave joins in place by default because they can filter the population. These replay checks do not measure new model responses.

<!-- live -->
## Full V6 measurements pending

Run both prototype comparisons and the full official evaluation. Add observations from the prototype traces and real team names before submitting.
<!-- end -->
