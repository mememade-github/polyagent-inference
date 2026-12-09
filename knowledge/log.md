# Knowledge log

Append-only. Each entry starts with `## [YYYY-MM-DD] <operation> | <subject>`; operations are `ingest`, `query` and `lint`.

## [2026-12-09] ingest | Initial wiki from the tracked documents and the server runs

- Sources: ARCHITECTURE.md (sections 4.3, 5, 10, 12, 13, and section 14, whose observations moved here), PROJECT.md, README.md, REFERENCE.md, the bundled profiles and model data at commit `0d65a7b`, the messages of the first four commits, and the result files of server rounds 4 to 7c of 2026-12-09.
- Leads read and not copied: the untracked task notes and the operator's Qwen4 reference notes; their untried proposals appear as "not tried" rows.
- Pages written: every page listed in [index.md](index.md).

## [2026-12-09] lint | Evaluator findings on the initial wiki

- Corrected the reading of nearest-rank p99 and the round-5 miss; added the table of runs to [operations/measurement.md](operations/measurement.md) and cited it from the schema and the pages; named `a8524a1` for round 6 and the round-7b tree for the SGLang `measure` figures.
- Removed statements backed only by untracked notes; reduced figures and option statuses stated on more than one page to links (D13 and D17 cited by ID); kept statuses to the schema's three; added a "not tried" row for the `allow` list on SGLang and the open question on vLLM's default batched-token limit.
