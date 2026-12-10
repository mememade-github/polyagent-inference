# Knowledge log

Append-only. Each entry starts with `## [YYYY-MM-DD] <operation> | <subject>`; operations are `ingest`, `query` and `lint`.

## [2026-12-09] ingest | Initial wiki from the tracked documents and the server runs

- Sources: ARCHITECTURE.md (sections 4.3, 5, 10, 12, 13, and section 14, whose observations moved here), PROJECT.md, README.md, REFERENCE.md, the bundled profiles and model data at commit `0d65a7b`, the messages of the first four commits, and the result files of server rounds 4 to 7c of 2026-12-09.
- Leads read and not copied: the untracked task notes and the operator's Qwen4 reference notes; their untried proposals appear as "not tried" rows.
- Pages written: every page listed in [index.md](index.md).

## [2026-12-09] lint | Evaluator findings on the initial wiki

- Corrected the reading of nearest-rank p99 and the round-5 miss; added the table of runs to [operations/measurement.md](operations/measurement.md) and cited it from the schema and the pages; named `a8524a1` for round 6 and the round-7b tree for the SGLang `measure` figures.
- Removed statements backed only by untracked notes; reduced figures and option statuses stated on more than one page to links (D13 and D17 cited by ID); kept statuses to the schema's three; added a "not tried" row for the `allow` list on SGLang and the open question on vLLM's default batched-token limit.

## [2026-12-09] ingest | Tool calling (round 8)

- Sources: the tool-calling tree after `2f30aff`; server round 8 (every bundled GPU profile through `plan`, `up`, `probe`, `serve`, gateway requests and `measure`) and the round-8 llama.cpp run on the development host ([operations/measurement.md](operations/measurement.md)); direct engine requests of the same day for what the product does not send (tool choice `none` with tools, a grammar with tools, launches without the tool flags); the installed vLLM source for the default batched-token limit.
- Engine facts added to ARCHITECTURE.md section 13: D19 to D25, S10 to S13, L12 to L15.
- Pages changed: [api/chat-completions.md](api/chat-completions.md) (tool fields, the tool choices per profile, `none`, the refused combination), the three engine pages, [techniques/script-guard.md](techniques/script-guard.md) (the mask over tool arguments, the 24-prompt arms, the per-request switch), [techniques/speculative-decoding.md](techniques/speculative-decoding.md) (tool calls with MTP), [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md) (`measure` with the tool flags on), [operations/measurement.md](operations/measurement.md) (round-8 rows), [index.md](index.md).
- The open question on vLLM's default batched-token limit is answered from the source (D25); its effect on the D16 stall stays open.

## [2026-12-10] ingest | Audit fixes, round 8b and the tool-flag A/B

- Sources: the audit of the tool-calling change; round 8b (every bundled GPU profile through `plan`, `up`, `probe`, `serve` and gateway checks on the final tree, one direct SGLang request) and the round-8b llama.cpp echo loops; the tool-flag A/B on `qwen4-rtx5090-chat` ([operations/measurement.md](operations/measurement.md)).
- [api/chat-completions.md](api/chat-completions.md): a reply sent back as history is accepted, its reply-only keys dropped; `strict: false` accepted; the echo-loop results; forwarding earlier reasoning listed as not tried.
- [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md): the A/B figures; [engines/vllm.md](engines/vllm.md) cites them instead of "no cost". [operations/measurement.md](operations/measurement.md): the trees of each round-8 part, rows for the A/B run and round 8b, the first-run effect and the open question on earlier p99 figures.
- ARCHITECTURE.md: section 7 (accepted reply keys, `strict`, the report under `none`), 4.4 (the plan lists combinations), 12 (what each tool probe checks; round 8b), S12 (a named function with `response_format` observed).
