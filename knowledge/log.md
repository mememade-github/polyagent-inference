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

## [2026-12-10] ingest | Round 9: `fetch` of a safetensors checkpoint, the `measure` warm-up, the concurrency limits again

- Sources: round 9 and its local part ([operations/measurement.md](operations/measurement.md)): `fetch` of Qwen4-35B-A3B from nothing on the server and of Qwen2.5-0.5B-Instruct on the development host; five launches with per-request timings (step 1); `measure` sweeps of the three Qwen4 profiles and of copies with a higher `parallel`; the two changed profiles as bundled; the engine logs of those launches.
- Engine fact added to ARCHITECTURE.md section 13: D26 (Triton kernels compiled during the first requests).
- [models/qwen4-35b-a3b.md](models/qwen4-35b-a3b.md), [models/qwen2.5-0.5b-instruct.md](models/qwen2.5-0.5b-instruct.md), [operations/launch.md](operations/launch.md): `fetch` adopted, with its results.
- [operations/measurement.md](operations/measurement.md): the slow first wave after a launch, the warm-up option, the round-9 rows; the open question on first-run p99 figures answered. [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md): the profile table replaced by warmed figures; `parallel` 32 to 48 (dedicated) and 8 to 12 (MTP); the KV cache limits the two dedicated profiles above their `parallel`. [techniques/speculative-decoding.md](techniques/speculative-decoding.md): MTP rows. [index.md](index.md).

## [2026-12-10] ingest | Audit of `fetch` and the warm-up: replacement in one run, kept listing, offline start, wording

- Sources: the audit of the `fetch` and warm-up change; the local `fetch` and `up` checks on the tree after its fixes (round 9, local, [operations/measurement.md](operations/measurement.md)); the round-9 engine logs, read again per launch.
- ARCHITECTURE.md section 6 and REFERENCE.md: a mismatching present file is replaced in the same run; a folder's listing is kept per commit, so a complete folder is checked without the network; failures name the file or the listing and the URL; the token follows a same-host redirect only; `up` with a volume fetches and copies only when the volume does not hold the local checkpoint (a GGUF file of the same size, or a folder of that name). D26 stated per launch.
- [models/qwen2.5-0.5b-instruct.md](models/qwen2.5-0.5b-instruct.md): the new `fetch` results. [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md) and [index.md](index.md): the KV cache limits only the dedicated and MTP profiles; the shared profile's 17 and 18 were not measured; the 11.3 k figure cites round 4. One home each for 382,005 and the Qwen4 `fetch` size. The tool-flag A/B result moved to [engines/vllm.md](engines/vllm.md) and the closed-loop p99 note to [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md).

## [2026-12-10] ingest | Round 11: the tail rule of `script_guard` in the vLLM plugin

- Sources: round 11 (the three Qwen4 profiles with the tail-rule plugin, the dedicated and MTP profiles with the plugin before it; `probe`, `measure`, leak and Korean runs through the gateway, the forced byte path under MTP and special-token runs sent to the engine, vLLM's detokenizer offline) and round 11, local (the reachability walk on the tree rebased onto `4e6b268`) ([operations/measurement.md](operations/measurement.md)); the installed source of the adopted vLLM build (sampler order, the logits-processor interface, the parser's `adjust_request`).
- Engine facts added to ARCHITECTURE.md section 13: D31 to D34. ARCHITECTURE.md sections 4.3 (the guarantee per engine), 5, 6 (the tail file, mask rule version 4, the lookback), 10 and 12 (probe `token_mask_byte_path`, round 11); PROJECT.md; REFERENCE.md (the plugin test count now lives in section 6).
- [techniques/script-guard.md](techniques/script-guard.md): the tail rule adopted, with reachability, leaks, U+FFFD, the non-letters that lose their byte spelling and the cost. [engines/vllm.md](engines/vllm.md), [engines/sglang.md](engines/sglang.md), [engines/llamacpp.md](engines/llamacpp.md), [operations/measurement.md](operations/measurement.md) (round-11 rows), [index.md](index.md).
- Round 11's server runs used the Qwen4 profiles as at `038d2ff` (dedicated 32 sequences, MTP 8), not the bundled 48 and 12; the guarantee is stated with its two limits (ARCHITECTURE.md section 4.3); `token_mask_byte_path` now also needs ㄱ in the answer with the tail rule.
- Not observed: a server run on the rebased tree with the bundled profiles (round 13, pending), a live join across a special token, individual draft rows, more than one choice per request.

## [2026-12-10] ingest | Round 13: the tail rule on the bundled profiles

- Sources: round 13 ([operations/measurement.md](operations/measurement.md)): `probe` on the three bundled Qwen4 profiles, `measure` on the dedicated and MTP profiles, the leak run at concurrency 48, the forced byte path under MTP and with `n` 2, the plugin's tests inside the engine image.
- [techniques/script-guard.md](techniques/script-guard.md): round-13 leaks, byte path, more than one choice, and the cost against round 9; the "not observed" entries now observed are removed. [engines/vllm.md](engines/vllm.md), [operations/measurement.md](operations/measurement.md) (round-13 row). ARCHITECTURE.md sections 6 (plugin tests in the image), 12 (round 13) and 13 (D32).
- Not observed: a live join across a special token, individual draft rows, more than one choice per request under MTP.

## [2026-12-10] ingest | Launch audit: usable listings, the volume marker, start cleanup, `--model-data-dir`

- Sources: the audit of `4e6b268` (findings on checkpoint reuse and launch); the local runs "Launch-audit fixes, local" ([operations/measurement.md](operations/measurement.md)).
- ARCHITECTURE.md section 6: a kept or fetched listing must be usable; the volume marker and what it does not detect; `fetch` before `plan`, `render` and `up`; a failed `docker start` is cleaned up; concurrent `fetch` and same-named repositories stated as limits. Section 9: a model file may live in the `--model-data-dir` folder. REFERENCE.md: `--model-data-dir`; the volume paragraph points to section 6.
- [operations/launch.md](operations/launch.md): the marker, start cleanup and `--model-data-dir` rows and their results. [index.md](index.md).
- After the audit of those fixes: ARCHITECTURE.md section 4.1, a model file's `repo` must be `owner/name` and its `file` a path inside it; section 6, the volume removal refuses a folder name beyond one folder, the empty-store statement narrowed to plans that read the vocabulary with the printed message, `cat` and `rm` found in the three bundled images. REFERENCE.md: options before the command are spelled in full. [operations/launch.md](operations/launch.md): the trailing-slash run and the second `up` observed on a scratch network.
- Confirmation audit: section 6, the marker follows only a copy of real files (a linked folder or GGUF file is followed, a folder with a link inside refused); [operations/launch.md](operations/launch.md): the symbolic-link runs.
