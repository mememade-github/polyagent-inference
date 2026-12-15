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

## [2026-12-10] ingest | Round 10: image input, `logprobs` and `n`

- Sources: round 10 and its local part ([operations/measurement.md](operations/measurement.md)): engine requests with `logprobs`, `n` and image parts on the three engines; the vLLM launch help; the Qwen4 checkpoint's `preprocessor_config.json` and README at the pinned commit; SGLang v1.0.0 `protocol.py` at the tag; the local llama.cpp `probe` and gateway requests on the change that adds them.
- Engine facts added to ARCHITECTURE.md section 13: D27 to D30, S14 to S17, L16 to L18; sections 4 to 9, 11 and 12 describe `ImageInput`, `LogProbs` and `Choices`.
- [api/chat-completions.md](api/chat-completions.md): accepted and refused fields, the per-engine table, options moved to adopted. [engines/vllm.md](engines/vllm.md), [engines/sglang.md](engines/sglang.md), [engines/llamacpp.md](engines/llamacpp.md): option rows. [models/qwen4-35b-a3b.md](models/qwen4-35b-a3b.md): `--language-model-only` per profile, image and video rows. [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md): the vision profile's provisional values. [index.md](index.md).

## [2026-12-10] ingest | Round 12: image input, `logprobs` and `n` on the GPU engines; the vision profile's budget and `parallel`

- Sources: round 12 ([operations/measurement.md](operations/measurement.md)): `probe` of the vision, the dedicated and the SGLang profiles; gateway requests with images, `logprobs` and `n`; prompt tokens per image size and `detail` straight to the engine; `measure` sweeps of copies of the vision profile at 28.0 and 29.4 GB with `parallel` 32 and 48, and of the profile as bundled; two images per request through a script on the product's `Load`; the text-only dedicated profile's round-9 `measure` again; the installed vLLM source for the greedy check.
- Engine facts in ARCHITECTURE.md section 13: D28 (both options launched and bound; prompt tokens per image size), D27 (the vision profile's cost), D30 (source), D40 (`detail` changes nothing), the SGLang round-12 line; section 5 and 12: evidence `probe` for `ImageInput`, `LogProbs`, `Choices` and the greedy combination on vLLM, for `LogProbs` and `Choices` on SGLang.
- [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md): the vision profile's sweeps, 29.4 GB and `parallel` 40 adopted. [operations/measurement.md](operations/measurement.md): the round-12 row, the round-10 tree corrected, `measure --image` with a new image per request. [api/chat-completions.md](api/chat-completions.md), [engines/vllm.md](engines/vllm.md), [engines/sglang.md](engines/sglang.md), [models/qwen4-35b-a3b.md](models/qwen4-35b-a3b.md): round-12 results and option rows. [index.md](index.md).

## [2026-12-10] lint | After the audit of the image input change

- Sources: the audit of the image input, `logprobs` and `n` change; the round-12 result files, reread for each figure.
- [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md): the row on a lower `parallel` says what ran (concurrency 1 and 2 on the `parallel`-32 copy) with the measured 0.58, 1.08 and 1.12 s; text latency under a mixed load stated as not measured (open question, round 14 pending). The p99, throughput-per-level and earlier-figures notes moved to [operations/measurement.md](operations/measurement.md), the round-12 text repeat to [engines/vllm.md](engines/vllm.md).
- [operations/measurement.md](operations/measurement.md): the round-10 row names the server copy of round 9 before its audit fixes, commit not recorded; the round-14 row pending; the slow-start table moved to [engines/vllm.md](engines/vllm.md).
- [api/chat-completions.md](api/chat-completions.md): the base64 check; the per-engine results of requests over a limit, the round-8 tool results and the round-10 local results moved to the engine pages. One home each for 0.6 s (dropped for the measured figures), 4,098 (D28), 0.89 s ([operations/measurement.md](operations/measurement.md)) and 382,005 ([operations/memory-and-concurrency.md](operations/memory-and-concurrency.md)); [index.md](index.md) updated.

## [2026-12-10] ingest | Round 14: the image input change on the tail-rule tree, and a mixed load

- Sources: round 14 ([operations/measurement.md](operations/measurement.md)): `probe` of the vision, dedicated and SGLang profiles; renders of every bundled profile; `measure` of the vision profile, text and `--image 256x256`; text at 32 beside one and two capped images per second; 200 guarded image requests.
- [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md): round-14 figures beside round 12's (round 12 marked as the plugin before the tail rule); the mixed-load result replaces "not measured". ARCHITECTURE.md section 12 (round-14 probes) and section 13 (D35, the engine core's exit under a growing image queue). [techniques/script-guard.md](techniques/script-guard.md): the guard with an image. [engines/vllm.md](engines/vllm.md), [engines/sglang.md](engines/sglang.md), REFERENCE.md.
- Not observed: why the engine core exited (no kernel log); a mixed load with smaller images.

## [2026-12-10] ingest | Round 15: the bound on requests with images in flight, and what ended the engine core

- Sources: round 15 ([operations/measurement.md](operations/measurement.md)): `probe` of the vision and dedicated profiles on the tree with the bound; text at 32 beside two capped images per second (open loop) and beside back-to-back capped images (closed loop) with `in_flight` 1 and 2; `measure --image` at 1 and 2; the same open loop with the bound out of effect, with the container's memory counters, Docker's events and `docker inspect`; the installed vLLM build's `config/multimodal.py`.
- New page [operations/vision-profile.md](operations/vision-profile.md): the vision profile's options and results moved out of [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md) (over 70 lines), with `in_flight` 1 adopted, 2 and no bound not adopted, round-15 figures, image figures above concurrency 2 marked as sent without the bound; the round-14 mixed-load figures replaced by round 15's.
- ARCHITECTURE.md: sections 4.5, 5, 7, 8, 11 and 12 (the bound, its 429, `measure --image` within it, the round-15 probes); section 13, D35 completed: the engine core killed at the container's memory limit. [api/chat-completions.md](api/chat-completions.md): the 429. Links from [models/qwen4-35b-a3b.md](models/qwen4-35b-a3b.md) and [engines/vllm.md](engines/vllm.md) now point to the new page; [index.md](index.md).
- Not observed: a limit of 3 or more; a bound weighted by pixels; the kernel's own log of the kill (no sudo).

## [2026-12-10] ingest | Round 16: the gateway audit (stream endings, the caller contract, standard API gaps)

- Sources: round 16 and round 16 local ([operations/measurement.md](operations/measurement.md)): engine requests and gateway requests for the JSON schema variants, `developer`, text parts and `system_fingerprint` on the vLLM build, SGLang v1.0.0 and llama.cpp b13043; `probe` of every bundled Qwen4 profile and `example-sglang-chat`; one `measure` of `qwen4-rtx5090-dedicated-chat` at round 13's levels; the vision profile as bundled with concurrent requests; streams cut by stopping, killing and removing the engine.
- ARCHITECTURE.md: sections 7, 8, 11 and 12 (stream completeness, the JSON schema as given, the developer role per release, text parts joined and why, `store`, `model` 400 and 404, `GET /v1/models/{id}`, the reason-specific combination probe, what `capacity` observes on the vLLM build, the network requirement, the gateway overhead not yet measured); section 13, D50 to D54, S20 to S23, L20 to L24.
- [api/chat-completions.md](api/chat-completions.md), [engines/vllm.md](engines/vllm.md), [engines/sglang.md](engines/sglang.md), [engines/llamacpp.md](engines/llamacpp.md), [operations/measurement.md](operations/measurement.md) (round-16 rows; incomplete streams and tools in `--extra`), [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md) (the round-16 sweep beside round 13's; one definition of the operating point), [operations/vision-profile.md](operations/vision-profile.md), [models/qwen4-35b-a3b.md](models/qwen4-35b-a3b.md) (the download from nothing and the cached verification labelled apart), [index.md](index.md); PROJECT.md and REFERENCE.md.
- Not observed: what SGLang v1.0.0 sends when its container is removed mid-stream; an engine error event from the vLLM build or SGLang inside a stream; the gateway's own overhead; `developer` with another model family on SGLang.

## [2026-12-11] ingest | Gateway stream interruption and probe retests

- Recorded the stream interruption and probe retests with their source snapshots in [operations/measurement.md](operations/measurement.md).

## [2026-12-11] ingest | Image requests during and after a stream

- Recorded the gateway run and source in [operations/measurement.md](operations/measurement.md) and the observed image and text responses in [operations/vision-profile.md](operations/vision-profile.md).

## [2026-12-12] ingest | Basalt v0.7.3 as a Qwen4 engine candidate

- Added the [integration assessment](engines/basalt.md) from tagged sources and the pinned pack's tokenizer sections. Linked the [model](models/qwen4-35b-a3b.md), [local checks](operations/measurement.md) and [index](index.md). Serving and performance on project hardware remain untested.

## [2026-12-12] ingest | Basalt text serving on RTX 5090

- Added [measured trials](engines/basalt.md) and [run records](operations/measurement.md). Updated the profile, checkpoint, launch, API, guard and drafting options and the [index](index.md).

## [2026-12-14] ingest | Dedicated Basalt text profile

- Recorded [slot selection after long requests](engines/basalt.md), [run records](operations/measurement.md) and [launch requirements](operations/launch.md). Updated [guard selection](techniques/script-guard.md), [drafting](techniques/speculative-decoding.md), [formatted tool turns](api/chat-completions.md), the model and the [index](index.md).

## [2026-12-14] ingest | Basalt and dedicated vLLM operating points

- Added the [profile comparison](engines/basalt.md#choosing-between-dedicated-text-profiles) and recorded the [local guard policy check](operations/measurement.md#runs-cited-by-the-wiki).

## [2026-12-14] ingest | Gateway endpoint scope

- Recorded [which callers would need another API](api/chat-completions.md#scope-of-other-endpoints), the engine route sources and the [local routing check](operations/measurement.md#runs-cited-by-the-wiki).

## [2026-12-14] ingest | Engine extension points and alternatives

- Compared [serving and routing designs](operations/extension-options.md) against versioned source. Added untested [deployment options](models/qwen4-35b-a3b.md) and [script checks](techniques/script-guard.md).

## [2026-12-14] ingest | Network helper directories

- Added the [fresh store runs](operations/measurement.md#runs-cited-by-the-wiki) and [ownership requirements](operations/launch.md#results) for the store and its models directory.

## [2026-12-15] ingest | Request combinations and the script guard

- [Script guard](techniques/script-guard.md) records when a grammar can replace a mask. The [llama.cpp CPU run](engines/llamacpp.md#guard-and-tool-arguments) checks decoded queries. [Basalt](engines/basalt.md#guard-and-tool-composition) and [vLLM MTP](techniques/script-guard.md#what-a-zero-count-means-for-tools) show why the raw count cannot establish argument fidelity. [SGLang](engines/sglang.md#merged-bias-limit) covers overlaps at the adapter limit.

## [2026-12-15] ingest | Strict function arguments

- [Chat Completions](api/chat-completions.md#strict-function-arguments) records native support, schema limits and the treatment of partial calls on the four releases.
