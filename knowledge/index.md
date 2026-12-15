# Knowledge index

Read this first, then the pages it points to. The schema (page shape, ingest, query and lint) is [README.md](README.md); the record of changes is [log.md](log.md).

## Project

- [overview.md](overview.md): purpose, target hardware and model, trust and evidence rules, the premises every other page assumes.

## API

- [api/chat-completions.md](api/chat-completions.md) covers [the scope of other endpoints](api/chat-completions.md#scope-of-other-endpoints) and what the gateway accepts and refuses (the `developer` role per engine, a JSON schema sent as given, text parts joined and why, `store`), how a stream that did not complete ends, [strict function arguments](api/chat-completions.md#strict-function-arguments), the tool choices each bundled profile honours, `logprobs` and `n` per engine, image parts (a `data:` URL with a base64 payload), the 429 beyond a profile's requests with images in flight, how engine refusals are returned.

## Engines

- [engines/vllm.md](engines/vllm.md): the adopted build `0.35.0rc1.dev499+gf07ca0633`, why, the engine-wide launch options tried or not, the slow first wave after a launch, requests over a limit and tool calling through the gateway.
- [engines/sglang.md](engines/sglang.md): v1.0.0 with Qwen2.5-0.5B on one GPU; mask through `logit_bias` (byte path open), no grammar dialect, the mask's cost and the [merged bias limit](engines/sglang.md#merged-bias-limit).
- [engines/llamacpp.md](engines/llamacpp.md): b13043 on CPU, tool choices and [decoded search queries with and without a mask](engines/llamacpp.md#guard-and-tool-arguments).
- [engines/basalt.md](engines/basalt.md) covers the dedicated v0.7.3 profile and its comparison with vLLM, including [operating points](engines/basalt.md#choosing-between-dedicated-text-profiles), latency after long batches, paired accuracy, drafting and [grammar composition with tools](engines/basalt.md#guard-and-tool-composition).

## Models

- [models/qwen4-35b-a3b.md](models/qwen4-35b-a3b.md): the served model and checkpoint, its `fetch` from nothing (checked file by file) and the later cached verification, text-only or image input per profile, checkpoint and sampling options.
- [models/qwen2.5-0.5b-instruct.md](models/qwen2.5-0.5b-instruct.md): the small reference model for llama.cpp and SGLang.

## Techniques

- [techniques/script-guard.md](techniques/script-guard.md): the allow-list token mask for Korean answers, its measured effect, the tail rule that closes the byte-by-byte path on vLLM (leaks and cost), and [what the counts establish for tool arguments](techniques/script-guard.md#what-a-zero-count-means-for-tools).
- [techniques/reasoning-policy.md](techniques/reasoning-policy.md): reasoning budget 256 and the sweep that chose it.
- [techniques/speculative-decoding.md](techniques/speculative-decoding.md): MTP with one draft token on a dedicated card, 12 sequences; n-gram only for copy-heavy output.
- [techniques/kv-cache-precision.md](techniques/kv-cache-precision.md): `nvfp4` against the default and `fp8`.

## Operations

- [operations/extension-options.md](operations/extension-options.md) compares release-specific extension points, earlier projects and the tests needed before changing process, routing or request boundaries.
- [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md): the bundled text Qwen4 profiles, their `parallel` and warmed figures, what limits each above its `parallel`, GPU budget rules.
- [operations/vision-profile.md](operations/vision-profile.md): the vision profile's budget, `parallel` and limit of requests with images in flight; its sweeps with text, small and capped images; what image callers cost text callers under each limit; the overload that killed the engine core without the limit, and image admission during and after a stream.
- [operations/launch.md](operations/launch.md): `fetch`, `up`, the volume marker, the operator's model files, the helper on the engine's network, fresh store permissions, release checks, launch faults fixed.
- [operations/measurement.md](operations/measurement.md): `measure` (with its warm-up wave, one choice per request, no tools, a stream that did not complete counted as failed) and `evaluate` method, the slow first wave after a launch, how to read p99 and throughput per level, the latency bound, repeat noise, and the table of runs every page cites, including the round-16 vLLM stream interruption retest.

## Knowledge kept elsewhere

- Engine facts read or observed per release, by ID (B1–B9 Basalt v0.7.3, V vLLM v0.35.0, D the adopted vLLM build, S SGLang v1.0.0, L llama.cpp b13043): ARCHITECTURE.md section 13; round 10 added D27 to D30, S14 to S17 and L16 to L18, round 12 D40, round 14 D35 (completed in round 15), round 16 D50 to D54, S20 to S23 and L20 to L24.
- Capability declarations per engine release and their evidence: ARCHITECTURE.md section 5. Probe results: section 12.
- The design (elements, contracts, planner, request path, security boundary): ARCHITECTURE.md sections 1 to 12.
- What is and is not implemented: PROJECT.md. Commands: REFERENCE.md.
- One-time history of the work: the commit messages (`git log`).
