# Knowledge index

Read this first, then the pages it points to. The schema (page shape, ingest, query and lint) is [README.md](README.md); the record of changes is [log.md](log.md).

## Project

- [overview.md](overview.md): purpose, target hardware and model, trust and evidence rules, the premises every other page assumes.

## API

- [api/chat-completions.md](api/chat-completions.md): what the gateway accepts and refuses, the tool choices each bundled profile honours, how engine refusals are returned.

## Engines

- [engines/vllm.md](engines/vllm.md): the adopted build `0.35.0rc1.dev499+gf07ca0633`, why, and the engine-wide launch options tried or not.
- [engines/sglang.md](engines/sglang.md): v1.0.0 with Qwen2.5-0.5B on one GPU; mask through `logit_bias` (byte path open), no grammar dialect, the mask's cost.
- [engines/llamacpp.md](engines/llamacpp.md): b13043 on CPU; what is declared (tool calls with `auto` only) and what is only documented.

## Models

- [models/qwen4-35b-a3b.md](models/qwen4-35b-a3b.md): the served model and checkpoint, its `fetch` from nothing (checked file by file), checkpoint and sampling options.
- [models/qwen2.5-0.5b-instruct.md](models/qwen2.5-0.5b-instruct.md): the small reference model for llama.cpp and SGLang.

## Techniques

- [techniques/script-guard.md](techniques/script-guard.md): the allow-list token mask for Korean answers, its measured effect, the tail rule that closes the byte-by-byte path on vLLM (leaks and cost), and what it does to tool-call arguments.
- [techniques/reasoning-policy.md](techniques/reasoning-policy.md): reasoning budget 256 and the sweep that chose it.
- [techniques/speculative-decoding.md](techniques/speculative-decoding.md): MTP with one draft token on a dedicated card, 12 sequences; n-gram only for copy-heavy output.
- [techniques/kv-cache-precision.md](techniques/kv-cache-precision.md): `nvfp4` against the default and `fp8`.

## Operations

- [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md): the three bundled Qwen4 profiles, their `parallel` and warmed figures, what limits each above its `parallel`, GPU budget rules.
- [operations/launch.md](operations/launch.md): `fetch`, `up`, the volume marker, the operator's model files, the helper on the engine's network, release checks, launch faults fixed.
- [operations/measurement.md](operations/measurement.md): `measure` (with its warm-up wave) and `evaluate` method, the slow first wave after a launch, the latency bound, repeat noise, and the table of runs every page cites.

## Knowledge kept elsewhere

- Engine facts read or observed per release, by ID (V vLLM v0.35.0, D the adopted vLLM build, S SGLang v1.0.0, L llama.cpp b13043): ARCHITECTURE.md section 13.
- Capability declarations per engine release and their evidence: ARCHITECTURE.md section 5. Probe results: section 12.
- The design (elements, contracts, planner, request path, security boundary): ARCHITECTURE.md sections 1 to 12.
- What is and is not implemented: PROJECT.md. Commands: REFERENCE.md.
- One-time history of the work: the commit messages (`git log`).
