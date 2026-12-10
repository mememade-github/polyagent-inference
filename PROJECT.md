# PROJECT.md — Polyagent Inference

> Product scope and prerequisites: [README.md](README.md)
> Design: [ARCHITECTURE.md](ARCHITECTURE.md)
> Governance: [base guide](AGENTS.md) and the [project rule](.claude/rules/project/polyagent-inference.md). Clients that do not load `.claude/rules/project/` should read the project rule directly.
> Commands: [REFERENCE.md](REFERENCE.md)

## Overview

Version: [project.version in pyproject.toml](pyproject.toml).

The service design is in [ARCHITECTURE.md](ARCHITECTURE.md); its section 13 says which engine facts were read and which were observed. What the service has been observed to do, and the options tried or not, are in the knowledge wiki ([knowledge/index.md](knowledge/index.md)).

Implemented:

- The planner, per-request resolution, the OpenAI-compatible gateway (`POST /v1/chat/completions`, streaming and non-streaming, `GET /v1/models`, `GET /health`, `GET /polyagent/plan`) and the command line (`fetch`, `plan`, `render`, `up`, `down`, `identify`, `serve`, `probe`, `measure`, `evaluate`).
- Measurement (`measure/`): `measure`, a streaming load over a concurrency sweep with time to first token, time per output token, chunk gaps, throughput, the gateway's check totals and service-level objectives; `evaluate`, multiple-choice accuracy on the operator's questions and the paired McNemar comparison of two runs.
- Engine adapters for llama.cpp b13043, SGLang v1.0.0 (image `lmsysorg/sglang@sha256:02dea624…`; no grammar dialect) and for one vLLM release, `0.35.0rc1.dev499+gf07ca0633` (image `vllm/vllm-openai@sha256:7678c1f0…`), with probes for each engine; the shared selection rule lives in the `Engine` base class. vLLM v0.35.0 is documented in ARCHITECTURE.md section 13 but has no release module: no served model runs on it. The development build that ran first is not served; why it was replaced is in [knowledge/engines/vllm.md](knowledge/engines/vllm.md).
- Techniques: `script_guard` (`forbid` named scripts: token mask, GBNF grammar; or `allow` named scripts: token mask), `sampling_preset`, `reasoning_policy` (`effort`, a reasoning token `budget`, or both), `kv_cache_precision`, `speculative_decoding` (methods `mtp` and `ngram`; both started and served on the adopted vLLM release, MTP with `gpu_memory_gb` 29.0; ARCHITECTURE.md section 13, D17 and D18).
- Tool calling (`ToolCalls`): `tools`, `tool_choice`, `parallel_tool_calls`, assistant `tool_calls` and `tool` messages, passed through unchanged, streaming and not; declared per engine release and model family with the tool choices each honours (ARCHITECTURE.md section 5): vLLM build `qwen4` (`auto`, `none`, `required`, named, `parallel_tool_calls: false`), SGLang v1.0.0 `qwen2` (`auto`, `none`, `required`, named), llama.cpp b13043 `qwen2` (`auto`, `none`). `tool_choice: "none"` sends no tool field to the engine.
- The check of incompatible combinations (`Engine.check`) per request, with one declared case on every release: `ToolCalls` with `Constraint` (`tools` with `response_format`) is refused (ARCHITECTURE.md section 4.4).
- The vLLM logits processor plugin for `TokenMask` (`plugins/vllm/`), with the tail rule of `script_guard`: on the adopted vLLM build, through the gateway's chat path and for a prompt that ends on a complete character, no banned letter is emitted, whole or byte by byte (the two exceptions: ARCHITECTURE.md section 4.3; the plugin: section 6).
- Models: Qwen2.5-0.5B-Instruct (GGUF and safetensors) and Qwen4-35B-A3B (NVFP4 W4A16 safetensors); example profiles `example-chat` (llama.cpp, CPU), `example-sglang-chat` (SGLang, one GPU), `qwen4-rtx5090-chat` (vLLM, one RTX 5090 shared with two small services, 16 sequences), `qwen4-rtx5090-dedicated-chat` (the whole card, 48 sequences) and `qwen4-rtx5090-dedicated-mtp-chat` (the whole card, MTP, 12 sequences).

Not implemented: the regular-expression realization of `script_guard`; its tail rule on SGLang v1.0.0 and llama.cpp b13043, where a banned letter can still be spelled byte by byte; the `PromptPatch` primitive; `strict: true` in a tool definition, forwarding the reasoning of earlier tool-call turns to the engine, tool calling inside `measure` and `evaluate`, normalizing `finish_reason` across engines and repairing a call cut by `max_tokens`; measures declared per technique (a technique's effect is read from `measure` or `evaluate` runs with and without it); a reasoning token budget on llama.cpp; techniques that need several engine calls; draft-model speculative decoding; fetching a draft model; the planner's step 8 (combinations with process primitives) and process slots (a launch setting that fills a request slot), both designed in ARCHITECTURE.md sections 4.4 and 4.6 and left out until an adapter declares a case; per-profile request cost bounds beyond the engine's declared entry limits.

## Layout

- `src/polyagent_inference/`: the package; [ARCHITECTURE.md § 9](ARCHITECTURE.md#9-package-layout-and-extension) lists its modules.
- `plugins/vllm/`: the separate distribution `polyagent_vllm`, loaded inside the vLLM engine.
- `tests/`: the package tests and the base lock test; `plugins/vllm/tests/`: the plugin's tests.
- `.devcontainer/`: the development container from the base, with product names.
- `scripts/update_devcontainer_base.py` and `devcontainer-base.lock.json`: the base pin. See [DEVCONTAINER-BASE.md](DEVCONTAINER-BASE.md).
- `scripts/meta/code-guideline-scan.py`: measures what [CODE-GUIDELINES.md](CODE-GUIDELINES.md) asks an audit to look at.
- `knowledge/`: the project's knowledge wiki (premises, options and results by domain: `api/`, `engines/`, `models/`, `techniques/`, `operations/`); [knowledge/README.md](knowledge/README.md) is its schema and [knowledge/index.md](knowledge/index.md) its catalogue.

## Distribution

- **GitHub** (origin): `mememade-github/polyagent-inference`
- **Attribution**: [README.md § License & attribution](README.md#license--attribution)
