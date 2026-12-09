# PROJECT.md — Polyagent Inference

> Product scope and prerequisites: [README.md](README.md)
> Design: [ARCHITECTURE.md](ARCHITECTURE.md)
> Governance: [base guide](AGENTS.md) and the [project rule](.claude/rules/project/polyagent-inference.md). Clients that do not load `.claude/rules/project/` should read the project rule directly.
> Commands: [REFERENCE.md](REFERENCE.md)

## Overview

Version: [project.version in pyproject.toml](pyproject.toml).

The service design is in [ARCHITECTURE.md](ARCHITECTURE.md); its sections 13 and 14 say which engine facts were read and which were observed.

Implemented:

- The planner, per-request resolution, the OpenAI-compatible gateway (`POST /v1/chat/completions`, streaming and non-streaming, `GET /v1/models`, `GET /health`, `GET /polyagent/plan`) and the command line (`fetch`, `plan`, `render`, `up`, `down`, `identify`, `serve`, `probe`).
- Engine adapters for llama.cpp b13043 and for one vLLM release, `0.35.0rc1.dev499+gf07ca0633` (image `vllm/vllm-openai@sha256:7678c1f0…`), with probes for both engines; the shared selection rule lives in the `Engine` base class. vLLM v0.35.0 is documented in ARCHITECTURE.md section 13 but has no release module: no served model runs on it. The development build that ran first appears only in section 14.
- Techniques: `script_guard` (token mask; GBNF grammar), `sampling_preset`, `reasoning_policy`, `kv_cache_precision`, `prefix_cache`, `speculative_decoding` (method `mtp`; declared for the adopted vLLM release from its installed source, where it did not start within the bundled profile's GPU budget; it served requests on the development build; ARCHITECTURE.md section 14).
- The vLLM logits processor plugin for `TokenMask` (`plugins/vllm/`).
- Models: Qwen2.5-0.5B-Instruct (GGUF) and Qwen4-35B-A3B (NVFP4 W4A16 safetensors); example profiles `example-chat` (llama.cpp, CPU) and `qwen4-rtx5090-chat` (vLLM, one RTX 5090 shared with two small services).

Not implemented: the SGLang adapter; the regular-expression realization of `script_guard`; the `ToolCalls` and `PromptPatch` primitives and the `tools` fields; the `measure` command and technique measures; a reasoning token budget; techniques that need several engine calls; draft-model and n-gram speculative decoding; fetching a safetensors checkpoint or a draft model; the check of incompatible combinations (`Engine.check`) and process slots (a launch setting that fills a request slot), both designed in ARCHITECTURE.md sections 4.4 and 4.6 and left out until an adapter declares a case; per-profile request cost bounds beyond the engine's declared entry limits.

## Layout

- `src/polyagent_inference/`: the package; [ARCHITECTURE.md § 9](ARCHITECTURE.md#9-package-layout-and-extension) lists its modules.
- `plugins/vllm/`: the separate distribution `polyagent_vllm`, loaded inside the vLLM engine.
- `tests/`: the package tests and the base lock test; `plugins/vllm/tests/`: the plugin's tests.
- `.devcontainer/`: the development container from the base, with product names.
- `scripts/update_devcontainer_base.py` and `devcontainer-base.lock.json`: the base pin. See [DEVCONTAINER-BASE.md](DEVCONTAINER-BASE.md).
- `scripts/meta/code-guideline-scan.py`: measures what [CODE-GUIDELINES.md](CODE-GUIDELINES.md) asks an audit to look at.

## Distribution

- **GitHub** (origin): `mememade-github/polyagent-inference`
- **Attribution**: [README.md § License & attribution](README.md#license--attribution)
