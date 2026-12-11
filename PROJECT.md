# PROJECT.md — Polyagent Inference

> Product scope and prerequisites: [README.md](README.md)
> Design: [ARCHITECTURE.md](ARCHITECTURE.md)
> Governance: [base guide](AGENTS.md) and the [project rule](.claude/rules/project/polyagent-inference.md). Clients that do not load `.claude/rules/project/` should read the project rule directly.
> Commands: [REFERENCE.md](REFERENCE.md)

## Overview

Version: [project.version in pyproject.toml](pyproject.toml).

The service design is in [ARCHITECTURE.md](ARCHITECTURE.md); its section 13 says which engine facts were read and which were observed. What the service has been observed to do, and the options tried or not, are in the knowledge wiki ([knowledge/index.md](knowledge/index.md)).

Implemented:

- The planner, per-request resolution, the OpenAI-compatible gateway (`POST /v1/chat/completions`, streaming and non-streaming, with roles `system`, `developer`, `user`, `assistant` and `tool`, a JSON schema passed to the engine as given, and a stream that did not complete ending in an error event, never in `[DONE]`; `GET /v1/models`, `GET /v1/models/{id}`, `GET /health`, `GET /polyagent/plan`) and the command line (`fetch`, `plan`, `render`, `up`, `down`, `identify`, `serve`, `probe`, `measure`, `evaluate`).
- Measurement (`measure/`): `measure`, a streaming load over a concurrency sweep with time to first token, time per output token, chunk gaps, throughput, the gateway's check totals and service-level objectives, optionally with a generated image of a new colour in each request (`--image`), so the engine caches none, at levels up to the profile's limit of requests with images; `evaluate`, multiple-choice accuracy on the operator's questions and the paired McNemar comparison of two runs.
- Engine adapters for llama.cpp b13043, SGLang v1.0.0 (image `lmsysorg/sglang@sha256:02dea624…`; no grammar dialect) and for one vLLM release, `0.35.0rc1.dev499+gf07ca0633` (image `vllm/vllm-openai@sha256:7678c1f0…`), with probes for each engine; the shared selection rule lives in the `Engine` base class. vLLM v0.35.0 is documented in ARCHITECTURE.md section 13 but has no release module: no served model runs on it. The development build that ran first is not served; why it was replaced is in [knowledge/engines/vllm.md](knowledge/engines/vllm.md).
- Techniques: `script_guard` (`forbid` named scripts: token mask, GBNF grammar; or `allow` named scripts: token mask), `sampling_preset`, `reasoning_policy` (`effort`, a reasoning token `budget`, or both), `kv_cache_precision`, `speculative_decoding` (methods `mtp` and `ngram`; both started and served on the adopted vLLM release, MTP with `gpu_memory_gb` 29.0; ARCHITECTURE.md section 13, D17 and D18).
- Tool calling (`ToolCalls`): `tools`, `tool_choice`, `parallel_tool_calls`, assistant `tool_calls` and `tool` messages, passed through unchanged, streaming and not; declared per engine release and model family with the tool choices each honours (ARCHITECTURE.md section 5): vLLM build `qwen4` (`auto`, `none`, `required`, named, `parallel_tool_calls: false`), SGLang v1.0.0 `qwen2` (`auto`, `none`, `required`, named), llama.cpp b13043 `qwen2` (`auto`, `none`). `tool_choice: "none"` sends no tool field to the engine.
- Image input (`ImageInput`), opened per profile by `serving.images` (images per prompt, pixel cap, and requests with images in flight at once, beyond which the gateway answers HTTP 429): declared for the vLLM build with the `qwen4` family only, whose launch then drops `--language-model-only`; image parts as `data:` URLs (PNG, JPEG, WebP), passed through unchanged; every profile without it is text-only (ARCHITECTURE.md sections 5 and 7).
- `logprobs` and `top_logprobs` (`LogProbs`, `top_logprobs` 0 to 20) and `n` (`Choices`, at most the profile's `parallel`) on every release, passed through unchanged; each release declares whether it reads log-probabilities before or after a token mask, and the gateway's checks run on every choice (ARCHITECTURE.md sections 5, 7 and 8).
- The check of incompatible combinations (`Engine.check`) per request, with one declared case on every release, `ToolCalls` with `Constraint` (`tools` with `response_format`), and on the vLLM build `Choices` at temperature 0 (ARCHITECTURE.md section 4.4).
- The vLLM logits processor plugin for `TokenMask` (`plugins/vllm/`), with the tail rule of `script_guard`: on the adopted vLLM build, through the gateway's chat path and for a prompt that ends on a complete character, no banned letter is emitted, whole or byte by byte (the two exceptions: ARCHITECTURE.md section 4.3; the plugin: section 6).
- Models: Qwen2.5-0.5B-Instruct (GGUF and safetensors) and Qwen4-35B-A3B (NVFP4 W4A16 safetensors); example profiles `example-chat` (llama.cpp, CPU), `example-sglang-chat` (SGLang, one GPU), `qwen4-rtx5090-chat` (vLLM, a 26.0 GB budget on one RTX 5090 that leaves room for two small services, 16 sequences; its figures were measured with those services stopped, and whether 16 sequences hold while they run is open: [knowledge/operations/memory-and-concurrency.md](knowledge/operations/memory-and-concurrency.md)), `qwen4-rtx5090-dedicated-chat` (the whole card, 48 sequences), `qwen4-rtx5090-dedicated-mtp-chat` (the whole card, MTP, 12 sequences) and `qwen4-rtx5090-dedicated-vision-chat` (the whole card with image input, 40 sequences).

Not implemented: the regular-expression realization of `script_guard`; its tail rule on SGLang v1.0.0 and llama.cpp b13043, where a banned letter can still be spelled byte by byte; the `PromptPatch` primitive; `strict: true` in a tool definition, forwarding the reasoning of earlier tool-call turns to the engine, tool calling inside `measure` and `evaluate`, normalizing `finish_reason` across engines and repairing a call cut by `max_tokens`; measures declared per technique (a technique's effect is read from `measure` or `evaluate` runs with and without it); a reasoning token budget on llama.cpp; techniques that need several engine calls; draft-model speculative decoding; fetching a draft model; the planner's step 8 (combinations with process primitives) and process slots (a launch setting that fills a request slot), both designed in ARCHITECTURE.md sections 4.4 and 4.6 and left out until an adapter declares a case; bounds on a request's cost other than the engine's declared entry limits and the profile's own (images per prompt, the pixel cap, requests with images in flight, `n` up to `parallel`); video, audio and file input, image addresses other than `data:` URLs, `detail` values other than `auto`, and image input on llama.cpp and SGLang; normalizing streamed `usage` and choice ids across engines; passing a list of text parts to the engine unchanged (the gateway joins them with newlines, ARCHITECTURE.md section 7). Serving several profiles from one `serve`: the gateway routes by model name, but the command serves one profile. Selecting one GPU among several: a positive `hardware.gpus` gives the engine every device. The assistant's `refusal` fields and the deprecated `functions` API (audio parts: the video, audio and file input above). The `/v1/responses`, `/v1/completions` and `/v1/embeddings` endpoints, awaiting an operator decision on scope.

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
