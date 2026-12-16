# PROJECT.md — Polyagent Inference

> Product scope and prerequisites: [README.md](README.md)
> Design: [ARCHITECTURE.md](ARCHITECTURE.md)
> Governance: [base guide](AGENTS.md) and the [project rule](.claude/rules/project/polyagent-inference.md). Clients that do not load `.claude/rules/project/` should read the project rule directly.
> Commands: [REFERENCE.md](REFERENCE.md)

## Overview

Version: [project.version in pyproject.toml](pyproject.toml).

The service design is in [ARCHITECTURE.md](ARCHITECTURE.md); its section 13 says which engine facts were read and which were observed. Current operating decisions and measured limits are in the knowledge wiki ([knowledge/index.md](knowledge/index.md)).

Implemented:

- The planner, per-request resolution, the OpenAI-compatible gateway (`POST /v1/chat/completions`, streaming and non-streaming, with roles `system`, `developer`, `user`, `assistant` and `tool`, a JSON schema passed to the engine as given, and a stream that did not complete ending in an error event, never in `[DONE]`; `GET /v1/models`, `GET /v1/models/{id}`, `GET /health`, `GET /polyagent/plan`, `POST /polyagent/plan` for a single request) and the command line (`fetch`, `plan`, `render`, `up`, `down`, `identify`, `serve`, `probe`, `measure`, `evaluate`).
- Measurement (`measure/`): `measure`, a streaming load over a concurrency sweep with time to first token, time per output token, chunk gaps, throughput, the gateway's check totals and service-level objectives, optionally with a generated image of a new colour in each request (`--image`), so the engine caches none, at levels up to the profile's limit of requests with images; `evaluate`, multiple-choice accuracy on the operator's questions and the paired McNemar comparison of two runs.
- Engine adapters and probes for [Magnitude 0.3.33](knowledge/engines/magnitude.md), [Basalt v0.7.3](knowledge/engines/basalt.md) and [vLLM `0.35.0rc1.dev499+gf07ca0633`](knowledge/engines/vllm.md). The `Engine` base class holds the shared selection rule.
- Techniques: `script_guard` (token masks for `forbid` and `allow`, GBNF when a `forbid` mask cannot be planned or for either list where the engine has no mask), `sampling_preset`, `reasoning_policy` (`effort`, a reasoning token `budget`, or both), `kv_cache_precision`, `speculative_decoding` (`mtp` and `ngram` on the adopted vLLM release, MTP with `gpu_memory_gb` 29.0, and `mtp` and `dflash2` on Basalt v0.7.3 (ARCHITECTURE.md section 13, B4, D17 and D18)).
- Tool calling with `auto`, `none`, `required` and named functions on Qwen4. All bundled profiles can honour `parallel_tool_calls: false` for [guarded strict auto requests](knowledge/api/chat-completions.md#guarded-serial-calls). The gateway omits tool fields for `none` and validates [strict function arguments](knowledge/api/chat-completions.md#strict-function-arguments) before releasing calls.
- Image input (`ImageInput`), opened per profile by `serving.images` (images per prompt, pixel cap, and requests with images in flight at once, beyond which the gateway answers HTTP 429): available on the vLLM build with the `qwen4` family, [Basalt v0.7.3](REFERENCE.md#basalt-on-one-rtx-5090) with Qwen4-35B-A3B and [Magnitude 0.3.33](REFERENCE.md#magnitude-on-one-rtx-5090) with its pinned projector; image parts as `data:` URLs (PNG, JPEG, WebP), passed through unchanged; every profile without it is text-only (ARCHITECTURE.md sections 5 and 7).
- `logprobs` and `top_logprobs` (`LogProbs`, `top_logprobs` 0 to 20) and `n` (`Choices`, at most the profile's `parallel`, one choice only for Basalt and Magnitude), passed through where declared. Magnitude does not return log probabilities. Each `LogProbs` capability declares whether it reads log-probabilities before or after a token mask, and the gateway's checks run on every choice (ARCHITECTURE.md sections 5, 7 and 8).
- For each request the resolver selects the first eligible combination that fits the slots, passes `Engine.check` and builds within the merged field limits (ARCHITECTURE.md section 4.6). Check [native tool limits](knowledge/api/chat-completions.md#tool-choices-honoured) separately from guarded serial calls. Use `POST /polyagent/plan` with the complete request to check how tools, output constraints, reasoning and sampling settings interact on the selected profile.
- The vLLM logits processor plugin for `TokenMask` (`plugins/vllm/`), with the tail rule of `script_guard`: on the adopted vLLM build, through the gateway's chat path and for a prompt that ends on a complete character, no banned letter is emitted, whole or byte by byte (the two exceptions: ARCHITECTURE.md section 4.3; the plugin: section 6).
- Models: Qwen4-35B-A3B (NVFP4 W4A16 safetensors, Basalt NVFP4 pack and Magnitude split NVFP4 GGUF). Example profiles include [qwen4-rtx5090-magnitude-chat](REFERENCE.md#magnitude-on-one-rtx-5090) (native server on a dedicated GPU), [qwen4-rtx5090-basalt-chat](REFERENCE.md#basalt-on-one-rtx-5090) (dedicated GPU, DFlash 2, 28 slots and an optional answer grammar), `qwen4-rtx5090-chat` (vLLM, a 26.0 GB budget on one RTX 5090 that leaves room for two small services, 16 sequences; its figures were measured with those services stopped, and whether 16 sequences hold while they run is open: [knowledge/operations/memory-and-concurrency.md](knowledge/operations/memory-and-concurrency.md)), `qwen4-rtx5090-dedicated-chat` (the whole card, 48 sequences), `qwen4-rtx5090-dedicated-mtp-chat` (the whole card, MTP, 12 sequences) and `qwen4-rtx5090-dedicated-vision-chat` (the whole card with image input, 40 sequences).

Not implemented: the regular-expression realization of `script_guard`; the `PromptPatch` primitive; forwarding the reasoning of earlier tool-call turns to the engine, tool calling inside `measure` and `evaluate`, normalizing `finish_reason` across engines and repairing a call cut by `max_tokens`; measures declared per technique (a technique's effect is read from `measure` or `evaluate` runs with and without it); techniques that need several engine calls; speculative decoding with a separately fetched draft model; the planner's step 8 (combinations with process primitives) and process slots (a launch setting that fills a request slot), both designed in ARCHITECTURE.md sections 4.4 and 4.6 and left out until an adapter declares a case; bounds on a request's cost other than the engine's declared entry limits and the profile's own (images per prompt, the pixel cap, requests with images in flight, `n` up to `parallel`); video, audio and file input, image addresses other than `data:` URLs, `detail` values other than `auto`; normalizing streamed `usage` and choice ids across engines; passing a list of text parts to the engine unchanged (the gateway joins them with newlines, ARCHITECTURE.md section 7). Serving several profiles from one `serve`: the gateway routes by model name, but the command serves one profile. Selecting one GPU among several: a positive `hardware.gpus` gives the engine every device. The assistant's `refusal` fields and the deprecated `functions` API (audio parts: the video, audio and file input above). The `/v1/responses`, `/v1/completions` and `/v1/embeddings` endpoints are [outside the current chat scope](knowledge/api/chat-completions.md#scope-of-other-endpoints).

## Layout

- `src/polyagent_inference/`: the package; [ARCHITECTURE.md § 9](ARCHITECTURE.md#9-package-layout-and-extension) lists its modules.
- `plugins/vllm/`: the separate distribution `polyagent_vllm`, loaded inside the vLLM engine.
- `tests/`: the package tests and the base lock test; `plugins/vllm/tests/`: the plugin's tests.
- `.devcontainer/`: the development container from the base, with product names.
- `scripts/update_devcontainer_base.py` and `devcontainer-base.lock.json`: the base pin. See [DEVCONTAINER-BASE.md](DEVCONTAINER-BASE.md).
- `scripts/meta/code-guideline-scan.py`: measures what [CODE-GUIDELINES.md](CODE-GUIDELINES.md) asks an audit to look at.
- `knowledge/`: the project's knowledge wiki (operating evidence by domain: `api/`, `engines/`, `models/`, `techniques/`, `operations/`); [knowledge/README.md](knowledge/README.md) is its schema and [knowledge/index.md](knowledge/index.md) its catalogue.

## Distribution

- **GitHub** (origin): `mememade-github/polyagent-inference`
- **Attribution**: [README.md § License & attribution](README.md#license--attribution)
