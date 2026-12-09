# Chat Completions API

The gateway serves `POST /v1/chat/completions` (streaming and not), `GET /v1/models`, `GET /health` and `GET /polyagent/plan`, with a closed request schema: a field it does not know is refused, never forwarded. Tool calling is not available: the gateway refuses `tools`, `tool_choice` and `parallel_tool_calls`; it is not implemented (PROJECT.md).

## Premises

- Code at commit `0d65a7b`: `src/polyagent_inference/api/normalize.py` (what is accepted), `api/chat.py` (how engine answers are returned). The design is ARCHITECTURE.md sections 7 and 8.
- Whether an accepted field reaches a given engine is decided per profile by the plan (`GET /polyagent/plan` lists the accepted caller fields with their limits).

## What the gateway accepts today

- **Messages**: roles `system`, `user` and `assistant` only, keys `role`, `content`, `name`; content is a string or a list of text parts, joined with newlines. A `tool` role, `tool_calls` in an assistant message and non-text parts (images, audio) are refused.
- **Fields**: `model`, `messages`, `stream`, `stream_options` (`include_usage` only), `n` (1 only); `temperature`, `top_p`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `max_tokens`, `max_completion_tokens`; `logit_bias` (up to the release's entry limit); `response_format` (`text`, `json_object`, `json_schema`) as a constraint on the answer; `reasoning_effort`. `user`, `metadata` and `store` are accepted and not forwarded.
- **Extension**: `polyagent.techniques.<name>: false` switches off a technique whose policy is `optional`.
- **Refused** with HTTP 400 `unsupported_field`: `tools`, `tool_choice`, `parallel_tool_calls` ("not implemented in this version"), `n` other than 1, `logprobs`, `top_logprobs`, `top_k` and any other field. A field over the release's declared limit is refused before the engine (`unrealizable` or `unsupported_field`).
- **Engine errors**: an engine answer 400 becomes HTTP 400 `engine_rejected` with the engine's message; any other engine status, or no answer, becomes HTTP 502 `engine_failure`.

## Options

| Option | Status | Basis |
|---|---|---|
| Closed schema, refuse what cannot be honoured | adopted | ARCHITECTURE.md section 8: the service never drops a field silently |
| Tool calling (`ToolCalls` primitive, `tool` role, `tool_calls` in responses) | not tried | not implemented (PROJECT.md). On vLLM it needs `--enable-auto-tool-choice` with `--tool-call-parser` (V13, read for v0.35.0; D12 for the adopted build), a parser for the `qwen4` family in the adopted build (not yet read), a `ToolCalls` declaration and probe, and a decision on named and required tool choice, which use the structured-outputs backend like a `Constraint` (V13, read for v0.35.0; ARCHITECTURE.md section 5). llama.cpp and SGLang: not checked |
| `logprobs`, `top_logprobs` | not tried | needs a primitive and a declaration per release |
| `n` above 1 | not tried | needs a primitive; several choices per request |
| Regular-expression or choice constraint (also the regex realization of `script_guard`) | not tried | `Constraint` kinds designed, not implemented (ARCHITECTURE.md section 5); llama.cpp b13043 has no regex field (L9) |
| Other endpoints (`/v1/completions`, embeddings) | not tried | each would be a module under `api/` (ARCHITECTURE.md section 7) |

## Results

All through the gateway, 2026-12-09.

- vLLM `0.35.0rc1.dev499+gf07ca0633`, a Qwen4 profile: `max_tokens` 1,000,000 got engine HTTP 400, returned as `engine_rejected`. 1025 `logit_bias` entries got HTTP 400 from the gateway and the engine's request count did not change (ARCHITECTURE.md section 5, declaration table).
- llama.cpp b13043, `example-chat`: a 6,030-token prompt over the 4,096-token slot got engine HTTP 400 (`exceed_context_size_error`), returned as `engine_rejected`; `max_tokens` 1,000,000 was not refused (HTTP 200, `finish_reason` `stop`).
- SGLang v1.0.0, `example-sglang-chat` (`serve` and a client script; rounds 7b and 7c, the latter on `0d65a7b`; runs in [../operations/measurement.md](../operations/measurement.md)): `max_tokens` 1,000,000 got engine HTTP 400 ("at most 4096 completion tokens"), returned as `engine_rejected`; `response_format` `json_object` got HTTP 400 `unsupported_field` (the adapter declares JSON schema only); a JSON schema bound the answer.

## Open questions

- Which tool-call parsers the adopted vLLM build ships, and whether a tool choice and a `Constraint` hold together on it.
- The gateway's own latency cost: [../operations/measurement.md](../operations/measurement.md).

## Sources

- `src/polyagent_inference/api/normalize.py`; ARCHITECTURE.md sections 5, 7, 8, 13 (V13, D12, L9).
- Runs on 2026-12-09 ([../operations/measurement.md](../operations/measurement.md)): the Qwen4 line from the bundled profiles, the llama.cpp line from the llama.cpp runs, the SGLang lines from rounds 7b and 7c.
