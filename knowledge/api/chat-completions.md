# Chat Completions API

The gateway serves `POST /v1/chat/completions` (streaming and not), `GET /v1/models`, `GET /health` and `GET /polyagent/plan`, with a closed request schema: a field it does not know is refused, never forwarded. Tool calling works on every bundled profile within the tool choices its engine release honours; calls pass through as the engine wrote them.

## Premises

- Code at the round-8 tree ([../operations/measurement.md](../operations/measurement.md)): `src/polyagent_inference/api/normalize.py` and `api/tools.py` (what is accepted), `api/chat.py` (how engine answers are returned). The design is ARCHITECTURE.md sections 4.4, 5, 7 and 8.
- Whether an accepted field reaches a given engine is decided per profile by the plan (`GET /polyagent/plan` lists the accepted caller fields with their limits; `caller_fields.tools` names the tool choices honoured).

## What the gateway accepts today

- **Messages**: roles `system`, `user`, `assistant` and `tool`; content is a string or a list of text parts, joined with newlines. An assistant message may carry `tool_calls` (content may then be null); a `tool` message carries `tool_call_id`. A reply sent back as it came is accepted: the keys only a reply carries (ARCHITECTURE.md section 7) are dropped, among them the reasoning text of that turn. Non-text parts (images, audio) are refused.
- **Fields**: `model`, `messages`, `stream`, `stream_options` (`include_usage` only), `n` (1 only); `temperature`, `top_p`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `max_tokens`, `max_completion_tokens`; `logit_bias` (up to the release's entry limit); `response_format` (`text`, `json_object`, `json_schema`) as a constraint on the answer; `reasoning_effort`; `tools`, `tool_choice`, `parallel_tool_calls` (schema: ARCHITECTURE.md section 7). `user`, `metadata` and `store` are accepted and not forwarded.
- **Extension**: `polyagent.techniques.<name>: false` switches off a technique whose policy is `optional`.
- **Refused** with HTTP 400 `unsupported_field`: a tool choice or `parallel_tool_calls: false` the release does not honour (with the honoured ones in the reason), `strict: true` in a tool (`false` or null is dropped), `tool_choice` without `tools`, `functions`, `function_call`, `n` other than 1, `logprobs`, `top_logprobs`, `top_k` and any other field. A field over the release's declared limit is refused before the engine (`unrealizable` or `unsupported_field`).
- **Refused** with HTTP 400 `unrealizable`: `tools` together with `response_format`, unless `tool_choice` is `none` (no engine delivers both; ARCHITECTURE.md section 4.4).
- **`tool_choice: "none"`**: the gateway sends none of the tool fields, so the model is not offered the tools; the history with calls and results is still sent.
- **Engine errors**: an engine answer 400 becomes HTTP 400 `engine_rejected` with the engine's message; any other engine status, or no answer, becomes HTTP 502 `engine_failure`.

## Tool choices honoured

| Profile (engine) | `auto`, `none` | `required` | named function | `parallel_tool_calls: false` |
|---|---|---|---|---|
| Qwen4 profiles (vLLM build) | yes | yes | yes, ends with `finish_reason` `stop` (D22) | yes (D24) |
| `example-sglang-chat` (SGLang v1.0.0) | yes | yes | yes | refused: ignored by the engine (S11) |
| `example-chat` (llama.cpp b13043) | yes | refused: not enforced (L13) | refused: not enforced (L13) | refused: ignored (L13) |

Differences between engines pass through: `content` null or `""` beside calls, id formats, `finish_reason` of a named call, the shape of a call cut by `max_tokens` (D22, D23, S13, L15). A truncated call arrives with `finish_reason` `length`; on vLLM it can look complete with `arguments` `"{}"`.

## Options

| Option | Status | Basis |
|---|---|---|
| Closed schema, refuse what cannot be honoured | adopted | ARCHITECTURE.md section 8: the service does not drop what it cannot do; the one exception is the reply-only keys of an echoed assistant message (the row on sending a reply back, below) |
| Tool calling, passed through unchanged | adopted | round 8 results below |
| Not forwarding the tool fields under `tool_choice: "none"` | adopted | on the vLLM build the engine otherwise drops the whole output (D21); on llama.cpp the call comes back as text |
| `strict: true` tool definitions | not tried | needs a run per engine showing the engine honour it (vLLM's `--tool-strict-level` is untried) |
| Sending a reply back exactly as it came, reply-only keys included | adopted | standard clients append the reply object; without it the tool loop could not be closed on vLLM and SGLang |
| Forwarding the reasoning of earlier tool-call turns to the engine | not tried | dropped today; would need, per engine, a run of a two-step loop with and without the earlier reasoning in the prompt (the rendered prompt, then the answer quality of the second step) |
| Normalizing `finish_reason` or repairing truncated calls | not tried | would change what the engine said; needs a decision on the rule and tests per engine |
| `logprobs`, `top_logprobs` | not tried | needs a primitive and a declaration per release |
| `n` above 1 | not tried | needs a primitive; several choices per request |
| Regular-expression or choice constraint (also the regex realization of `script_guard`) | not tried | `Constraint` kinds designed, not implemented (ARCHITECTURE.md section 5); llama.cpp b13043 has no regex field (L9) |
| Other endpoints (`/v1/completions`, embeddings) | not tried | each would be a module under `api/` (ARCHITECTURE.md section 7) |

## Results

All through the gateway, 2026-12-09; runs in [../operations/measurement.md](../operations/measurement.md).

- vLLM `0.35.0rc1.dev499+gf07ca0633`, a Qwen4 profile: `max_tokens` 1,000,000 got engine HTTP 400, returned as `engine_rejected`. 1025 `logit_bias` entries got HTTP 400 from the gateway and the engine's request count did not change (ARCHITECTURE.md section 5, declaration table).
- llama.cpp b13043, `example-chat`: a 6,030-token prompt over the 4,096-token slot got engine HTTP 400 (`exceed_context_size_error`), returned as `engine_rejected`; `max_tokens` 1,000,000 was not refused (HTTP 200, `finish_reason` `stop`).
- SGLang v1.0.0, `example-sglang-chat` (rounds 7b and 7c): `max_tokens` 1,000,000 got engine HTTP 400 ("at most 4096 completion tokens"), returned as `engine_rejected`; `response_format` `json_object` got HTTP 400 `unsupported_field` (the adapter declares JSON schema only); a JSON schema bound the answer.
- Echo loops, round 8b, every bundled profile: a tool call, then the same conversation with that reply sent back exactly as the gateway returned it (on vLLM with `refusal`, `audio`, `function_call` and `reasoning_content`; on SGLang with `reasoning_content` and `index` in the call) plus the tool result, gave the final answer with HTTP 200, streamed (history assembled from the stream) and not; a plain two-turn chat sent back the same way also gave HTTP 200. `strict: false` and null were served, `strict: true` refused; under `tool_choice: "none"` the report lists `tools` with `"sent": false`.
- Tool calling, round 8, repeated in round 8b on the final tree with the same outcomes (`qwen4-rtx5090-dedicated-chat`): `auto`, `required`, a named function and `parallel_tool_calls: false` each gave parsed calls, streamed and not; `none` with a history of two calls and their results gave a Korean answer from the results; `tools` with `response_format` got `unrealizable` before the engine, and with `tool_choice: "none"` a schema-bound answer. The other profiles: [../engines/vllm.md](../engines/vllm.md), [../engines/sglang.md](../engines/sglang.md), [../engines/llamacpp.md](../engines/llamacpp.md). The mask and tool arguments: [../techniques/script-guard.md](../techniques/script-guard.md).

## Open questions

- The gateway's own latency cost: [../operations/measurement.md](../operations/measurement.md).

## Sources

- `src/polyagent_inference/api/normalize.py`, `api/tools.py`; ARCHITECTURE.md sections 4.4, 5, 7, 8, 13 (D19 to D24, S10 to S13, L12 to L15, L9).
- Runs on 2026-12-09 ([../operations/measurement.md](../operations/measurement.md)): the Qwen4 lines from the bundled profiles and round 8, the llama.cpp lines from the llama.cpp runs, the SGLang lines from rounds 7b, 7c and 8.
