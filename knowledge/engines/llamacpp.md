# llama.cpp

The llama.cpp adapter serves release b13043, the newest build tag with a server image on 2026-12-09, and has run only on CPU with Qwen2.5-0.5B-Instruct. It carries a token mask, constraints, tool calls (`auto` only), `logprobs` and `n` as request fields; reasoning, KV cache precision and speculative decoding are documented but not declared.

## Premises

- Image `ghcr.io/ggml-org/llama.cpp:server-b13043@sha256:fd349ea1…` (L7); facts L1 to L18, L20 to L24 and the observations under them in ARCHITECTURE.md section 13; declarations in section 5.
- Profile `example-chat`: Qwen2.5-0.5B-Instruct Q4_K_M (GGUF), CPU, 8 CPUs, 16 GB, context 4,096 with `parallel` 2 (each slot 4,096 tokens), `script_guard` `forbid` Han, Hiragana, Katakana.

## Options

| Option | Status | Basis |
|---|---|---|
| Strict function arguments | tried, not adopted | [The non-strict control also conformed](../api/chat-completions.md#enforcement-observed). |
| `TokenMask` as `logit_bias` with `false` | adopted | L2; probe `token_mask` |
| Grammar `Constraint` in GBNF | adopted | L3; probe `constraint_script_grammar` (forbidden characters 0) |
| JSON schema through `response_format` | adopted | L1; probe `constraint_json_schema` |
| Tool calls through the chat template (`--jinja`, on by default; L12), `qwen2` family, `tool_choice` `auto` | adopted | probe `tool_calls`; gateway checks below |
| `tool_choice` `required`, a named function, `parallel_tool_calls: false` | tried, not adopted | not enforced or ignored by the engine (L13); refused by the adapter |
| `logprobs`, `top_logprobs` | adopted | probe `logprobs` (round 10, local); values read before the mask (L16) |
| `n`, up to `--parallel` | adopted | probe `choices` (round 10, local); the engine refuses more than its slots (L17) |
| Image input with a multimodal projector file (`mmproj`) | not tried | without one the server answers an image with HTTP 500 (L18); needs a model with a projector, a launch flag and the image probes |
| In-engine logits processor | not tried | the server documents no hook for one (L4) |
| The tail rule of `script_guard`, closing the byte path | not tried | `logit_bias` carries no state across tokens and no hook exists (L4), so a banned letter can still be spelled byte by byte (ARCHITECTURE.md section 4.3) |
| Reasoning budget by `--reasoning-budget` | not tried | a launch flag (L5), a process slot in the design, not implemented (ARCHITECTURE.md section 4.4); needs a model with reasoning markers on llama.cpp and the probe `reasoning_budget` |
| `reasoning_effort` and other reasoning fields (L5) | not tried | not declared; the served model has no reasoning markers |
| Speculative decoding `--spec-type`, `--spec-draft-model` (L6) | not tried | not declared; draft-model speculation and fetching a draft model are not implemented |

The regex constraint: [../api/chat-completions.md](../api/chat-completions.md). KV cache precision on llama.cpp: [../techniques/kv-cache-precision.md](../techniques/kv-cache-precision.md).

## Results

- Probes on `server-b13043` (product `probe`, the llama.cpp runs of [../operations/measurement.md](../operations/measurement.md)): `identify`, `capacity`, `token_mask`, `constraint_json_schema` and `constraint_script_grammar` passed (ARCHITECTURE.md section 12).
- Tool calling (round 8 llama.cpp run on the development host): probes `tool_calls` (a parsed `get_weather` call) and `tools_with_response_format` (the engine refused the pair, L14) passed. Through the gateway: `auto`, streamed and not, gave parsed calls; a two-city prompt two calls; `none` (the tools not sent) a text answer, and with a history of calls and results an answer identical to the one without tools at temperature 0; `required`, a named function, `parallel_tool_calls: false` and `tools` with `response_format` were refused before the engine; with the mask on, an argument asked in Han came back as `" Beijing Roast Duck"` (check count 0) and with it switched off as `北京烤鸭` (count 4); `max_tokens` 8 left the cut call as text in `content` with `finish_reason` `length` (L15).
- Round 8b, the final tree: through the gateway a tool call, then the same conversation with that reply sent back as it came plus the tool result, gave the final answer, streamed and not; a plain two-turn chat sent back the same way also answered.
- The probes `tool_choice_required`, `tool_choice_function` and `parallel_tool_calls_false`, run against this engine as a check of the refusals, failed: no call at the length limit for the first two, two calls for the third.
- Round 10, local (the product's `up`, `probe`, `serve` on the change adding `logprobs` and `n`): all nine probes passed, `logprobs` and `choices` included. Through the gateway: `logprobs` with the mask on reported `taken` "before the token mask"; `top_logprobs` 21 and `top_logprobs` alone got `unsupported_field`; `n` 2 with the guard off counted 34 and 32 Han letters, one check per choice, streamed and not; `n` 3 over `parallel` 2 and an image part were refused before the engine.
- Requests over a limit, through the gateway: a 6,030-token prompt over the 4,096-token slot got engine HTTP 400 (`exceed_context_size_error`), returned as `engine_rejected`; `max_tokens` 1,000,000 was not refused (HTTP 200, `finish_reason` `stop`).
- Round 16, local ([../operations/measurement.md](../operations/measurement.md)): the JSON schema variants, `developer`, text parts and `system_fingerprint` (L20 to L23); stopped while it streamed, the server sent its own error event (L24), which the gateway passed on without `[DONE]`; killed, the gateway sent `engine_stream_ended_early`. All nine probes passed, `tools_with_response_format` on the engine's refusal text.

### Guard and tool arguments

The [2026-12-15 CPU run](../operations/measurement.md#runs-cited-by-the-wiki) sent `Call search_web with exactly this query, verbatim: X` to `example-chat` with the [search tool](../../src/polyagent_inference/engines/tool_probes.py), temperature 0 and a cap of 80 tokens. Each call had an ID and finished with `tool_calls`. The same decoded queries arrived in ordinary replies and after joining streamed arguments through the final `[DONE]`. Spaces inside the quotes are significant.

| Requested query | Mask active | Mask off |
|---|---|---|
| `北京烤鸭` | `" Beijing Roast Duck"` | `"北京烤鸭"` |
| `東京` | `" Tokyo"` | `"東京"` |
| `大阪城` | `" Osaka City"` | `"大阪城"` |

A tool that needs an exact name must check the decoded argument. The guard also applies to generated arguments. A zero count cannot establish fidelity. Turning the mask off alone cannot ensure it either. The weather prompt requesting `東京` gave `Tokyo` in both conditions.

With `Repeat exactly: 中` and two choices the count was zero for each masked choice, three for each control. A separate masked request with `top_logprobs` 2 showed `中` as the leading alternative at the first position while the emitted text was `"China"` (L16). A JSON schema worked with tool choice `none`. With active tools the gateway refused the schema before sending it.

## Sources

- ARCHITECTURE.md sections 4.4, 5, 12, 13 (L1 to L18, L20 to L24).
