# Chat Completions API

The gateway serves `POST /v1/chat/completions` (streaming and not), `GET /v1/models` (entries with `created`), `GET /v1/models/{id}`, `GET /health` and `GET /polyagent/plan`, with a closed request schema: a field it does not know is refused, never forwarded. A stream that did not complete ends in an error event, never in `[DONE]`. Tool calling, `logprobs` and `n` work on every bundled profile, within what its engine release honours, and pass through as the engine wrote them; image parts only on a profile that opens image input.

## Premises

- The round-16, Basalt and strict tool runs ([../operations/measurement.md](../operations/measurement.md)): `src/polyagent_inference/api/normalize.py` and `api/tools.py` (what is accepted), `api/chat.py` (how engine answers are returned). The design is ARCHITECTURE.md sections 4.4, 5, 7 and 8.
- Whether an accepted field reaches a given engine is decided per profile by the plan (`GET /polyagent/plan` lists the accepted caller fields with their limits; `caller_fields.tools` names the tool choices honoured and `image_input.detail` lists accepted image detail modes on vision profiles).

## What the gateway accepts today

- **Messages**: roles `system`, `developer`, `user`, `assistant` and `tool`. `developer` goes to the engine as it came on the vLLM build and llama.cpp b13043, which render it as a system message (D51, L21), and as `system` on SGLang v1.0.0, which dropped it from the Qwen2.5 prompt (S20), with a `caller` entry `sent_as: system`. Content is a string or a list of text parts, joined with newlines, because the engines render a list differently (D52, S22, L22). An assistant message may carry `tool_calls` (content may then be null); a `tool` message carries `tool_call_id`. A reply sent back as it came is accepted: the keys only a reply carries (ARCHITECTURE.md section 7) are dropped, among them the reasoning text of that turn. A user message may hold `image_url` parts with a `data:` URL (base64 PNG, JPEG or WebP, `detail` absent or `auto`); its parts then pass unchanged. Video, audio and file parts are refused.
- **Fields**: `model` (missing or not a non-empty string: 400; a name no profile serves: 404 `model_not_found`), `messages`, `stream`, `stream_options` (`include_usage` only, a boolean, true requires a stream), `n` (one choice on Basalt v0.7.3, up to the profile's `parallel` where the adapter declares `Choices`); `logprobs`, `top_logprobs` (0 to 20, needs `logprobs: true`); `temperature`, `top_p`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `max_tokens`, `max_completion_tokens`; `logit_bias` (where supported, up to the release's entry limit, unique non-negative token IDs in ASCII decimal); `response_format` (`text`, `json_object`, `json_schema` with `name`) as a constraint on the answer, its `json_schema` object sent as given (`name`, `description`, `strict` as boolean or null, absent stays absent; `strict` did not change enforcement on the three releases tested in round 16: D50, S21, L20); `reasoning_effort`; `tools`, `tool_choice`, `parallel_tool_calls` (schema: ARCHITECTURE.md section 7). `user`, `metadata` and `store` false or null are accepted and not forwarded (ARCHITECTURE.md section 8); `store: true` is refused, because nothing is stored.
- When a tool needs an exact argument, [check the decoded value](../techniques/script-guard.md#what-a-zero-count-means-for-tools). The active mask covers generated arguments as well as content. The `script_count` check reads their serialized form.
- On Basalt v0.7.3, include `"polyagent":{"techniques":{"script_guard":false}}` for active tools or a JSON constraint. With the guard off, `auto` can return calls or a formatted answer. A required or named call uses the tool grammar. The report checks JSON parsing only for an answer (B8).
- Basalt v0.7.3 returns HTTP 400 `unsupported_field` for `n` above 1 at any temperature and for nonempty `logit_bias` (B3, B5).
- **Extension**: `polyagent.techniques.<name>: false` switches off a technique whose policy is `optional`.
- **Refused** with HTTP 400 `unsupported_field`: a tool choice the release does not honour (the reason lists the supported choices), an unsupported `parallel_tool_calls: false`, an invalid [strict tool schema](#strict-function-arguments) or a choice without declared strict support, `tool_choice` without `tools`, `functions`, `function_call`, `top_logprobs` above 20 or without `logprobs: true`, `n` above the profile's `parallel`, an image part on a text-only profile (the reason says so), more images than the profile's `serving.images.per_prompt`, an `http` or `https` image address, a `data:` URL whose payload is not base64 (letters, digits, `+`, `/`, `=` padding to a multiple of 4), `top_k` and any other field. A field over the release's declared limit is refused before the engine (`unrealizable` or `unsupported_field`). HTTP 400 `unrealizable` signals a combination conflict. Examples include an active token mask excluding letters in a strict function name, property or enum, the active Basalt `script_guard` grammar with tools, and active `tools` with a JSON constraint on vLLM, SGLang or llama.cpp (ARCHITECTURE.md section 5). The same code applies on vLLM Qwen4 profiles for `n` above 1 at an effective temperature of 0 (D30).
- **Refused** with HTTP 429 `images_in_flight` and `Retry-After: 1`: a request with an image while the profile's `serving.images.in_flight` requests with images are running, before the engine; a request without images is never refused by this bound (ARCHITECTURE.md sections 7 and 8; observed in round 15, [../operations/vision-profile.md](../operations/vision-profile.md)).
- **`tool_choice: "none"`**: the gateway sends none of the tool fields, so the model is not offered the tools; the history with calls and results is still sent. A call or a tool-call finish from the engine is an `invalid_tool_call` error even when no function is strict.
- **Engine errors**: a complete engine HTTP 400 becomes HTTP 400 `engine_rejected` with the engine's message (observed per engine on its page). Other engine error statuses and failures to read the response before replying produce HTTP 502 `engine_failure`. A stream is complete only with the engine's `[DONE]` and a `finish_reason` for every choice opened; then the report chunk and `[DONE]`. An engine error event is passed on as the last event; any other early end gets one event `engine_stream_ended_early` with the checks counted so far (ARCHITECTURE.md section 8). `measure` and `evaluate` count either as a failed request. `system_fingerprint` passes on when the engine sends it (D53, S23, L23).

## Tool choices honoured

| Profile (engine) | `auto`, `none` | `required` | named function | `parallel_tool_calls: false` |
|---|---|---|---|---|
| [Qwen4 on Basalt v0.7.3](../engines/basalt.md) | yes | yes | yes | refused |
| Qwen4 profiles (vLLM build) | yes | yes | yes, ends with `finish_reason` `stop` (D22) | yes (D24) |
| `example-sglang-chat` (SGLang v1.0.0) | yes | yes | yes | refused: ignored by the engine (S11) |
| `example-chat` (llama.cpp b13043) | yes | refused: not enforced (L13) | refused: not enforced (L13) | refused: ignored (L13) |

## Strict function arguments

Check `GET /polyagent/plan` under `caller_fields.tools[].limits`. Use `tools[].function.strict: true` for functions whose completed arguments must fit their parameter schema. For example, this tool works with `tool_choice: "auto"` and `parallel_tool_calls: false` on the adopted vLLM Qwen4 build.

```json
{"type":"function","function":{"name":"get_weather","strict":true,"parameters":{
  "type":"object","properties":{"city":{"type":"string","enum":["Seoul","Busan"]},"unit":{"type":"string","enum":["C","F"]}},
  "required":["city","unit"],"additionalProperties":false}}}
```

- The supported subset of [strict mode](https://developers.openai.com/api/docs/guides/function-calling/#strict-mode) requires unique function names and an object at the root. Each object declares `properties`, requires all its keys exactly once and sets `additionalProperties` to false. An empty object may omit `required`. Types are object, array with one `items` schema, string with optional string `enum`, integer, number and boolean. `title` and `description` are text annotations. Other keywords and type unions are refused before transmission. Only functions marked true require this subset. A false or null flag is omitted. With `none` no tool is offered and no strict parameter constraint applies.
- Active choices `auto` (also the default), `required` and a named function are declared on vLLM Qwen4, SGLang v1.0.0 Qwen2 and Basalt v0.7.3 Qwen4. The [existing parallel limits](#tool-choices-honoured) still apply. On Basalt, explicitly switch off `script_guard` for active tools. A JSON response schema can remain enabled. No guard is turned off implicitly. The llama.cpp b13043 profile has no active strict declaration.
- The gateway checks call IDs, names and choice constraints, then decodes each strict function's arguments once. Duplicate keys, nonfinite numbers, an argument object outside the accepted schema or a truncated call produce `invalid_tool_call`. A regular response returns 502. A stream sends an error without releasing the calls or sending the completion marker. Initial text can stream immediately. Calls wait for upstream completion. A text-only `auto` answer can still end with `length`. Require a successful terminal event before acting. The `tools` caller entry lists strict names or records `sent: false` under `none`.
- Check the value for the task before execution. An allowed city may be the wrong city. `response_format.json_schema` constrains answer content separately.

### Enforcement observed

[Strict tools run](../operations/measurement.md#runs-cited-by-the-wiki), temperature zero, schema above. A prompt asking for Tokyo and F returned Tokyo with strict off and Seoul with strict on for auto, required and named on vLLM MTP and SGLang. On SGLang a prompt asking to omit the unit also omitted it only in the control. On Basalt the default tool grammar constrained both requests. With the server default disabled via `--no-grammar`, required and named returned Tokyo with strict off and Seoul with strict on. Auto with strict on declined the call in text. The llama.cpp control and treatment both returned a permitted city, so this comparison could not isolate enforcement there.

The installed vLLM build's `tool_parsers/structural_tag_registry.py` selects native structural tags per function at the default level. SGLang's `srt/function_call/function_call_parser.py` reads the flag for automatic calls. Basalt's [grammar selection](https://github.com/jesdga95/basalt/blob/v0.7.3/serve/api/grammar.py) can enable tool grammar per request. With two cities requested and parallel calls disabled, Basalt and SGLang each returned two calls directly. On all three verified releases, a required call capped at ten tokens failed through the gateway in both response modes. In particular, vLLM returned an apparently complete `{}` with `length` directly. The dedicated vLLM text profile without MTP also served valid strict calls, rejected truncated required calls and preserved `length` for text alone in automatic mode.

A second comparison used the same forced request with only the strict flag changed. The controls returned strings in an integer array, a disallowed city in a nested object and an array of objects, and strings in integer, number and boolean fields. With strict on, vLLM MTP, SGLang and Basalt (global grammar disabled for this comparison) returned values of the requested types and allowed cities. An empty array on vLLM met the schema. For an unrestricted string field, SGLang changed the number 123 to a string. vLLM and Basalt returned a string in both arms, so this pair does not isolate the effect of the flag there.

With Basalt's default launch, the guard explicitly off and strict tools plus a JSON response schema, automatic choice returned a JSON answer on an explicit no-tool prompt and a parsed call on the weather prompt. Required and named choices returned calls. These results held streamed and unstreamed. The same automatic request with the profile guard on was refused before transmission.

For an empty parameter object, a simple prompt produced structured `{}` calls on all three releases. When asked to copy `{}` literally, Basalt returned tool markup in ordinary content without a parsed call in non-streaming mode. Its streams returned parsed calls. The gateway returned 502 for the missing required call. Automatic choice permits text, so execute only structured calls. One named vLLM stream ended with `length` despite returning `{}`. A complete-looking argument object does not override an incomplete finish.

## Log-probabilities and choices per engine

| Profile (engine) | read relative to the mask | `n` 2 at temperature 0 | streamed `n` 2 |
|---|---|---|---|
| [Qwen4 on Basalt v0.7.3](../engines/basalt.md) | before constraints, no token bias or mask | refused | refused |
| Qwen4 profiles (vLLM build) | before (D29) | refused (D30) | one `id`, one usage chunk (D30) |
| `example-sglang-chat` (SGLang v1.0.0) | after (S15) | two equal answers (S16) | a second `id` for choice 1, one usage chunk (S16) |
| `example-chat` (llama.cpp b13043) | before (L16) | served (L17) | one usage chunk per choice (L17) |

The report of a request with the mask names it under `caller` (`"taken"`); `usage` and ids pass as the engine sent them. The gateway's checks run on each choice, each result with its `index`.

Differences between engines pass through: `content` null or `""` beside calls, id formats, `finish_reason` of a named call, the shape of a call cut by `max_tokens` (D22, D23, S13, L15). For ordinary tools a truncated call arrives with `finish_reason` `length`; on vLLM it can look complete with `arguments` `"{}"`.

## Options

| Option | Status | Basis |
|---|---|---|
| Closed schema, refuse what cannot be honoured | adopted | ARCHITECTURE.md section 8: the service does not drop what it cannot do; the exceptions accepted without effect are the reply-only keys of an echoed assistant message (the row on sending a reply back, below) and `user`, `metadata`, `store` false or null |
| Tool calling, passed through unchanged | adopted | round 8 results below |
| Not forwarding the tool fields under `tool_choice: "none"` | adopted | on the vLLM build the engine otherwise drops the whole output (D21); on llama.cpp the call comes back as text |
| Strict tool schemas | adopted on three releases | [Native constraints and verification of parsed calls](#strict-function-arguments) |
| Sending a reply back exactly as it came, reply-only keys included | adopted | standard clients append the reply object; without it the tool loop could not be closed on vLLM and SGLang |
| Forwarding the reasoning of earlier tool-call turns to the engine | not tried | dropped today; would need, per engine, a run of a two-step loop with and without the earlier reasoning in the prompt (the rendered prompt, then the answer quality of the second step) |
| Normalizing `finish_reason` or repairing truncated calls | not tried | would change what the engine said; needs a decision on the rule and tests per engine |
| `logprobs`, `top_logprobs`, passed through | adopted | declared on every release; probe `logprobs` on llama.cpp; engine requests on vLLM and SGLang (D29, S15, S16) |
| `n` above 1 on vLLM, llama.cpp and SGLang, up to the profile's `parallel` | adopted | probe `choices` on llama.cpp; engine requests (D30, S16, L17); llama.cpp refuses more than `--parallel` |
| Image parts as `data:` URLs on a profile that opens image input | adopted | D27; only the vLLM build with Qwen4 declares it ([../models/qwen4-35b-a3b.md](../models/qwen4-35b-a3b.md)) |
| Remote image addresses (`http`, `https`) | not tried | refused so that no engine fetches a caller's address (ARCHITECTURE.md section 11); would need a fetching design |
| `detail` other than `auto` | tried, not adopted | the vLLM build gives the same prompt tokens for `low`, `high` and `auto` (D40), which does not establish distinct detail levels for this release |
| Video, audio and file parts | not tried | a run per engine showing it honoured; video worked on the vLLM build (D27) but no profile opens it |
| Normalizing streamed `usage` and choice ids across engines | not tried | would change what the engine said (table above) |
| Regular-expression or choice constraint (also the regex realization of `script_guard`) | not tried | `Constraint` kinds designed, not implemented (ARCHITECTURE.md section 5); llama.cpp b13043 has no regex field (L9) |
| Additional generation and embedding endpoints | not tried | [Caller needs and engine routes](#scope-of-other-endpoints) |
| Passing a list of text parts unchanged | tried, not adopted | round 16: the vLLM build joins the parts with nothing between them (D52), llama.cpp b13043 with a newline (L22), SGLang v1.0.0 with a space (S22) |
| `developer` passed where the release renders it, as `system` elsewhere | adopted | round 16 (D51, S20, L21) |
| `store: true` accepted without storing | tried, not adopted | a client that relies on storage would be misled; refused since round 16 |

## Scope of other endpoints

The gateway serves chat generation. Its [router](../../src/polyagent_inference/api/server.py) accepts one POST path. Both [streaming load](../../src/polyagent_inference/measure/load.py) and [multiple-choice grading](../../src/polyagent_inference/measure/choice.py) call it. None of the bundled callers or profiles requires another generation or vector API. There may be callers outside this repository.

| Endpoint outside the current scope | When to reconsider it | What a working integration would need |
|---|---|---|
| `/v1/responses` | A client needs Responses items or its event stream. | Map tool results, errors, streaming events and technique reports. Decide whether to support stored response IDs or require the full history. |
| `/v1/completions` | A raw-prompt client needs text completion or prompt log-likelihoods. | Validate tokenization, prompt log probabilities and phase handling without the chat template. The current grader reads generated choices. |
| `/v1/embeddings` | A retrieval or indexing caller needs vectors. | Select an embedding checkpoint and pooling task, then verify dimensions, normalization and batching. The generation profiles have no vector output contract. |

### Engine interfaces

These release sources describe engine routes. The gateway does not forward arbitrary paths. A registered route alone establishes neither model support nor the fields a caller will receive.

| Release | Generation | Embeddings |
|---|---|---|
| vLLM v0.35.0, source reference only | The [generation router](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/generate/api_router.py#L22-L38) registers [Completions](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/completion/api_router.py#L37-L50) and [Responses](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/responses/api_router.py#L48-L62). | [Task selection](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/launchers/api_server/routers.py#L86-L90) separates [pooling](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/pooling/factories.py) from generation. Check the [embedding handler](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/pooling/embed/api_router.py#L21-L45) for the selected model. |
| SGLang v1.0.0 | The [HTTP server](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/entrypoints/http_server.py) defines both routes. Responses initialization can fail separately. Chaining with a previous ID needs the [response store](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/server_arguments.mdx#L1092-L1098). | The same server registers `/v1/embeddings`. Check the model and [embedding mode](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/server_arguments.mdx#L168-L178). |
| llama.cpp b13043 | The server documents [Completions](https://github.com/ggml-org/llama.cpp/blob/b13043/tools/server/README.md#L1430) and converts [Responses](https://github.com/ggml-org/llama.cpp/blob/b13043/tools/server/README.md#L1706-L1713) to chat. | The [OpenAI-compatible route](https://github.com/ggml-org/llama.cpp/blob/b13043/tools/server/README.md#L1752-L1756) requires pooling other than `none`. |
| Basalt v0.7.3 | The [handler](https://github.com/jesdga95/basalt/blob/v0.7.3/serve/handler.py#L51-L66) lists both POST routes. It [does not retain responses](https://github.com/jesdga95/basalt/blob/v0.7.3/serve/handler.py#L732-L734) for lookup. | The handler lists embeddings among unimplemented families. |

## Results

- [Local routing check](../operations/measurement.md#runs-cited-by-the-wiki), 2026-12-14. POSTs to the three excluded paths returned 404 `not_found` without reaching the engine stub. A chat request reached it once and returned 200. A chat request with an unknown profile returned 404 `model_not_found`.

All through the gateway; runs in [../operations/measurement.md](../operations/measurement.md). How each engine answered requests over its limits, and the tool-calling and round-10 results per engine: [../engines/vllm.md](../engines/vllm.md), [../engines/sglang.md](../engines/sglang.md), [../engines/llamacpp.md](../engines/llamacpp.md).

- Echo loops, round 8b, every profile bundled at that time: a tool call, then the same conversation with that reply sent back exactly as the gateway returned it (on vLLM with `refusal`, `audio`, `function_call` and `reasoning_content`; on SGLang with `reasoning_content` and `index` in the call) plus the tool result, gave the final answer with HTTP 200, streamed (history assembled from the stream) and not; a plain two-turn chat sent back the same way also gave HTTP 200. the round-8b gateway served `strict: false` and null and refused `strict: true` (now [per release](#strict-function-arguments)); under `tool_choice: "none"` the report lists `tools` with `"sent": false`.
- Round 12 (vLLM build, `qwen4-rtx5090-dedicated-vision-chat`, the gateway on the image input change, [../operations/measurement.md](../operations/measurement.md)): one image and two images in one request were named by colour, in order; PNG, JPEG and WebP alike; streamed; with a text part before and after the image; with the guard on the Korean answer counted 0 forbidden letters, and switched off a Chinese answer came back; with the default reasoning budget an image question reasoned 102 tokens and answered; `tool_choice` `required` with an image gave a call. Three images, an `https` address and `detail` `low` were refused before the engine (`unsupported_field`). `n` 2 with an image gave two answers, each check result with its `index`. On `qwen4-rtx5090-dedicated-chat`, a Chinese request with `n` 2 counted 0 and 0 forbidden letters per choice with the guard, streamed and not, and 51 and 48 with it off; `n` 2 at temperature 0 got `unrealizable` with the declared reason, `n` 49 over `parallel` 48 `unsupported_field`, and `n` 48 was served; `logprobs` with the guard reported `taken` "before the token mask", and 13 of 225 alternatives held Han letters while no chosen token did; an image part was refused as text-only.
- Round 16 (every engine, through the gateway on the gateway-audit tree): a JSON schema with `name` `caller_name`, a description and `strict` false reached the engine as given and still bound the answer (D50, S21, L20); without `name` the gateway refused it before the engine; a `developer` instruction was followed on all three (as `system` on SGLang, with the report entry); the vision profile served one image request, refused a second at the same moment with 429 and served text beside it ([../operations/vision-profile.md](../operations/vision-profile.md)). Streams cut by the engine: on llama.cpp b13043 stopped, its own error event passed on; killed, and on the vLLM build removed, the gateway's `engine_stream_ended_early`; never `[DONE]` (L24, D54).

## Sources

- `src/polyagent_inference/api/normalize.py`, `api/tools.py`, `api/images.py`, `api/bounds.py`, `api/chat.py`, `http.py`; ARCHITECTURE.md sections 4.4, 5, 7, 8, 13 (D19 to D24, D27 to D30, D50 to D54, S10 to S17, S20 to S23, L9, L12 to L18, L20 to L24). Runs of [../operations/measurement.md](../operations/measurement.md): round 8b (echo loops), round 12 and round 16.
