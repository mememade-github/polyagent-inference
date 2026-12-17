# Chat Completions API

The gateway serves `POST /v1/chat/completions` (streaming and not), `GET /v1/models` (entries with `created`), `GET /v1/models/{id}`, `GET /health` and [GET and POST plan inspection](../../REFERENCE.md#service-commands), with a closed request schema: a field it does not know is refused, never forwarded. A stream that did not complete ends in an error event, never in `[DONE]`. The tables below give the profile limits for tools, `logprobs` and `n`. Image parts require a vision profile.

## Premises

- The round-16, Basalt and strict tool runs ([../operations/measurement.md](../operations/measurement.md)): `src/polyagent_inference/api/normalize.py` and `api/tools.py` (what is accepted), `api/chat.py` (how engine answers are returned). The design is ARCHITECTURE.md sections 4.4, 5, 7 and 8.
- Whether an accepted field reaches a given engine is decided per profile by the plan (`GET /polyagent/plan` lists the accepted caller fields with their limits; `caller_fields.tools` names the tool choices honoured and `image_input.detail` lists accepted image detail modes on vision profiles).

## What the gateway accepts today

- **JSON keys and response text**. Use unique keys in each object. Both POST routes reject duplicate request keys with HTTP 400 `invalid_json`. Duplicate keys in an engine body or a stream event can hide a truncated response. The gateway rejects them before releasing calls. In messages and deltas, `content`, `reasoning` and `reasoning_content` must be text or null when present.
- **Messages**: roles `system`, `developer`, `user`, `assistant` and `tool`. The adopted vLLM build renders `developer` as a system message (D51). The gateway joins text parts with newlines (D52). An assistant message may carry `tool_calls` (content may then be null); a `tool` message carries `tool_call_id`. A reply sent back as it came is accepted: the keys only a reply carries (ARCHITECTURE.md section 7) are dropped, among them the reasoning text of that turn. A user message may hold `image_url` parts with a `data:` URL (base64 PNG, JPEG or WebP, `detail` absent or `auto`); its parts then pass unchanged. Video, audio and file parts are refused.
- **Fields**: `model` (missing or not a non-empty string: 400; a name no profile serves: 404 `model_not_found`), `messages`, `stream`, `stream_options` (`include_usage` only, a boolean, true requires a stream), `n` (one choice on Basalt v0.7.3, up to the profile's `parallel` where the adapter declares `Choices`); `logprobs`, `top_logprobs` (0 to 20, needs `logprobs: true`); `temperature`, `top_p`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `max_tokens`, `max_completion_tokens`; `logit_bias` (where supported, up to the release's entry limit, unique non-negative token IDs in ASCII decimal); `response_format` (`text`, `json_object`, `json_schema` with `name`) as a constraint on the answer, its `json_schema` object sent as given (`name`, `description`, `strict` as boolean or null, absent stays absent; `strict` did not change enforcement on the vLLM build, D50); `reasoning_effort`; `tools`, `tool_choice`, `parallel_tool_calls` (schema: ARCHITECTURE.md section 7). `user`, `metadata` and `store` false or null are accepted and not forwarded (ARCHITECTURE.md section 8); `store: true` is refused, because nothing is stored.
- When a tool needs an exact argument, [check the decoded value](../techniques/script-guard.md#what-a-zero-count-means-for-tools). The active mask covers generated arguments as well as content. The `script_count` check reads their serialized form.
- On [Magnitude 0.3.33](../engines/magnitude.md), place `system` and `developer` instructions first. The gateway reports `developer` as `system` and refuses later instructions. Disable the optional [letter guard](../../REFERENCE.md#magnitude-on-one-rtx-5090) explicitly for native tools, JSON objects or active reasoning. Tools and JSON output conflict even then. The release has no declaration for native strict tools, `json_schema`, log probabilities, caller bias or multiple choices.
- On Basalt v0.7.3, include `"polyagent":{"techniques":{"script_guard":false}}` for native tools or a JSON constraint. With the guard off, `auto` can return calls or a formatted answer. A required or named call uses the tool grammar. The report checks JSON parsing only for an answer (B8).
- Basalt v0.7.3 returns HTTP 400 `unsupported_field` for `n` above 1 at any temperature and for nonempty `logit_bias` (B3, B5).
- **Extension**: `polyagent.techniques.<name>: false` switches off a technique whose policy is `optional`.
- **Refused** with HTTP 400 `unsupported_field`: a tool choice the release does not honour (the reason lists the supported choices), an unsupported `parallel_tool_calls: false`, an invalid [strict tool schema](#strict-function-arguments) or a choice without declared strict support, `tool_choice` without `tools`, `functions`, `function_call`, `top_logprobs` above 20 or without `logprobs: true`, `n` above the profile's `parallel`, an image part on a text-only profile (the reason says so), more images than the profile's `serving.images.per_prompt`, an `http` or `https` image address, a `data:` URL whose payload is not base64 (letters, digits, `+`, `/`, `=` padding to a multiple of 4), `top_k` and any other field. A field over the release's declared limit is refused before the engine (`unrealizable` or `unsupported_field`). HTTP 400 `unrealizable` signals a combination conflict. Examples include an active token mask excluding letters in a strict function name, property or enum, the active Basalt `script_guard` grammar with native tools, and active `tools` with a JSON constraint on the vLLM build (ARCHITECTURE.md section 5). The same code applies on vLLM Qwen4 profiles for `n` above 1 at an effective temperature of 0 (D30).
- **Refused** with HTTP 429 `images_in_flight` and `Retry-After: 1`: a request with an image while the profile's `serving.images.in_flight` requests with images are running, before the engine; a request without images is never refused by this bound (ARCHITECTURE.md sections 7 and 8; observed in round 15, [../operations/vision-profile.md](../operations/vision-profile.md)).
- **`tool_choice: "none"`**: the gateway sends none of the tool fields, so the model is not offered the tools; the history with calls and results is still sent. With choice `none` or no tools in the request, a call or a tool-call finish from the engine is an `invalid_tool_call` error.
- **Engine errors**: a complete engine HTTP 400 becomes HTTP 400 `engine_rejected` with the engine's message. Other engine error statuses and failures to read the response before replying produce HTTP 502 `engine_failure`. Require exactly the requested choices indexed from zero with one finish reason each. An incomplete regular answer returns HTTP 502. A stream also needs the engine's `[DONE]` and no deltas after a choice finishes. Only then does the gateway send the report and `[DONE]`. Only the error field of an upstream error event is relayed as the last event. Any other early end gets one event `engine_stream_ended_early` with the checks counted so far (ARCHITECTURE.md section 8). `measure` and `evaluate` count either as a failed request. `system_fingerprint` passes on when the engine sends it (D53).

## Tool choices honoured

The table covers native tools. For a guarded strict request also check [the serial mechanism](#guarded-serial-calls). Use limits from a single mechanism. POST the complete body to `/polyagent/plan` to check the combination.

| Profile (engine) | `auto`, `none` | `required` | named function | `parallel_tool_calls: false` |
|---|---|---|---|---|
| [Qwen4 on Magnitude 0.3.33](../engines/magnitude.md) | yes | yes | yes | yes |
| [Qwen4 on Basalt v0.7.3](../engines/basalt.md) | yes | yes | yes | refused |
| Qwen4 profiles (vLLM build) | yes | yes | yes, ends with `finish_reason` `stop` (D22) | yes (D24) |

## Strict function arguments

Check `GET /polyagent/plan` under `caller_fields.tools[].limits`. Use `tools[].function.strict: true` for functions whose completed arguments must fit their parameter schema. For example, this tool works with `tool_choice: "auto"` and `parallel_tool_calls: false` on the adopted vLLM Qwen4 build.

```json
{"type":"function","function":{"name":"get_weather","strict":true,"parameters":{
  "type":"object","properties":{"city":{"type":"string","enum":["Seoul","Busan"]},"unit":{"type":"string","enum":["C","F"]}},
  "required":["city","unit"],"additionalProperties":false}}}
```

- The supported subset of [strict mode](https://developers.openai.com/api/docs/guides/function-calling/#strict-mode) requires unique function names and an object at the root. Each object declares `properties`, requires all its keys exactly once and sets `additionalProperties` to false. An empty object may omit `required`. Types are object, array with one `items` schema, string with optional string `enum`, integer, number and boolean. `title` and `description` are text annotations. For the additional value constraints below, check `strict_constraints` in the same declaration. Other keywords and type unions are refused before transmission. Only functions marked true require this subset. A false or null flag is omitted. With `none` no tool is offered and no strict parameter constraint applies.
- Native choices `auto` (also the default), `required` and a named function are declared on vLLM Qwen4 and Basalt v0.7.3 Qwen4. The [existing parallel limits](#tool-choices-honoured) still apply. On Basalt, explicitly switch off `script_guard` for native tools. A JSON response schema can remain enabled. No guard is turned off implicitly.
- The gateway checks IDs, offered names and choice constraints for every call. A complete call needs a string `function.arguments` for [reuse in history](#what-the-gateway-accepts-today). Individual stream fragments may omit the field. Only strict functions require schema validation. Duplicate keys or nonfinite numbers inside strict arguments, a schema violation, missing arguments or a truncated call produce `invalid_tool_call`. A regular response returns 502. A stream sends an error without releasing the calls or sending the completion marker. Native initial text can stream immediately. Calls, including non-strict calls, wait for upstream completion. A text-only `auto` answer can still end with `length`. Require a successful terminal event before acting. The `tools` caller entry lists strict names or records `sent: false` under `none`.
- Compare the decoded path and version with the approved target [before execution](#verifying-tool-outcomes). `response_format.json_schema` constrains answer content separately.

### Guarded serial calls

On the bundled Basalt v0.7.3 and Magnitude 0.3.33 profiles, keep `script_guard` enabled. Mark every function `strict: true` and set `parallel_tool_calls: false` explicitly. Check for `via: "serial_grammar"` on the tools entry of `POST /polyagent/plan`. The vLLM profiles use the native parser and token mask.

- Use `tool_choice: "auto"` or omit the choice when the model may answer directly. The adapter asks the model to avoid repeating completed calls. Inspect the actual proposal when the task calls for a repeat on changed inputs.
- Use `tool_choice: "required"` only when the caller has established that the next step needs a proposal. Offer just the allowed function if the operation is fixed. The grammar excludes the answer branch. Check the target, permitted operation, arguments and [approval](#verifying-tool-outcomes) independently.
- Withhold editing tools for verification alone, a successful check or an undiagnosed execution error. In the [Magnitude 0.3.33 comparison](../operations/measurement.md#engine-choice-and-request-guarantees), a mandatory patch after a missing input file proposed deleting correct code. Even `auto` could propose an edit when a defect was visible but unrelated to the execution error.
- For Basalt v0.7.3 verify the call-only grammar on the selected server with `probe`. Local adapter and grammar checks cover its request and response paths. Magnitude 0.3.33 produced the requested read, edit and retest proposals with a single required function. With `none`, it could include tool markup as ordinary text. Execute only structured calls.
- Apply the strict subset above, including the [bounded ASCII pattern](#strict-value-constraints). For the combined grammar, use booleans, strings, arrays, objects and integers with both bounds. The minimum must be 0 or 1 and the maximum at most 2147483647. The guard must allow ASCII letters for protocol fields and patterns. Floating point, log probabilities, caller stop strings and a separate JSON output constraint are unavailable. A stop string would act on the encoded envelope before decoding. The compiled grammar is capped at 65536 bytes. Magnitude requires reasoning off.
- A direct answer must contain a non-whitespace character. Leading and trailing whitespace is retained. Empty strings remain legal in unconstrained tool arguments, including a list operation's empty query. Treat `blank serial answer` as a failed generation. Check the last committed receipt before retrying a turn. A native `stop` alone cannot establish a valid answer.
- The prompt includes the tool definitions and the tool history. Their tokens and the generated JSON envelope count toward context and usage. The gateway waits for the complete stream before releasing the decoded answer or one validated call with a new ID. A cut, an unexpected native call, duplicate keys, a decoded letter outside the guard or invalid arguments cannot release a call. Text in the answer branch remains text even if it looks like a call.
- Send the decoded delta, finish, optional original usage, report and `[DONE]` as separate events in that order. With LiteLLM 1.113.3, combining the delta and finish delayed the finish until after the empty report event and the client rejected the stream. Check usage against the engine. The proxy returned totals even when the test engine omitted usage.
- In the [Runtime proposal comparison](../operations/measurement.md#engine-choice-and-request-guarantees), automatic choice sometimes answered in text or repeated a completed read. Empty browser lists passed generation and failed the caller's minimum length check. Validate the next operation and arguments before approval. For images choose a [vision profile](../index.md#deployment).

### Strict value constraints

The Qwen4 vLLM build and Basalt v0.7.3 accept integer `minimum` and `maximum`, individually or together, inclusive. Each bound must be an integer. Inverted bounds are refused. Among native mechanisms only the vLLM build also accepts a string `pattern` in this subset.

- Anchor the whole value with `^` and `$`. Use one positive ASCII character class with one bounded repetition `{m,n}` (one to three digits per count, `m <= n`). The class can contain letters, digits, underscore, the ranges `a-z`, `A-Z` and `0-9`, and a final literal hyphen. Literal prefixes and suffixes can contain letters, digits, underscore, slash, hyphen and escaped dots. For example, in JSON use `"pattern":"^/docs/[a-zA-Z0-9_-]{1,64}\\.txt$"`. The field cannot also declare `enum`.
- The gateway checks the entire decoded string, including any trailing newline. The same rules apply inside arrays and nested objects. A release without a requested constraint rejects the request before generation. Setting `tool_choice` to `none` still withholds the entire tool list.

### Enforcement observed

[Value constraints run](../operations/measurement.md#runs-cited-by-the-wiki). With required and named calls on dedicated vLLM, the unconstrained controls returned an incompatible path, 0 and 2147483648. Strict calls returned a matching path and integers within 1 through 2147483647. Automatic choice sometimes declined the call or changed its arguments. With only a lower bound of 3, a required call asking for 2 returned 25. Shorter classes, a numeric suffix, a negative range and one-sided bounds also changed violations into matching values in forced calls.

Basalt v0.7.3 returned the same nonmatching strings with strict on and off. With global tool grammar disabled to isolate the flag, strict still constrained integer bounds, enums, nested objects and scalar types. The gateway therefore refuses a strict pattern on the native tool path. These probes cover particular values. Every successful strict response also passes the gateway check.

[Strict tools run](../operations/measurement.md#runs-cited-by-the-wiki), temperature zero, schema above. A prompt asking for Tokyo and F returned Tokyo with strict off and Seoul with strict on for auto, required and named on vLLM MTP. On Basalt the default tool grammar constrained both requests. With the server default disabled via `--no-grammar`, required and named returned Tokyo with strict off and Seoul with strict on. Auto with strict on declined the call in text.

The installed vLLM build's `tool_parsers/structural_tag_registry.py` selects native structural tags per function at the default level. Basalt's [grammar selection](https://github.com/jesdga95/basalt/blob/v0.7.3/serve/api/grammar.py) can enable tool grammar per request. With two cities requested and parallel calls disabled, Basalt returned two calls directly. On both releases, a required call capped at ten tokens failed through the gateway in both response modes. In particular, vLLM returned an apparently complete `{}` with `length` directly. The dedicated vLLM text profile without MTP also served valid strict calls, rejected truncated required calls and preserved `length` for text alone in automatic mode.

A second comparison used the same forced request with only the strict flag changed. The controls returned strings in an integer array, a disallowed city in a nested object and an array of objects, and strings in integer, number and boolean fields. With strict on, vLLM MTP and Basalt (global grammar disabled for this comparison) returned values of the requested types and allowed cities. An empty array on vLLM met the schema. For an unrestricted string field, vLLM and Basalt returned a string in both arms, so this pair does not isolate the effect of the flag there.

With Basalt's default launch, the guard explicitly off and strict tools plus a JSON response schema, automatic choice returned a JSON answer on an explicit no-tool prompt and a parsed call on the weather prompt. Required and named choices returned calls. These results held streamed and unstreamed. The same automatic request with the profile guard on was refused before transmission.

For an empty parameter object, a simple prompt produced structured `{}` calls on both releases. When asked to copy `{}` literally, Basalt returned tool markup in ordinary content without a parsed call in non-streaming mode. Its streams returned parsed calls. The gateway returned 502 for the missing required call. Automatic choice permits text, so execute only structured calls. One named vLLM stream ended with `length` despite returning `{}`. A complete-looking argument object does not override an incomplete finish.

## Verifying tool outcomes

Compare the original request with the approved target, the execution receipt and the answer the recipient actually received. [Runtime's recorded task evaluation](https://github.com/mememade-github/polyagent-runtime/blob/fe766c6278c31ab8e2ee7884e65045dfc77241b8/REFERENCE.md#evaluate-recorded-tasks) checks effects and final text separately. Keep fresh cases for qualification. An extra user instruction starts a recovery attempt.

- For a requested repair, verify the approved change, the unchanged test, its result on the edited revision and the answer received. Reject edits for verification alone. Repeat the same request before qualifying a route. In [three Magnitude 0.3.33 runs](../operations/measurement.md#engine-choice-and-request-guarantees), one `auto` run completed all five steps and delivered the exact output. The worker requested the required retest after a premature model answer. Two runs stopped after the first failing test, before reading the source.
- Qualify a caller-directed repair separately. Confirm both the worker’s repair workflow and its ability to send [required proposals](#guarded-serial-calls). In an isolated Runtime build, the caller specified the source, failure output, test and expected output. The worker requested a replacement only after reproducing the symptom and obtaining approval to read the file. Both examples passed the approved retest. The requester received a pass statement naming the revision. Inspect the file diff and the command receipt separately.
- Stop on initial success, missing input, stdout matching neither the expected result nor the specified failure, or an exception despite matching stdout. In the same build these controls used no model calls. Check the proposed change even after a match. When another file caused the error, a required call proposed changing correct code. Denial left the files unchanged. If the retest fails, inspect the latest revision before resuming. The failed retest preserved the approved change and returned failure.
- Charge cutoffs against the request budget even when the proxy omits usage. The same worker counted one request and reserved 8,192 tokens after a three-token cutoff.
- For [captured output](https://github.com/mememade-github/polyagent-runtime/blob/fe766c6278c31ab8e2ee7884e65045dfc77241b8/REFERENCE.md#read-a-captured-command-stream), inspect short streams in the command receipt. Only longer streams have an owner page endpoint. For omitted text, match the approved `read_output` receipt to the source step, stream and character range. In the [Magnitude comparison](../operations/measurement.md#engine-choice-and-request-guarantees), the model guessed without reading the page. High effort without the guard improved copying after a read but was unavailable for selecting a guarded serial call.
- When only one current observation is valid, the caller can restrict its reference to a single string `enum`. In the [nine-tool comparison](../operations/measurement.md#engine-choice-and-request-guarantees), Basalt v0.7.3 put a field name in the unrestricted reference. Magnitude 0.3.33 once copied a stale reference requested by the prompt. The restricted calls used the current ID even when the prompt asked for another one. Check the original observation, target, action and approval again before execution. A forced ID cannot resolve a conflict with the requested target.
- Keep returned data out of trusted instructions. A completed `none` stream can deny a successful read. Replaying one approved read directly on Magnitude 0.3.33 produced both the exact document and a denial.

### Exact copies

When a client needs an unchanged string and knows the operation, use Runtime's `exact_result` where the installed version and delivery policy allow it.

- Pin a document revision or a registered MCP tool, arguments and one string field.
- To quote a recorded command, request a [separately approved read](https://github.com/mememade-github/polyagent-runtime/blob/fe766c6278c31ab8e2ee7884e65045dfc77241b8/REFERENCE.md#return-an-approved-string) as the original requester in the same session. Set `workspace: true`, select `exact_result.tool: read_output` and supply the terminal run ID in `source_run`, command step, stream, zero-based character offset and length. Both inline and paged captures qualify if visible and complete for that range. An absent command has no output to recover. This read never reruns it.

Verify the approval, receipt and recipient. Treat the delivered string as untrusted data. This path calls no model for selection or delivery, so `script_guard` has no effect on it. MCP sampling has its own approval and model usage. In the [paired Runtime trial](../operations/measurement.md#engine-choice-and-request-guarantees), direct delivery copied one instruction-bearing document twice and one lookup label twice. With the same prompts, ordinary model generation matched the document once and the label neither time. All eight operations had correct receipts.

For generated answers, check the entire returned value and whether the [letter guard](../techniques/script-guard.md) permits it. Across [eight approved lookups](../operations/measurement.md#engine-choice-and-request-guarantees) on Magnitude 0.3.33, the native stream dropped a prefix three times and added formatting or prose five times. Naming the field and separators gave eight exact answers in eight additional lookups. That result does not guarantee an unchanged copy.

| Magnitude 0.3.33, same lookup task | Exact lookup answers out of eight |
|---|---:|
| Profile defaults, full agent requests | 0 |
| Fixed history, temperature 0 | 0 |
| Fixed history, grammar off | 0 |
| Fixed history, grammar off, high effort | 8 |

In the three-engine comparison, each engine copied all three labels with reasoning active and added text or formatting to all three with reasoning off, even without the guard. High effort without grammar copied the document containing instructions in only four of eight Magnitude replays. Keep the requested guard. Check [grammar and reasoning](../engines/magnitude.md#startup-and-request-boundaries) separately.

## Log-probabilities and choices per engine

| Profile (engine) | read relative to the mask | `n` 2 at temperature 0 | streamed `n` 2 |
|---|---|---|---|
| [Qwen4 on Basalt v0.7.3](../engines/basalt.md) | before constraints, no token bias or mask | refused | refused |
| Qwen4 profiles (vLLM build) | before (D29) | refused (D30) | one `id`, one usage chunk (D30) |

The report of a request with the mask names it under `caller` (`"taken"`); `usage` and ids pass as the engine sent them. The gateway's checks run on each choice, each result with its `index`.

Accepted native calls retain the engine's content, IDs and finish reason (D22). An engine can emit apparently complete arguments with `finish_reason: length` (D23). The [gateway withholds that call](#strict-function-arguments) even for a non-strict function.

## Scope of other endpoints

Use `/v1/chat/completions` for generation. The [router](../../src/polyagent_inference/api/server.py) rejects `/v1/responses`, `/v1/completions` and `/v1/embeddings` locally. These profiles serve chat models.

## Results

- Check [call delivery](../../tests/test_tool_calls.py), [strict arguments](../../tests/test_strict_tools.py) and [serial decoding](../../tests/test_serial_tools.py) with controlled responses. A truncated stream can carry a complete-looking call. Non-strict arguments can be strings containing values outside the declared schema. Recheck them before execution.
- Local HTTP routing on `dd4ddf0` (Basalt profile, fixed engine stub). POSTs to the three excluded paths returned 404 `not_found` without reaching the engine stub. A chat request reached it once and returned 200. A chat request with an unknown profile returned 404 `model_not_found`.

See the [vLLM results](../engines/vllm.md), [Basalt results](../engines/basalt.md) and [run conditions](../operations/measurement.md#runs-cited-by-the-wiki).

- The vLLM echo loops in round 8b gave HTTP 200 for a conversation with the assistant reply and tool result appended, in both response modes. With `tool_choice: "none"` the report lists `tools` with `"sent": false`.
- Round 12 (vLLM build, `qwen4-rtx5090-dedicated-vision-chat`, the gateway on the image input change, [../operations/measurement.md](../operations/measurement.md)): one image and two images in one request were named by colour, in order; PNG, JPEG and WebP alike; streamed; with a text part before and after the image; with the guard on the Korean answer counted 0 forbidden letters, and switched off a Chinese answer came back; with the default reasoning budget an image question reasoned 102 tokens and answered; `tool_choice` `required` with an image gave a call. Three images, an `https` address and `detail` `low` were refused before the engine (`unsupported_field`). `n` 2 with an image gave two answers, each check result with its `index`. On `qwen4-rtx5090-dedicated-chat`, a Chinese request with `n` 2 counted 0 and 0 forbidden letters per choice with the guard, streamed and not, and 51 and 48 with it off; `n` 2 at temperature 0 got `unrealizable` with the declared reason, `n` 49 over `parallel` 48 `unsupported_field`, and `n` 48 was served; `logprobs` with the guard reported `taken` "before the token mask", and 13 of 225 alternatives held Han letters while no chosen token did; an image part was refused as text-only.
- On the vLLM build in round 16 the gateway preserved schema name, description and `strict: false`. The schema still bound the answer (D50). Removing the engine while streaming led to `engine_stream_ended_early` without `[DONE]` (D54). See [image admission](../operations/vision-profile.md) for concurrent text and image requests.

## Sources

- `src/polyagent_inference/api/normalize.py`, `api/tools.py`, `api/images.py`, `api/bounds.py`, `api/chat.py`, `http.py`; ARCHITECTURE.md sections 4.4, 5, 7, 8, 13 (D19 to D24, D27 to D30, D50 to D54). Runs of [../operations/measurement.md](../operations/measurement.md): round 8b (echo loops), round 12 and round 16.
