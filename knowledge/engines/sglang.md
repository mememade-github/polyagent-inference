# SGLang

The SGLang adapter serves one release, v1.0.0, and has been run only with Qwen2.5-0.5B-Instruct on one GPU. It carries a token mask through `logit_bias` at −1e30, a JSON-schema constraint, sampling fields and tool calls (`--tool-call-parser qwen`); it declares no grammar dialect because its default grammar backend accepted the script grammar without binding it.

## Premises

- Image `lmsysorg/sglang:v1.0.0@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97`; facts S1 to S17, S20 to S23 and the paragraphs of observations under them in ARCHITECTURE.md section 13; declarations in section 5.
- Profile `example-sglang-chat`: Qwen2.5-0.5B-Instruct safetensors (commit `7ae55760`), one RTX 5090, budget 8.0 of 31.8 GB (fraction 0.198), `parallel` 4, context 4,096; `script_guard` `forbid` Han, Hiragana, Katakana. Commit `0d65a7b`, 2026-12-09.

## Options

| Option | Status | Basis |
|---|---|---|
| Strict function arguments | adopted | [Tool choice, parallel limits and comparison](../api/chat-completions.md#strict-function-arguments) |
| `TokenMask` as `logit_bias` at −1e30, whole output, at most 100,000 entries | adopted | S2; probe `token_mask`; maps up to 100,000 entries accepted and binding |
| Grammar `Constraint` through XGrammar (the default backend) | tried, not adopted | accepted with HTTP 200, clamped the negated class to ASCII and did not bind (section 13, S3 observations) |
| Other grammar backends (`llguidance`, `outlines`; S3) | not tried | a launch with `--grammar-backend`, then the probe `constraint_script_grammar` |
| `custom_logit_processor` route (S1) | not tried | executes a class deserialized from the request; needs a delivery design and leaves the network rule as the only guard (ARCHITECTURE.md section 11) |
| Answer-phase mask | not tried | `logit_bias` has no phase; needs the in-engine route above |
| The tail rule of `script_guard`, closing the byte path | not tried | `logit_bias` carries no state across tokens, so a banned letter can still be spelled byte by byte (ARCHITECTURE.md section 4.3); needs the in-engine route above, then the probe `token_mask_byte_path` |
| Tool calls with `--tool-call-parser qwen`, `qwen2` family: `auto`, `none`, `required`, a named function | adopted | S10; probes `tool_calls`, `tool_choice_required`, `tool_choice_function` (round 8) |
| `parallel_tool_calls: false` | tried, not adopted | ignored by the engine with the `qwen` parser (S11); refused by the adapter |
| `--tool-call-parser auto` | not tried | a launch with it, then the tool probes |
| `logprobs`, `top_logprobs`, `n` as request fields | adopted | S14; probes `logprobs`, `choices` (round 12); log-probabilities read after the mask (S15); the gateway bounds `top_logprobs` at 20 and `n` at `parallel`, which the engine does not (S14, S16) |
| Image input | not tried | the adapter's family table holds Qwen2 only, a text-only model (S17); needs a model that takes images and a launch |
| `--mem-fraction-static` = (budget − 1.7 GB) / card total | adopted | the process holds about 1.7 GB beyond the fraction (section 13) |
| `UNO` speculative decoding | not tried | excludes grammar decoding and logit bias (S7); would need the combination check of ARCHITECTURE.md section 4.4 |
| Qwen4 on SGLang | not tried | the adapter's family table holds Qwen2 only; needs a launch, the family's names, and the probes |
| Speculative decoding | not tried | documented (S5), not declared by the adapter |
| `script_guard` with an `allow` list (the mode the Qwen4 profiles use) | not tried | `plan` an `allow` profile to read the mask size against the 100,000-entry limit, then the probe `token_mask` and `measure` with and without the guard |

KV cache precision on SGLang: [../techniques/kv-cache-precision.md](../techniques/kv-cache-precision.md).

## Results

Round 7b ([../operations/measurement.md](../operations/measurement.md)): the product's `plan`, `up`, `probe`, `serve` and `measure` on the tree before the last declaration changes in `engines/sglang/v1_0_0.py`, 128 output tokens, 40 requests per level. Round 7c repeated `plan`, `up`, `probe` and the gateway checks on `0d65a7b` with the same start time, KV cache and probe results, and ran no `measure`.

- Start: `up` until healthy 45 s; KV cache 440,626 tokens; engine process 7,946 MiB once healthy; its peak under load and the margin to the budget: the SGLang observations of ARCHITECTURE.md section 13.
- Probes: `identify`, `capacity`, `token_mask`, `constraint_json_schema` passed.
- Requests over a limit and constraints, through the gateway (rounds 7b and 7c): `max_tokens` 1,000,000 got engine HTTP 400 ("at most 4096 completion tokens"), returned as `engine_rejected`; `response_format` `json_object` got HTTP 400 `unsupported_field` (the adapter declares JSON schema only); a JSON schema bound the answer.
- Speed through the gateway, guard on / off: 658 / 747 tokens per second at concurrency 1, 1,593 / 2,201 at 4; first-token median 34 / 17 ms at 1 and 39 / 17 ms at 4. The 28,227-entry mask sent with every request costs about 17 to 22 ms of first token and 12 % (concurrency 1) to 28 % (4) of throughput.
- Guard effect: the gateway's check counted 0 Han, Hiragana and Katakana letters with the guard on; with it off, 86 in 8 of 40 answers at concurrency 1 and 76 in 8 at 4. One Chinese prompt held 0 Han characters with the guard and 71 without.

Rounds 8 and 8b ([../operations/measurement.md](../operations/measurement.md)), the product's commands on the tool-calling tree, the launch now with `--tool-call-parser qwen`; round 8b repeated `probe` and the gateway checks on the final tree with the same outcomes, and closed the echo loop ([../api/chat-completions.md](../api/chat-completions.md)): `up` until healthy 49 s, KV cache 440,626 tokens, engine process 7,946 MiB once healthy and 8,166 MiB at its peak; all eight probes passed. Through the gateway `auto`, `required`, a named function and a streamed call gave parsed calls; `none` with a history of calls and results gave a text answer; `parallel_tool_calls: false` and `tools` with `response_format` were refused before the engine; with the mask on, an argument asked in Han came back as `" Beijing Roast Duck Recipes"` (check count 0), switched off as `北京烤鸭` (count 4). `measure`, guard on, 128 tokens, 40 requests per level: 658 tokens per second at concurrency 1 and 1,608 at 4 (round 7b: 658 and 1,593), first-token median 33 / 47 ms (34 / 39).

Round 16 ([../operations/measurement.md](../operations/measurement.md)), the gateway-audit tree: all ten probes passed, `tools_with_response_format` on the schema-bound answer without a call (S12). The JSON schema variants, `developer`, text parts and `system_fingerprint` (S20 to S23) straight to the engine and through the gateway, which sends a `developer` message as `system` on this release.

### Merged bias limit

The [2026-12-15 GPU run](../operations/measurement.md#runs-cited-by-the-wiki) used `example-sglang-chat`. The caller supplied 100,000 biases of +1. With all 28,227 mask IDs included, the merged map held 100,000 entries. Token 160 retained the mask value −1e30, and an unmasked entry kept +1. The gateway returned HTTP 200 with `"China"` for `Repeat exactly: 中`. Replacing one overlapping ID with a new ID produced 100,001 merged entries. The adapter rejected this combination with `unrealizable`, parameter `logit_bias`. This is the adapter's limit. The run did not send the larger map to the engine.

In a separate request to copy `東京` into the `search_web` query at temperature 0, the decoded value was `" Tokyo"` with the mask and `"東京"` without it. Both ordinary and streamed calls showed that difference.

## Open questions

- A cheaper mask route: sending 28,227 ids per request is the cost above; a launch-time mask would need the in-engine route.

## Sources

- ARCHITECTURE.md sections 5, 11, 13 (S1 to S17, S20 to S23); commit `0d65a7b`.
- Round 10 of [../operations/measurement.md](../operations/measurement.md): `logprobs`, `n` and image parts sent to the engine; rounds 12 and 14: all ten probes passed on the image input change, and `logprobs` and `n` through the gateway (ARCHITECTURE.md section 13).
- Rounds 7b, 7c and 8 of [../operations/measurement.md](../operations/measurement.md).
