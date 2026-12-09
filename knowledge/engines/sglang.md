# SGLang

The SGLang adapter serves one release, v1.0.0, and has been run only with Qwen2.5-0.5B-Instruct on one GPU. It carries a token mask through `logit_bias` at −1e30, a JSON-schema constraint and sampling fields; it declares no grammar dialect because its default grammar backend accepted the script grammar without binding it.

## Premises

- Image `lmsysorg/sglang:v1.0.0@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97`; facts S1 to S9 and the paragraph of observations under them in ARCHITECTURE.md section 13; declarations in section 5.
- Profile `example-sglang-chat`: Qwen2.5-0.5B-Instruct safetensors (commit `7ae55760`), one RTX 5090, budget 8.0 of 31.8 GB (fraction 0.198), `parallel` 4, context 4,096; `script_guard` `forbid` Han, Hiragana, Katakana. Commit `0d65a7b`, 2026-12-09.

## Options

| Option | Status | Basis |
|---|---|---|
| `TokenMask` as `logit_bias` at −1e30, whole output, at most 100,000 entries | adopted | S2; probe `token_mask`; maps up to 100,000 entries accepted and binding |
| Grammar `Constraint` through XGrammar (the default backend) | tried, not adopted | accepted with HTTP 200, clamped the negated class to ASCII and did not bind (section 13, S3 observations) |
| Other grammar backends (`llguidance`, `outlines`; S3) | not tried | a launch with `--grammar-backend`, then the probe `constraint_script_grammar` |
| `custom_logit_processor` route (S1) | not tried | executes a class deserialized from the request; needs a delivery design and leaves the network rule as the only guard (ARCHITECTURE.md section 11) |
| Answer-phase mask | not tried | `logit_bias` has no phase; needs the in-engine route above |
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
- Speed through the gateway, guard on / off: 658 / 747 tokens per second at concurrency 1, 1,593 / 2,201 at 4; first-token median 34 / 17 ms at 1 and 39 / 17 ms at 4. The 28,227-entry mask sent with every request costs about 17 to 22 ms of first token and 12 % (concurrency 1) to 28 % (4) of throughput.
- Guard effect: the gateway's check counted 0 Han, Hiragana and Katakana letters with the guard on; with it off, 86 in 8 of 40 answers at concurrency 1 and 76 in 8 at 4. One Chinese prompt held 0 Han characters with the guard and 71 without.

## Open questions

- A cheaper mask route: sending 28,227 ids per request is the cost above; a launch-time mask would need the in-engine route.

## Sources

- ARCHITECTURE.md sections 5, 11, 13 (S1 to S9); commit `0d65a7b`.
- Rounds 7b and 7c of [../operations/measurement.md](../operations/measurement.md).
