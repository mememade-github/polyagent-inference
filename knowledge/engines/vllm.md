# vLLM

The service runs one vLLM build, `0.35.0rc1.dev499+gf07ca0633`, because the tagged release v0.35.0 cannot load Qwen4 and this build was faster than the development build tried first. This page holds the choice of build and the engine-wide launch options; the techniques it carries have their own pages.

## Premises

- Image `vllm/vllm-openai@sha256:7678c1f0bd1f042e0b9e8069dfa91005dc75c649e4352f540698aa0e4fc05f1d`; release module `engines/vllm/releases/dev499_gf07ca0633.py`; facts D1 to D26 and D31 to D34 and the declaration table in ARCHITECTURE.md sections 5 and 13.
- Qwen4-35B-A3B NVFP4 W4A16 on one RTX 5090, the bundled Qwen4 profiles, 2026-12-09.
- The adapter launches with a fixed KV cache: `--no-enable-extensible-kv-cache` and `--gpu-memory-utilization` of `gpu_memory_gb / gpu_total_gb` (D3; ARCHITECTURE.md section 4.5).

## Options

| Option | Status | Basis |
|---|---|---|
| Build `0.35.0rc1.dev499+gf07ca0633` | adopted | serves Qwen4 (D2); faster than the build below |
| Development build `0.1.dev26393+gf247de72b` | tried, not adopted | the adopted build was about 9 to 15 % faster through the gateway on the same profile |
| Release v0.35.0 | not tried | no Qwen4 architecture and no `qwen4` reasoning parser (V14); no served model runs on it |
| `TokenMask` as an in-engine logits processor (`plugins/vllm/`) | adopted | the only route for a large mask (V1 to V4); probes `token_mask_all`, `token_mask_answer` |
| The tail rule of `script_guard` in that processor | adopted | the processor sees committed and draft tokens per row (D32), after `logit_bias` (D31), so it alone can follow a pending UTF-8 tail; probe `token_mask_byte_path`; effect and cost: [../techniques/script-guard.md](../techniques/script-guard.md) |
| Fixed KV cache size | adopted | the budget on a shared card must hold; see [../operations/memory-and-concurrency.md](../operations/memory-and-concurrency.md) |
| Extensible KV cache (utilization 1.0, the build's default on CUDA, D3) | not tried | on a dedicated card only; would need a launch and `measure` against the dedicated profile, comparing KV cache tokens and the lowest free memory |
| Prefix caching | adopted | the engine's default: on with and without `--enable-prefix-caching`, reuses whole 2,112-token blocks (D14), so keep stable content at the front of a prompt; the `prefix_cache` technique was removed |
| Tool calling with the `qwen4` parser (`--enable-auto-tool-choice --tool-call-parser qwen4`) on every Qwen4 profile | adopted | D19; all tool probes passed; throughput and first-token latency the same with and without the flags on the shared profile (results) |
| `--tool-strict-level`, `--exclude-tools-when-tool-choice-none` | not tried | the gateway already keeps tools from the engine under `none` (D21); `strict` would need a run per value showing it honoured |
| `--max-num-batched-tokens` 2048 or 512 | tried, not adopted | the largest stall of running streams was larger than without the flag (D16, one run each); by the source 2048 is the build's own default on this card (D25), so the 2048 trial would have repeated the default and its larger stall be run-to-run variation; no repeat has confirmed that |
| `--max-num-batched-tokens` 4096 to 16384 | not tried | would need the D16 stall run and a `measure` sweep at each value |
| `--moe-backend marlin` | tried, not adopted | the same figures as the default |
| `--moe-backend flashinfer_cutlass` | tried, not adopted | refused at start for this quantization scheme |
| Other MoE backends (`flashinfer_trtllm`, `deep_gemm`) | not tried | a launch each, then `measure` at the profile's concurrency |
| `--cpu-offload-gb 1 --cpu-offload-params embed_tokens` | tried, not adopted | GPU weights, KV cache and peak memory unchanged; host memory rose to the container limit (development build) |
| `--engram-config` `disk_offload` (D8) | not tried | host memory within the 64 GB container limit sufficed; would need a launch with a lower `memory_gb` and a speed comparison |
| `VLLM_BATCH_INVARIANT=1`, which would remove repeat noise in accuracy runs | tried, not adopted | the engine refuses it for this model (D15; round 4) |
| `--watermark`, CUDA graph capture size, `--api-server-count`, `--stream-interval` | not tried | not among the facts read for this build (section 13); each needs a source check, then a `measure` sweep |

## Results

- Probes (product `probe`, `a8524a1`, round 6): all nine passed with each bundled Qwen4 profile; the plugin's 22 unit tests passed inside the image on CPU (ARCHITECTURE.md sections 6 and 12).
- Build comparison, through the gateway on the same profile: 4.74 against 5.17 ms per output token at concurrency 1, 974 against 848 tokens per second at 8 (earlier runs, [../operations/measurement.md](../operations/measurement.md)).
- Round 11 (product `probe`, the tail-rule tree; [../operations/measurement.md](../operations/measurement.md)): all fifteen probes passed with each Qwen4 profile as it was at `038d2ff` (dedicated 32 sequences, MTP 8; the bundled ones now have 48 and 12), `token_mask_byte_path` included; the plugin before the tail rule failed only that probe. The chat path keeps special tokens in the text (D33), and ids above the tokenizer's vocabulary are sampled (D34).
- Round 13 (product `probe` and `measure`, the final tree; [../operations/measurement.md](../operations/measurement.md)): all fifteen probes passed with each bundled Qwen4 profile (16, 48 and 12 sequences); the plugin's 34 unit tests passed inside the image on CPU (ARCHITECTURE.md section 6); results of the tail rule: [../techniques/script-guard.md](../techniques/script-guard.md).
- Prefix reuse and the stall under a long prompt: D14 and D16.
- Tool calling, rounds 8 and 8b (product `probe`, `serve` and gateway requests, `measure` in round 8 only; [../operations/measurement.md](../operations/measurement.md)): all fourteen probes passed with each bundled Qwen4 profile in both rounds, the five tool probes included, round 8b on the final tree; the gateway checks and the engine's response shapes are D20 to D24 and [../api/chat-completions.md](../api/chat-completions.md); the mask with tools: [../techniques/script-guard.md](../techniques/script-guard.md).
- Tool flags on and off (the tool-flag A/B of [../operations/measurement.md](../operations/measurement.md)): `qwen4-rtx5090-chat`, one launch per tree, three `measure` runs each at concurrency 1 and 16, 128 requests of 512 tokens, 0 errors. At 1 both gave 201 tokens per second with first-token p99 56 to 59 ms. At 16, without the flags 1,454 / 1,457 / 1,462 tokens per second with p99 334 / 124 / 122 ms, with them 1,454 / 1,469 / 1,467 with 335 / 124 / 126 ms; median 72 to 74 ms throughout. The flags changed neither; each first run carries the slow first wave after a launch ([../operations/measurement.md](../operations/measurement.md)).
- Fault: 1025 `logit_bias` entries sent straight to the development build stopped the engine for every caller, because the worker, not the frontend, checks the count (D4). The gateway refuses such input before the engine, no probe sends input over a declared limit, and the engine port must stay reachable by the gateway only (ARCHITECTURE.md sections 11 and 12).

## Open questions

- Whether a tagged release after v0.35.0 carries Qwen4; moving to it means a new release module and the probes (ARCHITECTURE.md section 9).
- The effective `--max-num-batched-tokens` without the flag, on the profiles without MTP, is read from the source only (D25); their startup log and `/metrics` do not show it, while the MTP profile's log states 2,048 scheduled tokens. The D16 stall run repeated without the flag and with 2048 would show the run-to-run spread.

## Sources

- ARCHITECTURE.md sections 4.4, 5, 6, 11, 12, 13 (V1 to V14, D1 to D26, D31 to D34).
- Server runs on 2026-12-09: the earlier runs and rounds 4 to 6 and 8 of [../operations/measurement.md](../operations/measurement.md); the tool-flag A/B and rounds 11 and 13 of 2026-12-10.
