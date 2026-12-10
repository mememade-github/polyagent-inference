# Memory budgets and concurrency

Three bundled Qwen4 profiles split one RTX 5090 three ways: a shared card (26.0 GB, 16 sequences), the whole card (29.4 GB, 32 sequences, the most throughput under load) and the whole card with MTP (29.0 GB, 8 sequences, the fastest single request). Each met the latency bound up to its own `parallel`; on a shared card the budget must leave about 1 GB free at the lowest point under load.

## Premises

- vLLM `0.35.0rc1.dev499+gf07ca0633` ([../engines/vllm.md](../engines/vllm.md)); checkpoint of [../models/qwen4-35b-a3b.md](../models/qwen4-35b-a3b.md); one RTX 5090 (31.8 GB on the profile's scale); 2026-12-09.
- Product `up`, `measure` and `evaluate` through the gateway, profiles as bundled, commit `a8524a1` (round 6; runs in [measurement.md](measurement.md)). `measure --max-tokens 512`, 128 requests per level (100 for the MTP profile and for the dedicated profile at concurrency 8). Latency bound and how p99 is taken: [measurement.md](measurement.md); every level in the table had 0 errors and met the bound.
- `parallel` is the engine's cap on running requests (`--max-num-seqs`), not the operating point; the operating point is the highest concurrency at which a sweep meets the bound ([measurement.md](measurement.md)).

## Options

| Option | Status | Basis |
|---|---|---|
| `qwen4-rtx5090-chat`: 26.0 GB, `parallel` 16 | adopted | leaves the card's other services room; met the bound at 16 |
| The same budget with `parallel` 8 | tried, not adopted | caps the operating point at 8 (982 tokens per second, round 5); with 16 the bound held at 16 on the same memory (table) |
| `qwen4-rtx5090-dedicated-chat`: 29.4 GB, `parallel` 32 | adopted | the most throughput under load |
| `qwen4-rtx5090-dedicated-mtp-chat`: 29.0 GB, MTP, `parallel` 8 | adopted | the fastest request at concurrency 1 and 8; above 8 requests queue ([../techniques/speculative-decoding.md](../techniques/speculative-decoding.md)) |
| A larger budget on the shared card | not tried | the other services need the rest; a run with them running at the new budget, reading the lowest free memory |

## Results

| | `qwen4-rtx5090-chat` | `qwen4-rtx5090-dedicated-chat` | `qwen4-rtx5090-dedicated-mtp-chat` |
|---|---|---|---|
| `gpu_memory_gb`, `parallel`, reasoning budget | 26.0, 16, 256 | 29.4, 32, 256 | 29.0, 8, 256; MTP, one draft token |
| weights | 22.33 GiB | 22.33 GiB | 24.78 GiB |
| KV cache tokens | 150,042 | 386,317 | 151,851 |
| start (`up` until healthy) | 112 s | 111 s | 137 s |
| tokens per second / first-token p99 at concurrency 1 | 201 / 0.057 s | 202 / 0.055 s | 273 / 0.058 s |
| the same at concurrency 8 | 990 / 0.317 s | 1,003 / 0.105 s | 1,184 / 0.756 s |
| the same at concurrency 16 | 1,452 / 0.119 s | 1,443 / 0.333 s | |
| the same at concurrency 32 | | 2,248 / 0.182 s | |
| lowest free GPU memory under load | 4,778 MiB (the card's other services not running) | 1,274 MiB | 1,788 MiB |
| KMMLU accuracy (at concurrency) | 0.720 (16) | 0.744 (32; its repeat: [measurement.md](measurement.md)) | 0.722 (8) |

- Shared card with its other services running: they take about 3.4 GB; an earlier run of `qwen4-rtx5090-chat` with `parallel` 8 then left 1,377 MiB free.
- The engine process exceeds `gpu_memory_gb` by 0.6 to 1.2 GB, because the prefill work space (512 MiB requests in `qsa_select_paged_prefill`) is outside the engine's start-up memory check; on the earlier development build MTP at 27.0 GB died there with a CUDA out-of-memory error.
- KV cache per short request (512 output tokens), from the engine's "Running" and "GPU KV cache usage" lines: about 7.8 k tokens without MTP (32 running at 64.4 % of 386,317) and 11.3 k with it (the 32-sequence MTP run of D17, at 96.6 % cache usage). Divide a profile's KV cache tokens by these to see how many requests run at once.
- With the tool-call parser on (round 8, tree of [measurement.md](measurement.md), the same `measure` options, every level 0 errors and within the bound): weights and KV cache tokens as in the table; `up` until healthy 122 s (dedicated), 152 s (MTP), 121 s (shared). Tokens per second / first-token p99: dedicated 202 / 0.055 s at concurrency 1 and 2,267 / 0.232 s at 32; MTP 273 / 0.058 s at 1 and 1,182 / 0.734 s at 8; shared 201 / 0.057 s at 1 and 1,457 / 0.319 s at 16 (p95 0.317 s against 0.072 s median, one run). Lowest free memory under load 1,274, 1,788 and 4,778 MiB. Each of these was the first `measure` after its launch.
- Tool flags on and off (the A/B run of [measurement.md](measurement.md)): `qwen4-rtx5090-chat`, one launch per tree, three `measure` runs each, concurrency 1 and 16, 128 requests of 512 tokens, 0 errors. At concurrency 1 both gave 201 tokens per second with first-token p99 56 to 59 ms. At 16:

  | Tree | Run | Tokens per second | First token median / p95 / p99 |
  |---|---|---|---|
  | without tool calling | 1 | 1,454 | 74 / 333 / 334 ms |
  | without tool calling | 2 | 1,457 | 73 / 123 / 124 ms |
  | without tool calling | 3 | 1,462 | 73 / 122 / 122 ms |
  | with tool calling | 1 | 1,454 | 72 / 333 / 335 ms |
  | with tool calling | 2 | 1,469 | 73 / 123 / 124 ms |
  | with tool calling | 3 | 1,467 | 72 / 126 / 126 ms |

  The flags changed neither throughput nor first-token latency; the first run after each launch had the long tail with or without them ([measurement.md](measurement.md)).
- At concurrency 16 on the shared profile the engine logged 16 running, 0 waiting, KV cache usage 83.2 %. In round 5 the same level, on a copy of the profile with `parallel` 16, missed the bound once (first-token p99 1.111 s against p95 0.124 s over 100 requests).

## Open questions

- The lowest free memory of `qwen4-rtx5090-chat` with `parallel` 16 while the card's other services run: not measured.

## Sources

- Bundled profiles at commit `0d65a7b`; server rounds 4 (KV per request with MTP), 5, 6 and 8, 2026-12-09, and the tool-flag A/B, 2026-12-10.
