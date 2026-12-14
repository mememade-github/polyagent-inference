# Memory budgets and concurrency

Three bundled vLLM text profiles for Qwen4 split one RTX 5090 three ways: a shared card (26.0 GB, 16 sequences), the whole card (29.4 GB, 48 sequences, the most throughput under load) and the whole card with MTP (29.0 GB, 12 sequences, the fastest single request). Each meets the latency bound up to its own `parallel`. For the two dedicated profiles one step above it the KV cache is full, requests wait, and the bound is missed; the shared profile's 16 was not pushed to its KV cache's limit (17 and 18 not measured). On a shared card the budget must leave about 1 GB free at the lowest point under load. A fourth profile takes the whole card with image input; it has its own page, [vision-profile.md](vision-profile.md).

For the separate Basalt pack, see the [dedicated text profile and concurrent long prompts](../engines/basalt.md). Its budget controls cache placement through a VRAM reserve.

## Premises

- vLLM `0.35.0rc1.dev499+gf07ca0633` ([../engines/vllm.md](../engines/vllm.md)); checkpoint of [../models/qwen4-35b-a3b.md](../models/qwen4-35b-a3b.md); one RTX 5090 (31.8 GB on the profile's scale).
- Round 9, 2026-12-10 ([measurement.md](measurement.md)): the product's `up`, `probe`, `serve` and `measure` through the gateway on the final tree, `measure --max-tokens 512` with its warm-up wave, two `measure` runs per launch, the latency bound of [measurement.md](measurement.md); every level had 0 errors. The card's other services were stopped.
- `parallel` is the engine's cap on running requests (`--max-num-seqs`), not the operating point; the operating point is the level `measure` names: among the levels of a sweep that met the bound, the one with the highest throughput.

## Options

| Option | Status | Basis |
|---|---|---|
| `qwen4-rtx5090-chat`: 26.0 GB, `parallel` 16 | adopted | met the bound at 16; a copy with `parallel` 24 missed it at 20 and 24 with at most 18 requests running; 17 and 18 not measured |
| The same budget with `parallel` 8 | tried, not adopted | caps the operating point at 8 (round 5) |
| `qwen4-rtx5090-dedicated-chat`: 29.4 GB, `parallel` 48 | adopted | met the bound up to 48; at 64 the KV cache was full (results). `parallel` 32 before round 9 |
| `qwen4-rtx5090-dedicated-mtp-chat`: 29.0 GB, MTP, `parallel` 12 | adopted | met the bound up to 12; at 16 the KV cache was full (results). `parallel` 8 before round 9 |
| A larger budget on the shared card | not tried | the other services need the rest; a run with them running at the new budget, reading the lowest free memory |

## Results

Tokens per second and first-token p99 per level, runs 1 / 2 of one launch, the bundled profiles as in the tree with the plugin before the tail rule; with it (round 13) throughput was 0.6 to 1.6 % (means of the two runs) lower ([../techniques/script-guard.md](../techniques/script-guard.md)). How to read p99 and throughput per level: [measurement.md](measurement.md).

| | `qwen4-rtx5090-chat` | `qwen4-rtx5090-dedicated-chat` | `qwen4-rtx5090-dedicated-mtp-chat` |
|---|---|---|---|
| `gpu_memory_gb`, `parallel`, reasoning budget | 26.0, 16, 256 | 29.4, 48, 256 | 29.0, 12, 256; MTP, one draft token |
| weights / KV cache tokens | 22.33 GiB / 150,042 | 22.33 GiB / 382,005 | 24.78 GiB / 150,253 |
| start (`up` until healthy) | 111 s | 122 s | 158 s |
| requests per level | 128 | 192 | 128 |
| concurrency 1 | 201 / 201; 56 / 56 ms | 203 / 203; 55 / 56 ms | 273 / 273; 58 / 58 ms |
| concurrency 8 | 996 / 994; 108 / 113 ms | | 1,200 / 1,202; 118 / 124 ms |
| concurrency 12 | | | 1,574 / 1,558; 126 / 131 ms |
| concurrency 16 | 1,458 / 1,443; 129 / 125 ms | 1,554 / 1,556; 151 / 137 ms | |
| concurrency 32 | | 2,385 / 2,401; 200 / 184 ms | |
| concurrency 48 | | 2,748 / 2,762; 248 / 228 ms | |
| time per output token p99 at `parallel` | 11 ms | 17 ms | 8 ms |
| warm-up wave after the launch, then in run 2 (first-token p99) | 489 / 127 ms | 461 / 238 ms | 134 / 122 ms (after `probe`) |
| lowest free GPU memory under load | 4,778 MiB (other services stopped) | 1,216 MiB | 1,810 MiB |
| KMMLU accuracy (round 6, at the `parallel` of then) | 0.720 (16) | 0.744 (32) | 0.722 (8) |

- Round 16, the gateway-audit tree, `qwen4-rtx5090-dedicated-chat` as bundled, one run at round 13's levels and options (192 requests per level): 200, 1,541, 2,367 and 2,731 tokens per second at 1, 16, 32 and 48, first-token p99 57, 136, 183 and 241 ms, 17 ms per output token p99 at 48, best level 48; round 13's two runs on the tail-rule tree gave 200 / 200, 1,543 / 1,549, 2,378 / 2,372 and 2,722 / 2,734, so the change left text serving where it was.
- Above `parallel`, on copies of the profiles (same tree, runs 1 / 2): shared with `parallel` 24: concurrency 20 gave 1,565 / 1,579 tokens per second with first-token p99 2.31 / 2.89 s, 24 gave 1,562 / 1,577 with 4.55 / 4.24 s; the engine ran at most 18 requests, up to 6 waited, KV cache usage up to 95.9 %. Dedicated with `parallel` 64, 256 requests per level: 40 gave 2,742 / 2,741 with 241 / 239 ms, 48 gave 2,972 / 2,980 with 250 / 246 ms, 64 gave 2,982 / 2,977 with 5.41 / 6.16 s (at most 48 running, up to 16 waiting, 99.1 %). MTP with `parallel` 16: 12 gave 1,584 / 1,561 with 125 / 160 ms, 16 gave 1,653 / 1,645 with 2.51 / 2.52 s (at most 13 running, 99.5 %). So for the dedicated and MTP profiles the limit is the KV cache, not the bound at a cache that still fits; for the shared profile 16 met the bound and 18 was the most that ran, and 17 and 18 were not measured as levels.
- KV cache per short request (512 output tokens), from the engine's "Running" and "GPU KV cache usage" lines: about 7.8 k tokens without MTP and 11.3 k with it (round 4, the 32-sequence MTP run of D17: 12 running at 96.6 % of 139,863); dividing a profile's KV cache tokens by these gives 19, 49 and 13 requests at once, which the runs above match.
- The engine process exceeds `gpu_memory_gb` by 0.6 to 1.2 GB, because the prefill work space (512 MiB requests in `qsa_select_paged_prefill`) is outside the engine's start-up memory check; on the earlier development build MTP at 27.0 GB died there with a CUDA out-of-memory error.
- Shared card with its other services running: they take about 3.4 GB; an earlier run of `qwen4-rtx5090-chat` with `parallel` 8 then left 1,377 MiB free. With `parallel` 16 not measured (open question).

## Open questions

- The lowest free memory of `qwen4-rtx5090-chat` with `parallel` 16 while the card's other services run: not measured; those services are stopped.
- KMMLU accuracy at the new `parallel` of the dedicated profiles: not run (round 6 figures at 32 and 8).

## Sources

- Bundled profiles of the round-9 tree; server rounds 4 (KV per request with MTP), 5, 6 and 9 ([measurement.md](measurement.md)); the vision profile: [vision-profile.md](vision-profile.md).
