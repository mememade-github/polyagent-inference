# kv_cache_precision

`kv_cache_precision` sets the data type of the attention cache. On Qwen4 with the adopted vLLM build, `nvfp4` holds about twice the tokens of the engine's default at the same speed, and no accuracy difference showed beyond repeat noise, so every bundled Qwen4 profile uses it.

## Premises

- vLLM `0.35.0rc1.dev499+gf07ca0633`: `--kv-cache-dtype` (includes `nvfp4`); for the `qwen4` family the indexer cache takes `fp8` (D11; the `KVCachePrecision` row of ARCHITECTURE.md section 5).
- Qwen4 NVFP4 W4A16 on one RTX 5090, `gpu_memory_gb` 29.4.

## Options

| Option | Status | Basis |
|---|---|---|
| `nvfp4` | adopted | most KV cache tokens at equal speed and accuracy |
| Engine default (`auto`) | tried, not adopted | about half the tokens |
| `fp8` | tried, not adopted | about three quarters of the `nvfp4` tokens at equal speed |
| KV cache precision on llama.cpp or SGLang | not tried | documented (L6 `-ctk`, `-ctv`; S5), not declared by those adapters; a declaration, a launch and a `measure` comparison |

## Results

- Product commands (round 5; dedicated profile, `parallel` 32, budget 256): the engine's default held 186,181 tokens, against 386,317 with the dedicated profile's `nvfp4` cache at `parallel` 32 (at today's 48: [../operations/memory-and-concurrency.md](../operations/memory-and-concurrency.md)); at concurrency 32, 2,216 against 2,215 tokens per second; KMMLU 0.734 and, repeated, 0.736 against 0.722 (McNemar p 0.50 and 0.44).
- Round 4 (scripts outside the repository; dedicated budget, `parallel` 8, KMMLU at temperature 0 with the profile of that round, whose reasoning settings the round's notes do not state): `fp8` held 297,171 tokens against 394,078 with `nvfp4`, 972 tokens per second at concurrency 8 for both, KMMLU 0.566 against 0.554 (p 0.50). In the same round the default held 189,905 tokens and scored 0.588 against 0.554 (p 0.043), on a different engine process; repeat noise is in [../operations/measurement.md](../operations/measurement.md), and the product run above found no difference.

## Sources

- ARCHITECTURE.md sections 5, 13 (D11, L6, S5).
- Rounds 4 and 5 of [../operations/measurement.md](../operations/measurement.md).
