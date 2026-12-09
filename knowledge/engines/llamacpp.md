# llama.cpp

The llama.cpp adapter serves release b13043, the newest build tag with a server image on 2026-12-09, and has run only on CPU with Qwen2.5-0.5B-Instruct. It carries a token mask and constraints as request fields; reasoning, KV cache precision and speculative decoding are documented but not declared.

## Premises

- Image `ghcr.io/ggml-org/llama.cpp:server-b13043@sha256:fd349ea1…` (L7); facts L1 to L11 and the observations under them in ARCHITECTURE.md section 13; declarations in section 5.
- Profile `example-chat`: Qwen2.5-0.5B-Instruct Q4_K_M (GGUF), CPU, 8 CPUs, 16 GB, context 4,096 with `parallel` 2 (each slot 4,096 tokens), `script_guard` `forbid` Han, Hiragana, Katakana.

## Options

| Option | Status | Basis |
|---|---|---|
| `TokenMask` as `logit_bias` with `false` | adopted | L2; probe `token_mask` |
| Grammar `Constraint` in GBNF | adopted | L3; probe `constraint_script_grammar` (forbidden characters 0) |
| JSON schema through `response_format` | adopted | L1; probe `constraint_json_schema` |
| In-engine logits processor | not tried | the server documents no hook for one (L4) |
| Reasoning budget by `--reasoning-budget` | not tried | a launch flag (L5), a process slot in the design, not implemented (ARCHITECTURE.md section 4.4); needs a model with reasoning markers on llama.cpp and the probe `reasoning_budget` |
| `reasoning_effort` and other reasoning fields (L5) | not tried | not declared; the served model has no reasoning markers |
| Speculative decoding `--spec-type`, `--spec-draft-model` (L6) | not tried | not declared; draft-model speculation and fetching a draft model are not implemented |

The regex constraint: [../api/chat-completions.md](../api/chat-completions.md). KV cache precision on llama.cpp: [../techniques/kv-cache-precision.md](../techniques/kv-cache-precision.md).

## Results

- Probes on `server-b13043` (product `probe`, the llama.cpp runs of [../operations/measurement.md](../operations/measurement.md)): `identify`, `capacity`, `token_mask`, `constraint_json_schema` and `constraint_script_grammar` passed (ARCHITECTURE.md section 12).
- How the engine answers a refused request: [../api/chat-completions.md](../api/chat-completions.md).

## Sources

- ARCHITECTURE.md sections 4.4, 5, 12, 13 (L1 to L11).
