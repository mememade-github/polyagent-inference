# Qwen2.5-0.5B-Instruct

A small model without reasoning markers, used to prove the service on llama.cpp (CPU) and on SGLang (one GPU). It is not a quality target; its pages exist so that engine results have stated premises.

## Premises

- Model data `src/polyagent_inference/models/data/qwen2.5-0.5b-instruct.json`: family `qwen2`, no traits, no reasoning markers; sampling preset `chat` (temperature 0.7, top_p 0.8, top_k 20, repetition penalty 1.1).
- Artifact `q4_k_m`: `Qwen/Qwen2.5-0.5B-Instruct-GGUF` at `9217f5db…`, file `qwen2.5-0.5b-instruct-q4_k_m.gguf` with a pinned SHA-256; `fetch` downloads it and checks the digest. Used by `example-chat` ([../engines/llamacpp.md](../engines/llamacpp.md)).
- Artifact `safetensors`: `Qwen/Qwen2.5-0.5B-Instruct` at `7ae55760…`, footprint 0.98 GB. `fetch` does not download it: the folder must be placed at `MODELS/Qwen2.5-0.5B-Instruct/` by hand. Used by `example-sglang-chat` ([../engines/sglang.md](../engines/sglang.md)).

## Options

| Option | Status | Basis |
|---|---|---|
| GGUF Q4_K_M on llama.cpp, CPU | adopted | five probes passed on b13043 |
| Safetensors on SGLang, one GPU | adopted | four probes passed on v1.0.0 |
| Safetensors on vLLM | not tried | the vLLM release's family table holds `qwen4` only; a `qwen2` row, a launch and the probes |

## Results

- Vocabulary: read from `tokenizer.json` (safetensors) or the GGUF file; the size of the `forbid` mask for Han, Hiragana and Katakana and the GPU memory SGLang loaded the weights in: the SGLang observations of ARCHITECTURE.md section 13.

## Sources

- Model data and profiles at commit `0d65a7b`; ARCHITECTURE.md sections 6 and 13.
