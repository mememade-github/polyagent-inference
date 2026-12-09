# Qwen4-35B-A3B

The served model: a mixture-of-experts model with reasoning markers and a multi-token-prediction head, in a third-party NVFP4 W4A16 checkpoint that fits one RTX 5090 with room for its KV cache. Its weights arrive by hand: `fetch` downloads GGUF checkpoints only, so the safetensors folder must be placed in the models directory before `plan`.

## Premises

- Model data `src/polyagent_inference/models/data/qwen4-35b-a3b.json`: family `qwen4`, traits `reasoning_markers` and `mtp_head`, markers `<think>` and `</think>`, one artifact `nvfp4-w4a16`.
- Checkpoint `TechPrototyper/Qwen4-35B-A3B-NVFP4-W4A16-vllm` at commit `4fde50260d4d362626f4f8a4527187393d6ee8d0`, placed at `MODELS/Qwen4-35B-A3B-NVFP4-W4A16-vllm/` (REFERENCE.md, service commands).
- Served on vLLM `0.35.0rc1.dev499+gf07ca0633` ([../engines/vllm.md](../engines/vllm.md)); the `qwen4` family row adds `--trust-remote-code`, `--language-model-only` and `--reasoning-parser qwen4`, and KV cache precision adds `--attention-config.indexer_kv_dtype fp8` (D2, D11; ARCHITECTURE.md section 5).
- The checkpoint's n-gram embedding tables stay in host memory by default (D8); the bundled profiles give the engine container 64 GB.

## Options

| Option | Status | Basis |
|---|---|---|
| NVFP4 W4A16 checkpoint above | adopted | fits one RTX 5090 with a KV cache and serves all three bundled profiles ([../operations/memory-and-concurrency.md](../operations/memory-and-concurrency.md)) |
| Other checkpoints of this model (other quantizations) | not tried | a model data entry, the folder placed, a launch to see whether it fits 31.8 GB with a KV cache, `measure`, and `evaluate --against` the adopted checkpoint |
| `--language-model-only` (text only) | adopted | the service takes text parts only ([../api/chat-completions.md](../api/chat-completions.md)); its memory effect was not measured on its own |
| Sampling preset `chat` (temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence penalty 0, repetition penalty 1.0) | adopted | model data; applied by `sampling_preset` with policy `default`, so a caller's values win |
| Other sampling values (for example temperature 0.7, top_p 0.8, presence penalty 1.5 without reasoning) | not tried | a profile with another preset and a paired `evaluate`, plus the guard-off script count |
| Fetching a safetensors checkpoint with `fetch` | not tried | not implemented; the folder is placed by hand |
| Changing the weights (an output-layer adapter or a Korean fine-tune against other-script letters) | not tried | outside serving; a new checkpoint must keep the MTP head for `speculative_decoding` `mtp`, then pass the paired evaluation and the guard-off script count |

## Results

- Vocabulary: 248,077 tokens, read from the checkpoint's `tiktoken.model` with the special tokens of `tokenizer_config.json` (ARCHITECTURE.md section 4.1); each reasoning marker is one token.
- Weights with and without the MTP head, start, memory and throughput per profile: [../operations/memory-and-concurrency.md](../operations/memory-and-concurrency.md). Accuracy per technique: the pages under [../techniques/](../index.md#techniques).

## Sources

- Model data and profiles at commit `0d65a7b`; ARCHITECTURE.md sections 4.1, 5, 6, 13 (D2, D8, D11).
- Rounds 5 and 6 of [../operations/measurement.md](../operations/measurement.md).
