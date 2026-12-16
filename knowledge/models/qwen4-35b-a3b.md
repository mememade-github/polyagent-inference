# Qwen4-35B-A3B

The vLLM profiles serve a mixture-of-experts model with reasoning markers and a multi-token-prediction head, in a third-party NVFP4 W4A16 checkpoint that fits one RTX 5090 with room for its KV cache. `fetch` downloads it at the pinned commit without a token and checks each file against the hub's listing (results).

## Premises

- Model data `src/polyagent_inference/models/data/qwen4-35b-a3b.json`: family `qwen4`, inputs `image`, traits `reasoning_markers` and `mtp_head`, markers `<think>` and `</think>`, three artifacts, `nvfp4-w4a16`, `basalt-nvfp4` and [`magnitude-nvfp4`](../engines/magnitude.md).
- Checkpoint `TechPrototyper/Qwen4-35B-A3B-NVFP4-W4A16-vllm` at commit `4fde50260d4d362626f4f8a4527187393d6ee8d0`, fetched to `MODELS/Qwen4-35B-A3B-NVFP4-W4A16-vllm/` (REFERENCE.md, service commands; ARCHITECTURE.md section 6).
- Served on vLLM `0.35.0rc1.dev499+gf07ca0633` ([../engines/vllm.md](../engines/vllm.md)); the `qwen4` family row adds `--trust-remote-code` and `--reasoning-parser qwen4`, and `--language-model-only` unless the profile opens image input, and KV cache precision adds `--attention-config.indexer_kv_dtype fp8` (D2, D11; ARCHITECTURE.md section 5).
- The checkpoint's n-gram embedding tables stay in host memory by default (D8); the bundled profiles give the engine container 64 GB.

## Options

| Option | Status | Basis |
|---|---|---|
| NVFP4 W4A16 checkpoint above | adopted | fits one RTX 5090 with a KV cache and serves the bundled [vLLM profiles](../operations/memory-and-concurrency.md) |
| `basalt-nvfp4` | adopted | [Basalt v0.7.3](../engines/basalt.md) loads its own pack and embedded vocabulary. The planner uses the largest observed GPU weight placement, 19.4 GiB with MTP (19.1 GiB with DFlash 2 or drafting off). KV and scratch are additional. |
| `--language-model-only` (text only) in every bundled vLLM Qwen4 profile but the vision one | adopted | the vision encoder costs weights and KV cache (D27) that a text-only profile does not use |
| Image input (`serving.images`, 2 images of at most 4,194,304 pixels each) in `qwen4-rtx5090-dedicated-vision-chat` | adopted | the checkpoint answered images (D27); the pixel cap is the checkpoint README's, and an image takes (width / 32) × (height / 32) + 2 prompt tokens up to it (D28); budget, `parallel` and requests with images in flight from rounds 12 and 15 ([../operations/vision-profile.md](../operations/vision-profile.md)) |
| Sampling preset `chat` (temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence penalty 0, repetition penalty 1.0) | adopted | model data; applied by `sampling_preset` with policy `default`, so a caller's values win |
| Fetching the checkpoint with `fetch` | adopted | round 9: from nothing, every file matched the listing and the earlier hand-placed copy, and the dedicated profile started and passed its probes from it (results) |

## Results

- Vocabulary: 248,077 tokens, read from the checkpoint's `tiktoken.model` with the special tokens of `tokenizer_config.json` (ARCHITECTURE.md section 4.1); each reasoning marker is one token.
- Download from nothing (round 9, 2026-12-10, the `fetch` tree before its audit fixes, anonymous, one server): 58 files, 45.7 GB, in 4,183 s (about 11 MB/s, one file at a time, no interruption); each file checked as it finished (LFS by sha256, others by git blob id).
- Cached verification (commit `4e6b268`, 2026-12-10, the same folder): `fetch` online and again with the hub unreachable downloaded nothing and verified the 58 files in 19 s each, with the files in the page cache (result files `final-online.*` and `final-offline.*` beside round 9's fetch results). Every file's sha256 equalled the earlier hand-placed copy's; that copy holds besides only a `.cache/huggingface/` folder of download metadata. From the fetched folder, `plan`, `up` (122 s until healthy), all 14 probes and two `measure` sweeps of `qwen4-rtx5090-dedicated-chat` passed on the final tree.
- Weights with and without the MTP head, start, memory and throughput per profile: [../operations/memory-and-concurrency.md](../operations/memory-and-concurrency.md). Accuracy per technique: the pages under [../techniques/](../index.md#techniques).

## Sources

- [Model data](../../src/polyagent_inference/models/data/qwen4-35b-a3b.json), [bundled profiles](../../src/polyagent_inference/profiles/examples) and ARCHITECTURE.md sections 4.1, 5, 6 and 13 (D2, D8, D11).
- Rounds 5, 6 and 9 of [../operations/measurement.md](../operations/measurement.md).
