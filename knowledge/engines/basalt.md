# Basalt v0.7.3 on Qwen4-35B-A3B

Use the [dedicated text trial](../../REFERENCE.md#basalt-on-one-rtx-5090) to test low-concurrency workloads. Keep [vLLM](vllm.md) for the existing high-concurrency service and for callers that need a script guard alongside JSON or tool calls.

## Premises

- [Basalt v0.7.3](https://github.com/jesdga95/basalt/releases/tag/v0.7.3), Linux x64, commit `fc721dec25adfb0ea7fb1dcbc2bd05c6508599af`. The [local image](../../src/polyagent_inference/engines/basalt/Dockerfile) starts `basalt serve` directly. The [upstream image](https://github.com/jesdga95/basalt/blob/v0.7.3/Dockerfile) sets `--config`, which conflicts with the adapter's model path and alias.
- [Pinned NVFP4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/blob/fde27ca96fb02865c677d689a453ae23e826ddfb/Qwen4-35B-A3B-NVFP4.basalt), one RTX 5090, 32,607 MiB, driver 595.71, 8 CPUs and 64 GiB host memory for the container. The n-gram table is in RAM. NVFP4 KV, 32,768 context, 48 running slots and drafting off unless specified.
- Compared with `qwen4-rtx5090-dedicated-chat` on vLLM `0.35.0rc1.dev499+gf07ca0633` and its [own checkpoint](../models/qwen4-35b-a3b.md). Both engine and weights change. The chat preset and requested reasoning budget of 256 match. At 512 output tokens the Basalt server reserved space for an answer and capped sampling in the thinking phase at 240 (B7).
- [Run records](../operations/measurement.md#runs-cited-by-the-wiki), 2026-12-12. The server ran on an internal Docker network. The gateway and engine published no ports.

## Options

| Option | Status | Basis |
|---|---|---|
| Single-choice text adapter, separate checkpoint, profile and image | adopted | [Adapter](../../src/polyagent_inference/engines/basalt/adapter.py), [reader](../../src/polyagent_inference/models/basalt.py) and [profile](../../src/polyagent_inference/profiles/examples/qwen4-rtx5090-basalt-chat.json) use the existing planner, engine interface and gateway. Docker and Compose have to set the host name used by the client (B6). |
| Replace the dedicated vLLM profile | tried, not adopted | The trial missed the first-token bound at 48. The API also lacks multiple choices and token bias. |
| Set a GPU memory budget from file size or VRAM reserve | not tried | Neither expresses a verified peak. Measure under representative concurrent long prompts before considering shared use. |
| Soft bias or a hard token mask | tried, not adopted | A direct `logit_bias` request got HTTP 400 even at one slot (B5). No mask mechanism was established. |
| Optional answer grammar for [script_guard](../techniques/script-guard.md) | adopted | Blocks the tested split letters and preserves a split jamo. A grammar uses the format slot and excludes tools. |
| MTP, one draft token | adopted | Available for latency-sensitive single-user trials. Throughput fell at 16 or more. |
| DFlash 2, seven draft tokens | adopted | Best qualifying throughput among the tested Basalt drafters. Leave drafting off for the reference profile. |
| INT8 KV instead of NVFP4 | tried, not adopted | Nearly identical throughput at 32 and still over the latency bound at 48. |
| Images with `--vision dynamic` | tried, not adopted | The raw one-slot colour probe identified red and blue. The profile's image count and pixel limits have no verified mapping. |

## Results

### Pack and launch

- On the initial CPU tree the planner needed marker IDs even with just the sampling preset. The pack reader now resolves them without changing the planner. The 64 KiB header and three tokenizer sections matched the pinned file's structure and section hashes (B1). Of 248,320 IDs, 248068 and 248069 are `<think>` and `</think>`, 174675 is `한국`, and 159 is the single byte e3.
- A local HTTP fixture served a small pack to an empty `Store.fetch` and saw one download over two fetches. The full pack was staged by ranged download. It matched the [model record](../../src/polyagent_inference/models/data/qwen4-35b-a3b.json) at 34,384,266,513 bytes, then `fetch` reverified the cached file. A full network transfer through the CLI remains untested.
- `plan`, `render`, `up --check-in-network`, `probe`, `serve` and `down` used the product CLI. The clean launch took 16.6 s through release identification. The capacity probe matched 48 slots and 32,768 tokens (B2). This measures reported configuration, not 48 simultaneous full contexts. During the clean sweep and prefix tests, one-second whole-GPU samples reached 25,560 MiB. A Docker sample after the sweep showed 33.1 GiB of host memory.

### API checks

- The engine probes checked release, checkpoint, alias, capacity, JSON schema with reasoning off and on, budget, auto/required/named tools and log probabilities. With a cap of 32 the model sampled 32 reasoning tokens against 240 in the control. Usage reported 48 with the cap, including 16 server-added tokens (B7).
- Through the gateway, system and developer prompts returned their requested numbers. Tool history returned the supplied temperature, 27 °C. Text and tool streams ended with a finish reason, usage and `[DONE]`. Streamed arguments parsed with city Seoul. After a client closed early the gateway logged a broken pipe and served the next request. A synthetic error event followed by `[DONE]` yielded only the error in the gateway test.
- The gateway refused multiple choices, `parallel_tool_calls: false`, tools with a schema, invalid reasoning effort and nonempty bias with HTTP 400. The tool probes check form. They cannot establish the meaning of every argument.
- A direct GBNF trial used the two-token letters `ヅ` and `丂` and three-token `ㄱ`. The four unconstrained requests in an eight-request batch each copied both banned letters. Each constrained request retained the jamo and neither banned letter. In another test eleven banned letters remained in reasoning and none appeared in the constrained answer. Some adversarial prompts hit the length limit. This evidence covers these inputs only.

### Workload

`measure --concurrency 1,16,32,48 --requests 48 --max-tokens 512 --slo-ttft-p99 1 --slo-tpot-p99 0.05` used the bundled Korean prompts after a warm-up wave of 48. The table gives output tokens/s in concurrency order. The best qualifying level must meet both p99 bounds. The guard was off unless specified. Each row is a single sweep.

| Run | 1 | 16 | 32 | 48 | Best qualifying concurrency | p99 first token / per output token at 48 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| vLLM `control` | 208 | 1487 | 2055 | 3081 | 48 | 248 / 14.6 |
| Basalt `clean` | 345 | 1392 | 1680 | 1950 | 32 | 1395 / 20.9 |
| `mtp` | 405 | 1281 | 1484 | 1606 | 32 | 1180 / 33.2 |
| `dflash2` | 402 | 1820 | 2175 | 2511 | 32 | 1074 / 15.6 |
| `int8`, only `kv_cache_precision.dtype` changed | 348 | 1397 | 1680 | 1984 | 32 | 1324 / 27.1 |
| Optional grammar `off` | 345 | 1400 | 1671 | 2000 | 32 | 1184 / 19.2 |
| Optional grammar on, `guard` | 343 | 1390 | 1641 | 1963 | 32 | 1386 / 28.6 |

- [Variant entries](../../REFERENCE.md#basalt-on-one-rtx-5090). The server logs reported `drafter=mtp spec=2` and `drafter=dflash2 spec=8`, both with suffix lookup disabled (B4). A request sampled from the final metrics of each run showed actual draft proposals and acceptances, respectively 100 of 115 and 2 of 4. These are individual requests. At concurrency 32, DFlash 2 improved throughput 30% over the Basalt reference and met the bounds at 689 ms and 12.9 ms.
- `control` and `off` used `--without script_guard`. In the same Basalt launch, the guard-off check counted 939 banned letters across 124 of 192 measured answers. With the grammar on it found zero across 192. Throughput at 32 fell 1.8%. The gateway refused tools and JSON with the grammar active and served both with it switched off.
- `evaluate --concurrency 16 --max-tokens 4096 --against …`, 500 KMMLU questions. Basalt `base` scored 362 against 360 for the dedicated vLLM control. Only Basalt got 29 right and only vLLM got 27 right (paired McNemar p = 0.894). This run does not establish a quality advantage. Both drafters and the grammar each agreed with `base` on which questions were right. INT8 KV also scored 362. Relative to `base` it gained 30 answers and lost 30. No request error, unparseable answer or length finish occurred in these evaluations.
- Prefix check through the gateway on `clean`. Sending a 2,726-token prompt twice gave 0 and 2,721 cached tokens. Changing the last letter gave 0. With eight streams of 512 tokens, a 12,034-token prompt sent after one stream's 40th gap coincided with 315–316 ms maximum gaps on all eight streams. The control saw 7–8 ms on seven and 1,012 ms on one. This pair cannot establish a bound on stalls.

## Open questions

Repeat at the intended concurrency with real prompt lengths before selecting an operating point. Test the guard and a drafter together before assuming their individual results carry over. No trial measured concurrent full contexts or tool-call accuracy.

## Sources

- [Engine facts B1–B7](../../ARCHITECTURE.md#13-engine-facts), [Qwen4 guide](https://github.com/jesdga95/basalt/blob/v0.7.3/docs/models/qwen4-35b-a3b.md), [sampling and grammar](https://github.com/jesdga95/basalt/blob/v0.7.3/docs/configuration/sampling.md) and [pack format](https://github.com/jesdga95/basalt/blob/v0.7.3/tools/model_file.py).
- [Product probes](../../src/polyagent_inference/engines/basalt/probes.py), [measurement method and run inventory](../operations/measurement.md).
