# Basalt v0.7.3 on Qwen4-35B-A3B

For single-choice text on a dedicated RTX 5090, [`qwen4-rtx5090-basalt-chat`](../../REFERENCE.md#basalt-on-one-rtx-5090) with DFlash 2 gave higher throughput at 1 and 16 clients. Choose [vLLM](vllm.md) for higher peak throughput, multiple choices or a script guard that can stay active alongside native tools or JSON.

## Premises

- [Basalt v0.7.3](https://github.com/jesdga95/basalt/releases/tag/v0.7.3), Linux x64, commit `fc721dec25adfb0ea7fb1dcbc2bd05c6508599af`. The [local image](../../src/polyagent_inference/engines/basalt/Dockerfile) starts `basalt serve` directly. The [upstream image](https://github.com/jesdga95/basalt/blob/v0.7.3/Dockerfile) sets `--config`, which conflicts with the adapter's model path and alias.
- [Pinned NVFP4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/blob/fde27ca96fb02865c677d689a453ae23e826ddfb/Qwen4-35B-A3B-NVFP4.basalt), one RTX 5090, 32,607 MiB, driver 595.71, 8 CPUs and 64 GiB host memory for the container. The n-gram table is in RAM. NVFP4 KV and 32,768 tokens per context. The operating profile uses 28 slots. The earlier comparison used 48.
- Compared with `qwen4-rtx5090-dedicated-chat` on vLLM `0.35.0rc1.dev499+gf07ca0633` and its [own checkpoint](../models/qwen4-35b-a3b.md). Both engine and weights change. The chat preset and requested reasoning budget of 256 match. At 512 output tokens the Basalt server reserved space for an answer and capped sampling in the thinking phase at 240 (B7).
- [Run records](../operations/measurement.md#runs-cited-by-the-wiki), 2026-12-12 and 2026-12-14. The server ran on an internal Docker network. The gateway and engine published no ports.

## Options

| Option | Status | Basis |
|---|---|---|
| Strict function arguments | adopted | [Tool choice, parallel limits and comparison](../api/chat-completions.md#strict-function-arguments) |
| Single-choice text adapter, separate pack and image | adopted | The [adapter](../../src/polyagent_inference/engines/basalt/adapter.py) supplies `--allowed-host` with the profile's container name. Docker and Compose keep their default host names (B6). |
| Replace the dedicated vLLM profile | tried, not adopted | At its [operating point](#choosing-between-dedicated-text-profiles) the dedicated vLLM profile served more clients at higher throughput and lower first-token p99. |
| 28 slots, 28.8 GiB budget on a 31.8 GiB card | adopted | Highest tested cap that met the short-request bounds twice after a long batch. The reserve of 3,072 MiB guides cache placement (B9). |
| 32, 36, 40 or 44 slots | tried, not adopted | 40 was faster for short prompts alone. The 32, 36 and 40 caps missed the first-token goal after long traffic. The 44-slot sweep missed it even on short prompts alone. |
| N-gram table in RAM | adopted | Keeps row reads independent of storage latency. Costs 10.7 GiB in this pack. Direct reads on NVMe gave similar short-run throughput. |
| Enabling raw GBNF for every profile | tried, not adopted | Only a selected grammar needs it. The profile without `script_guard` refused raw grammar while retaining JSON and tools. |
| Suffix lookup with DFlash 2 | tried, not adopted | The default set `lookup=3`. Use `--suffix-draft 0` for the seven-draft bound (B4). |
| Soft bias or a hard token mask | tried, not adopted | A direct `logit_bias` request got HTTP 400 even at one slot (B5). No mask mechanism was established. |
| Optional answer grammar for [script_guard](../techniques/script-guard.md) | adopted | Blocks the tested split letters and preserves a split jamo. A grammar uses the format slot and excludes native tools. |
| GBNF with native tools or a union of the two grammars | tried, not adopted | [Handler and grammar checks](#guard-and-tool-composition) found a request conflict and a text branch that admits invalid calls. |
| Guard policy `default` | tried, not adopted | In a [local request check](../operations/measurement.md#runs-cited-by-the-wiki) JSON displaced the grammar automatically but native tools still failed. Keep `optional` so the caller explicitly disables the guard for either. |
| MTP, one draft token | tried, not adopted | The adapter accepts it. At 16 and above it trailed DFlash 2. |
| DFlash 2, seven draft tokens | adopted | Faster than drafting off on the guarded workload at 16, 28 and 40. |
| INT8 KV instead of NVFP4 | tried, not adopted | Nearly identical throughput at 32 and still over the latency bound at 48. |
| [Images with `--vision dynamic`](#image-input) | opt in | The processor fixes the pixel cap. The gateway limits image count and concurrency. |

## Image input

Use the [image settings](../../REFERENCE.md#basalt-on-one-rtx-5090) in a separate profile. The [Qwen4-35B-A3B processor](https://github.com/jesdga95/basalt/blob/v0.7.3/include/basalt/models/qwen4exp/vision_geometry.hpp) caps the encoded image at 16,384 merged tokens (16,777,216 pixels). A smaller profile cap cannot be honoured. In the [dedicated run](../operations/measurement.md#engine-choice-and-request-guarantees), 4096×4096, 4097×4096 and 8192×8192 PNGs all added 16,386 prompt tokens including markers. The gateway refused two images together, returned 429 for a second image request during processing and accepted one after completion.

Keep latency-sensitive text off this profile during large images. With 28 slots, four short requests sent 250 ms after one 4096×4096 frame took 4.17–4.82 s to the first text or reasoning token, exceeding the 1 s target. The same requests took 24–56 ms alone. Bypassing the gateway reproduced the delay. Basalt reported 4.39 s of media processing in each run, outside its per-slot first-token figures. Measure from the client.

## Results

### Choosing between dedicated text profiles

With the guard enabled and 192 requests per level, compare the two Basalt sweeps below with [vLLM round 9](../operations/memory-and-concurrency.md#results). At 28 clients Basalt delivered 2,202 / 2,215 tokens/s with first-token p99 of 615 / 652 ms. At 48 clients vLLM delivered 2,748 / 2,762 tokens/s with 248 / 228 ms. At equal concurrency, Basalt delivered 398 / 400 tokens/s at 1 and 1,817 / 1,817 at 16, against 203 / 203 and 1,554 / 1,556 on vLLM.

These are separate runs on different checkpoints. Round 9 predates the vLLM guard's [tail rule](../techniques/script-guard.md). With that rule, round 13 reached 2,722 / 2,734 tokens/s at 48. Only Basalt's selection also used the short-request results after a long batch.

### Operating point, 2026-12-14

The [product commands](../../REFERENCE.md#basalt-on-one-rtx-5090) exercise the gateway on an internal network. Each level uses 192 streaming requests with the bundled Korean prompts and `--max-tokens 512`. A separate warm-up wave at the highest concurrency precedes each sweep. Compare steady-state p99 against 1,000 ms to first token and 50 ms per output token.

On `1f673cf`, the product verified the newly downloaded pack and started the local `0.7.3-r1` image in 22.6 s for `up`. Both this start and the 40-slot start followed a full pack hash check by `fetch`. Cold page-cache start times remain unknown. On the same launch, two `measure --concurrency 1,16,24,28` sweeps each selected 28. Across 1,536 measured answers there were no request errors or letters outside the guard's list. Of those answers, 1,078 ended with `finish_reason: length` under the 512-token cap. Use these figures for load planning. They do not measure whether an answer was complete. The separate warm-up waves of 28 had first-token p99 of 1,041 and 595 ms. Warm up before admitting clients.

| Clients | Output tokens/s, runs 1 / 2 | First-token p99 (ms) | Per-output-token p99 (ms) |
|---|---|---|---|
| 1 | 398 / 400 | 61 / 63 | 3.1 / 3.1 |
| 16 | 1817 / 1817 | 370 / 357 | 10.2 / 9.7 |
| 24 | 2125 / 2132 | 555 / 502 | 13.4 / 12.6 |
| 28 | 2202 / 2215 | 615 / 652 | 14.4 / 14.3 |

The 28-slot cap costs about 8.5% of the mean throughput seen at 40 with short prompts alone (2,404 and 2,425 output tokens/s in the [40-slot comparison](../operations/measurement.md#runs-cited-by-the-wiki)). It leaves room for the slower first responses after long requests.

- With drafting disabled in a [separate profile](../../REFERENCE.md#basalt-on-one-rtx-5090) and the same guard active, `measure --concurrency 28` gave 1,615 tokens/s with first-token p99 of 1,417 ms and per-output-token p99 of 21.7 ms. With DFlash 2 the two-run mean was 37% faster. A separate GPU workload started after this measurement, during the next run with both techniques off. Exclude that last run from dedicated-card comparisons.
- On the 28-slot profile, `measure --without script_guard` at 16 and 28 gave 1,839 and 2,251 tokens/s. The check counted 2,464 banned letters in 233 of 384 answers. At 28, mean guarded throughput was 1.9% lower than the single unguarded run.
- `evaluate --concurrency 16 --max-tokens 4096 --against …` gave 362 correct out of 500 KMMLU questions (72.4%). The correct set matched the [Basalt text trials](../operations/measurement.md#runs-cited-by-the-wiki) control exactly, with no errors, unparseable answers or length finishes. That control scored 362 against 360 for dedicated vLLM (29 unique successes against 27, paired McNemar p = 0.894).
- Across this launch the card reached 25,458 MiB used with a minimum of 6,646 MiB free in 0.5 s samples. The container peaked at 29.1 GiB, reported 456 microseconds of CPU throttling and had no out-of-memory events.

### Short requests after a long batch

At each slot cap, start the engine, run the probes, submit a batch of as many long prompts as there are slots, then run `measure` twice with `--concurrency` set to the cap. Each sweep starts with its own warm-up. The client used distinct synthetic prompts of 28,650 or 28,651 tokens, temperature 0.8, reasoning off and up to 4,096 output tokens. Every long request completed with HTTP 200. One response stopped after 113 tokens at 40 slots and one after 3,533 at 36. The 40-slot launch reached 39 concurrent requests in one-second samples. All smaller launches filled every slot.

| Slots | Duration per long request (s) | Warm-up first-token p99 (ms) | Measured first-token p99 (ms) | Measured output tokens/s |
|---|---|---|---|---|
| 40 | 22–154 | 3588 / 1144 | 1021 / 1003 | 2331 / 2370 |
| 36 | 111–155 | 3149 / 912 | 1097 / 870 | 2295 / 2304 |
| 32 | 95–134 | 2324 / 766 | 1031 / 839 | 2240 / 2227 |
| 28 | 69–88 | 1499 / 647 | 966 / 686 | 2157 / 2171 |

All eight measured levels had zero errors and zero banned letters, with per-output-token p99 at most 19.1 ms. Only 28 met both latency objectives twice. Even there, allow for slower first tokens during warm-up. The first measured p99 left just 34 ms of margin. This test covers one long batch per cap and subsequent short traffic. It gives no bound for mixed arrivals.

At 28 slots all long requests generated 4,096 tokens. There were no preemptions. The engine reduced expert slots from 10,240 to 7,859. The card reached 28,930 MiB used with at least 3,174 MiB free in samples. Container memory peaked at 31.3 GiB, with CPU throttling in 600 of 1,988 periods and no out-of-memory events.

In the [slot and technique trials](../operations/measurement.md#runs-cited-by-the-wiki), seven DFlash 2 draft tokens raised guarded throughput at 40 by 25% over no drafting. The guard cost 4.5% with drafting enabled.

### Pack and launch

- The CPU inspection of the pinned pack matched the 64 KiB header and three tokenizer section hashes (B1). The Basalt engine reads its own tokenizer. The planner needs neither masks nor marker IDs here.
- The cached pack must match the [model record](../../src/polyagent_inference/models/data/qwen4-35b-a3b.json).
- On 2026-12-14 the product command `pai fetch qwen4-rtx5090-basalt-chat` ran with an empty models directory and no `HF_TOKEN`. The full transfer and verification took 52 min 31 s. The file was 34,384,266,513 bytes and matched the pinned SHA-256.
- The local `0.7.3-r1` build used a digest-pinned Python base. The measured build ran `docker build` in a directory containing the Dockerfile and the archive. The [public example](../../REFERENCE.md#basalt-on-one-rtx-5090) uses `--file` to select the Dockerfile from the checkout. The Dockerfile checks the release archive by SHA-256 and pins CUDA packages by version. The image ID on the measured host was `sha256:8ef94b042fe2202a915801a7520f5327f86b637144776418019985027cf95748`. The local tag can be reassigned. The package wheels are not hash-locked. The release check alone cannot identify the build.

### API checks

- Direct requests returned HTTP 200 for all six declared efforts. With a 64-token reasoning budget, `none` sampled zero reasoning tokens and each positive effort sampled 64. An unknown effort gave HTTP 400. A request using an unlisted Host got HTTP 403.
- With the guard off, `tools` plus `response_format` under `auto` produced a parsed weather call on a tool prompt and a schema-bound answer on an explicit no-tool prompt. A generic animal question sometimes produced a search call. Required and named choices produced calls, including a named call with London as the argument when no location had been asked for. Tool probes assess structure. The gateway checked JSON only on the answer branch, in ordinary and streamed responses. The guard conflicts with native tools and separate JSON constraints. For strict auto requests see [guarded serial calls](../api/chat-completions.md#guarded-serial-calls).
- A Compose launch with the guard removed refused a raw grammar request with HTTP 400. The gateway switch `--without script_guard` for `measure` leaves the launch setting unchanged.

### Guard and tool composition

The [2026-12-15 GPU run](../operations/measurement.md#runs-cited-by-the-wiki) used the 28-slot profile with DFlash 2. The engine directly refused active tools with the operating GBNF (HTTP 400). It also refused a single bias entry. The gateway refused the native tool and grammar combination before submission in both stream modes. A JSON schema collided separately with the grammar's format slot. With tool choice `none`, the guard stayed on and the server answered in Korean.

With the guard explicitly off, temperature 0 and reasoning off, `Call search_web with exactly this query, verbatim: 東京` returned `東京` after one JSON decode, both with and without a response schema. Ordinary arguments contained the two letters. Streamed arguments used `\u6771\u4eac`, with the same decoded value and a final `[DONE]`. The raw counts were 2 and 0 respectively. An explicit no-tool prompt with the same schema returned the object with name `x` and count 7 in both modes. Required and named choices produced the expected search value. A follow-up with the matching tool ID was accepted but its answer omitted the requested result code.

Two separate experiments isolated the handler and grammar. Neither of these ran model inference.

- HTTP with the [release handler](https://github.com/jesdga95/basalt/blob/v0.7.3/serve/handler.py#L1342-L1351), Qwen4 template, both grammar switches on, a byte tokenizer with control tokens and fixed engine output. Active tools plus explicit GBNF returned HTTP 400 before any submission. With native tools the prompt contained the weather tool description. With only a grammar allowing text or a literal weather call the parser still returned a call from the supplied tokens, but the prompt omitted the description. A parsed call alone cannot establish that the model saw the tool.
- CPU grammar state from [v0.7.3](https://github.com/jesdga95/basalt/tree/v0.7.3/src/program/grammar), using the release test tool form. An experimental union of the operating profile's answer grammar and `tool_call_gbnf` for `weather(city: string)` accepted Korean text and rejected plain `東京`. It accepted `東京` in a call despite the guard. The text branch also admitted a call to `other` with `Tokyo` and the malformed string `<tool_call>garbage</tool_call>`. The tool grammar alone rejected both. This checks byte sequences. The Qwen4 parser distinguishes a control token from ordinary text with the same spelling.

Use [guarded serial calls](../api/chat-completions.md#guarded-serial-calls) when the request fits the combined grammar.

The single-slot HTTP probes covered developer prompts, tool history and streamed usage. They do not establish tool selection accuracy, safe GPU sharing or latency under sustained mixed loads.

## Sources

- [Engine facts B1–B9](../../ARCHITECTURE.md#13-engine-facts), [Qwen4 guide](https://github.com/jesdga95/basalt/blob/v0.7.3/docs/models/qwen4-35b-a3b.md), [sampling and grammar](https://github.com/jesdga95/basalt/blob/v0.7.3/docs/configuration/sampling.md) and [pack format](https://github.com/jesdga95/basalt/blob/v0.7.3/tools/model_file.py).
- [Product probes](../../src/polyagent_inference/engines/basalt/probes.py), [measurement method and run inventory](../operations/measurement.md).
