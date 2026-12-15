# Basalt v0.7.3 on Qwen4-35B-A3B

For single-choice text on a dedicated RTX 5090, [`qwen4-rtx5090-basalt-chat`](../../REFERENCE.md#basalt-on-one-rtx-5090) with DFlash 2 gave higher throughput at 1 and 16 clients. Choose [vLLM](vllm.md) for higher peak throughput, multiple choices or a script guard that can stay active alongside tools or JSON.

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
| Other explicit VRAM reserves | not tried | Compare short sweeps and concurrent long batches at the same cap, including free memory, expert residency and preemption. |
| Accept all Host values | not tried | The [Host check](https://github.com/jesdga95/basalt/blob/v0.7.3/serve/handler.py#L210) can be relaxed with a wildcard. The container name worked while an unlisted name was refused. Revisit only if a required client cannot use an explicit name. |
| N-gram table in RAM | adopted | Keeps row reads independent of storage latency. Costs 10.7 GiB in this pack. Direct reads on NVMe gave similar short-run throughput. |
| Enabling raw GBNF for every profile | tried, not adopted | Only a selected grammar needs it. The profile without `script_guard` refused raw grammar while retaining JSON and tools. |
| Suffix lookup with DFlash 2 | tried, not adopted | The default set `lookup=3`. Use `--suffix-draft 0` for the seven-draft bound (B4). |
| Soft bias or a hard token mask | tried, not adopted | A direct `logit_bias` request got HTTP 400 even at one slot (B5). No mask mechanism was established. |
| Optional answer grammar for [script_guard](../techniques/script-guard.md) | adopted | Blocks the tested split letters and preserves a split jamo. A grammar uses the format slot and excludes tools. |
| GBNF with active tools or a union of the two grammars | tried, not adopted | [Handler and grammar checks](#guard-and-tool-composition) found a request conflict and a text branch that admits invalid calls. |
| Guard policy `default` | tried, not adopted | In a [local request check](../operations/measurement.md#runs-cited-by-the-wiki) JSON displaced the grammar automatically but tools still failed. Keep `optional` so the caller explicitly disables the guard for either. |
| MTP, one draft token | tried, not adopted | The adapter accepts it. At 16 and above it trailed DFlash 2. |
| DFlash 2, seven draft tokens | adopted | Faster than drafting off on the guarded workload at 16, 28 and 40. |
| INT8 KV instead of NVFP4 | tried, not adopted | Nearly identical throughput at 32 and still over the latency bound at 48. |
| Images with `--vision dynamic` | tried, not adopted | The raw one-slot colour probe identified red and blue. The profile's image count and pixel limits have no verified mapping. |

## Results

### Choosing between dedicated text profiles

With the guard enabled and 192 requests per level, compare the two Basalt sweeps below with [vLLM round 9](../operations/memory-and-concurrency.md#results). At 28 clients Basalt delivered 2,202 / 2,215 tokens/s with first-token p99 of 615 / 652 ms. At 48 clients vLLM delivered 2,748 / 2,762 tokens/s with 248 / 228 ms. At equal concurrency, Basalt delivered 398 / 400 tokens/s at 1 and 1,817 / 1,817 at 16, against 203 / 203 and 1,554 / 1,556 on vLLM.

These are separate runs on different checkpoints. Round 9 predates the vLLM guard's [tail rule](../techniques/script-guard.md). With that rule, round 13 reached 2,722 / 2,734 tokens/s at 48. Only Basalt's selection also used the short-request results after a long batch.

### Operating point, 2026-12-14

The [product commands](../../REFERENCE.md#basalt-on-one-rtx-5090) exercise the gateway on an internal network. Each level uses 192 streaming requests with the bundled Korean prompts and `--max-tokens 512`. A separate warm-up wave at the highest concurrency precedes each sweep. Compare steady-state p99 against 1,000 ms to first token and 50 ms per output token.

On `1f673cf` (`release28`), the product verified the newly downloaded pack and started the local `0.7.3-r1` image in 22.6 s for `up`. Both this start and the 40-slot `operating` start followed a full pack hash check by `fetch`. Cold page-cache start times remain unknown. All ten probes passed. On the same launch, two `measure --concurrency 1,16,24,28` sweeps each selected 28. Across 1,536 measured answers there were no request errors or letters outside the guard's list. Of those answers, 1,078 ended with `finish_reason: length` under the 512-token cap. Use these figures for load planning. They do not measure whether an answer was complete. The separate warm-up waves of 28 had first-token p99 of 1,041 and 595 ms. Warm up before admitting clients.

| Clients | Output tokens/s, runs 1 / 2 | First-token p99 (ms) | Per-output-token p99 (ms) |
|---|---|---|---|
| 1 | 398 / 400 | 61 / 63 | 3.1 / 3.1 |
| 16 | 1817 / 1817 | 370 / 357 | 10.2 / 9.7 |
| 24 | 2125 / 2132 | 555 / 502 | 13.4 / 12.6 |
| 28 | 2202 / 2215 | 615 / 652 | 14.4 / 14.3 |

The 28-slot cap costs about 8.5% of the mean throughput seen at 40 with short prompts alone. It leaves room for the slower first responses after long requests.

- With drafting disabled in a [separate profile](../../REFERENCE.md#basalt-on-one-rtx-5090) and the same guard active, `measure --concurrency 28` gave 1,615 tokens/s with first-token p99 of 1,417 ms and per-output-token p99 of 21.7 ms. With DFlash 2 the two-run mean was 37% faster. A separate GPU workload started after this measurement, during the next run with both techniques off. Exclude that last run from dedicated-card comparisons.
- On `release28`, `measure --without script_guard` at 16 and 28 gave 1,839 and 2,251 tokens/s. The check counted 2,464 banned letters in 233 of 384 answers. At 28, mean guarded throughput was 1.9% lower than the single unguarded run.
- `evaluate --concurrency 16 --max-tokens 4096 --against …` gave 362 correct out of 500 KMMLU questions (72.4%). The correct set matched `base` exactly, with no errors, unparseable answers or length finishes.
- Across this launch the card reached 25,458 MiB used with a minimum of 6,646 MiB free in 0.5 s samples. The container peaked at 29.1 GiB, reported 456 microseconds of CPU throttling and had no out-of-memory events.

### Short requests after a long batch

At each slot cap, start the engine, run the probes, submit a batch of as many long prompts as there are slots, then run `measure` twice with `--concurrency` set to the cap. Each sweep starts with its own warm-up. The external client used the same prompt construction and sampling settings as [the 40-slot capacity test](#long-generations-with-all-40-slots-active). Every long request completed with HTTP 200. One response stopped after 113 tokens at 40 slots and one after 3,533 at 36. The 40-slot launch reached 39 concurrent requests in one-second samples. All smaller launches filled every slot.

| Slots | Duration per long request (s) | Warm-up first-token p99 (ms) | Measured first-token p99 (ms) | Measured output tokens/s |
|---|---|---|---|---|
| 40 | 22–154 | 3588 / 1144 | 1021 / 1003 | 2331 / 2370 |
| 36 | 111–155 | 3149 / 912 | 1097 / 870 | 2295 / 2304 |
| 32 | 95–134 | 2324 / 766 | 1031 / 839 | 2240 / 2227 |
| 28 | 69–88 | 1499 / 647 | 966 / 686 | 2157 / 2171 |

All eight measured levels had zero errors and zero banned letters, with per-output-token p99 at most 19.1 ms. Only 28 met both latency objectives twice. Even there, allow for slower first tokens during warm-up. The first measured p99 left just 34 ms of margin. This test covers one long batch per cap and subsequent short traffic. It gives no bound for mixed arrivals.

At 28 slots all long requests generated 4,096 tokens. There were no preemptions. The engine reduced expert slots from 10,240 to 7,859. The card reached 28,930 MiB used with at least 3,174 MiB free in samples. Container memory peaked at 31.3 GiB, with CPU throttling in 600 of 1,988 periods and no out-of-memory events.

### Short prompts with 40 slots

Two sweeps on one launch of the local `0.7.3-r1` image, after `probe`. The separate warm-up waves of 40 had first-token p99 of 1,192 and 934 ms. Run a warm-up before admitting clients. Both sweeps selected 40 as the fastest qualifying level. Across the 1,536 measured answers there were no request errors and no letters outside the guard's list.

| Clients | Output tokens/s, runs 1 / 2 | First-token p99 (ms) | Per-output-token p99 (ms) |
|---|---|---|---|
| 1 | 398 / 397 | 62 / 62 | 3.0 / 2.9 |
| 16 | 1836 / 1843 | 475 / 494 | 10.2 / 10.3 |
| 32 | 2277 / 2262 | 811 / 830 | 15.6 / 16.4 |
| 40 | 2404 / 2425 | 968 / 899 | 18.1 / 18.9 |

- On the same launch, `measure --without script_guard` at 16 and 40 gave 1,884 and 2,492 tokens/s. The gateway counted 2,619 banned letters across 245 of 384 answers. At 40, the two guarded runs averaged 3.1% less throughput than the unguarded one.
- `evaluate --concurrency 16 --max-tokens 4096 --against …` on the same 500 KMMLU questions gave 362 correct (72.4%), with no request errors, unparseable answers or length finishes. The set of correct answers matched `base` exactly. This checks the combination of guard and DFlash 2 on these questions.
- `operating` started in 16.6 s and passed all ten probes. After the short sweeps and accuracy test, 40 clients submitted distinct synthetic prompts of 32,246–32,247 tokens together and generated 500 tokens each. All completed in 4.32–59.17 s. Two-second samples showed up to four requests running and zero preemptions. Across this launch the card peaked at 28,448 MiB used and had at least 3,656 MiB free in 0.5 s samples. The container peaked at 39.6 GiB, reported 771 microseconds of CPU throttling and no out-of-memory events.

### Long generations with all 40 slots active

An external client (`sustained`) submitted 40 distinct synthetic prompts together through the gateway with temperature 0.8, `reasoning_effort: "none"` and `max_tokens: 4096`. Each prompt had 28,650 or 28,651 tokens and requested a long numbered list. The server reported no prefix hits. All 40 responses reached 4,096 generated tokens (32,746–32,747 total) with HTTP 200. They took 126–193 seconds each. This exercises capacity, with no claim about the quality of truncated lists.

- One-second samples from `GET /metrics` showed 40 requests running together, zero preemptions and a reduction from 10,240 to 5,599 expert slots as KV demand grew. Whole-card samples every 0.5 s reached 28,940 MiB with a low of 3,164 MiB free. Container memory peaked at 32.2 GiB. The eight-CPU quota throttled execution in 1,519 of 2,120 periods. More CPUs for long batches remain untested.
- The launch had `drafter=dflash2 spec=8`. In the engine log a full 40-slot interval reported no drafts offered per window. In one short-prompt interval averaging 37.05 slots the engine offered 45.09 drafts and accepted 23.79 per window. A configured drafter does not imply acceleration on every batch.

### Slot and technique comparisons

These sweeps used the earlier image tag with the same engine release. Each row reports one run. Both profiles with the original 16 GiB shared-memory setting and launches with Docker's default used the same 8 CPU and 64 GiB container limits.

| Sweep | Concurrent clients | Output tokens/s | First-token p99 (ms) |
|---|---|---|---|
| `pilot40`, 40 slots | 32 / 36 / 40 / 44 | 2276 / 2367 / 2414 / 1920 | 813 / 840 / 901 / 3672 |
| `pilot44`, 44 slots | 40 / 42 / 44 | 2470 / 2469 / 2437 | 812 / 985 / 1012 |
| `no-draft`, 40 slots, guard only | 16 / 40 | 1436 / 1902 | 609 / 1012 |
| `combined`, 40 slots, guard and DFlash 2 | 16 / 40 | 1836 / 2387 | 425 / 946 |
| `switched-off`, same launch with `--without script_guard` | 16 / 40 | 1898 / 2500 | 338 / 935 |

- The first two sweeps separate queueing above the engine cap from the cost of increasing the cap. At 40, DFlash 2 raised guarded throughput 25% over `no-draft`. With DFlash 2, the guard cost 4.5% at 40. The output check found 2,047 banned letters in 232 of 384 answers with the guard off and zero across 384 with it on.
- External direct requests with DFlash 2, GBNF, reasoning off and 160 output tokens compared table placement and suffix lookup. Two waves of 32 gave 2,007 / 2,143 tokens/s in RAM and 2,004 / 2,135 using direct reads. The RAM run with suffix lookup at its default gave 2,019 / 2,165. These are short, repeated prompts. They establish no latency advantage for either setting.
- The 32,768-token context matches the dedicated vLLM text profiles. With `stress40`, 40 clients submitted distinct synthetic prompts of 32,230–32,231 tokens together, with up to 32 tokens of output. All 40 succeeded. End-to-end times ranged from 1.16 to 41.85 s. In `combined`, 40 simultaneous requests with 32,246–32,247 input and 500 output tokens each succeeded in 4.01–59.26 s. The client counts do not imply simultaneous GPU execution. The engine reported at most three running in the latter two-second samples.
- Whole-card samples every 0.5 s peaked at 28,952 MiB in `stress40` and 28,430 MiB in `combined`. The lowest sampled free values were 3,152 and 3,674 MiB. Container memory peaks were 39.3 and 40.6 GiB. The combined run reported no CPU throttling in the container. At the end of the run `/dev/shm` showed zero used with Docker's default size. The profile keeps the dedicated vLLM container’s CPU and RAM allowances and omits its shared-memory override. Shorter peaks between GPU samples are possible.

### Pack and launch

- The CPU inspection of the pinned pack matched the 64 KiB header and three tokenizer section hashes (B1). The Basalt engine reads its own tokenizer. The planner needs neither masks nor marker IDs here.
- On 2026-12-12 a separate range downloader staged the pack and the product checked the cached file against the [model record](../../src/polyagent_inference/models/data/qwen4-35b-a3b.json).
- On 2026-12-14 the product command `pai fetch qwen4-rtx5090-basalt-chat` ran with an empty models directory and no `HF_TOKEN`. The full transfer and verification took 52 min 31 s. The file was 34,384,266,513 bytes and matched the pinned SHA-256.
- The local `0.7.3-r1` build used a digest-pinned Python base. The measured build ran `docker build` in a directory containing the Dockerfile and the archive. The [public example](../../REFERENCE.md#basalt-on-one-rtx-5090) uses `--file` to select the Dockerfile from the checkout. The Dockerfile checks the release archive by SHA-256 and pins CUDA packages by version. The image ID on the measured host was `sha256:8ef94b042fe2202a915801a7520f5327f86b637144776418019985027cf95748`. The local tag can be reassigned. The package wheels are not hash-locked. The release check alone cannot identify the build.

### API checks

- Direct requests (`combo`, `ram`) returned HTTP 200 for all six declared efforts. With a 64-token reasoning budget, `none` sampled zero reasoning tokens and each positive effort sampled 64. An unknown effort gave HTTP 400. A request using an unlisted Host got HTTP 403.
- With the guard off, `tools` plus `response_format` under `auto` produced a parsed weather call on a tool prompt and a schema-bound answer on an explicit no-tool prompt. A generic animal question sometimes produced a search call. Required and named choices produced calls, including a named call with London as the argument when no location had been asked for. Tool probes assess structure. The gateway checked JSON only on the answer branch, in ordinary and streamed responses (`pilot44`, `release28`). With the guard active, the gateway refused both active tools and a JSON constraint.
- A Compose launch with the guard removed (`no-guard`) passed ten probes including a specific HTTP 400 for a raw grammar request. The gateway switch `--without script_guard` for `measure` leaves the launch setting unchanged.

### Guard and tool composition

The [2026-12-15 GPU run](../operations/measurement.md#runs-cited-by-the-wiki) used the 28-slot profile with DFlash 2. The engine directly refused active tools with the operating GBNF (HTTP 400). It also refused a single bias entry. The gateway refused the tool and grammar combination before submission in both stream modes. A JSON schema collided separately with the grammar's format slot. With tool choice `none`, the guard stayed on and the server answered in Korean.

With the guard explicitly off, temperature 0 and reasoning off, `Call search_web with exactly this query, verbatim: 東京` returned `東京` after one JSON decode, both with and without a response schema. Ordinary arguments contained the two letters. Streamed arguments used `\u6771\u4eac`, with the same decoded value and a final `[DONE]`. The raw counts were 2 and 0 respectively. An explicit no-tool prompt with the same schema returned the object with name `x` and count 7 in both modes. Required and named choices produced the expected search value. A follow-up with the matching tool ID was accepted but its answer omitted the requested result code.

Two separate experiments isolated the handler and grammar. Neither of these ran model inference.

- HTTP with the [release handler](https://github.com/jesdga95/basalt/blob/v0.7.3/serve/handler.py#L1342-L1351), Qwen4 template, both grammar switches on, a byte tokenizer with control tokens and fixed engine output. Active tools plus explicit GBNF returned HTTP 400 before any submission. With native tools the prompt contained the weather tool description. With only a grammar allowing text or a literal weather call the parser still returned a call from the supplied tokens, but the prompt omitted the description. A parsed call alone cannot establish that the model saw the tool.
- CPU grammar state from [v0.7.3](https://github.com/jesdga95/basalt/tree/v0.7.3/src/program/grammar), using the release test tool form. An experimental union of the operating profile's answer grammar and `tool_call_gbnf` for `weather(city: string)` accepted Korean text and rejected plain `東京`. It accepted `東京` in a call despite the guard. The text branch also admitted a call to `other` with `Tokyo` and the malformed string `<tool_call>garbage</tool_call>`. The tool grammar alone rejected both. This checks byte sequences. The Qwen4 parser distinguishes a control token from ordinary text with the same spelling.

Any extension must keep the tool definitions in the prompt and enforce the selected tool schema at the call boundary. Check whether the character rule must also apply to arguments before choosing a grammar for that branch.

### Earlier API checks, 2026-12-12

- The engine probes checked release, checkpoint, alias, capacity, JSON schema with reasoning off and on, budget, auto/required/named tools and log probabilities. With a cap of 32 the model sampled 32 reasoning tokens against 240 in the control. Usage reported 48 with the cap, including 16 server-added tokens (B7).
- Through the gateway, system and developer prompts returned their requested numbers. Tool history returned the supplied temperature, 27 °C. Text and tool streams ended with a finish reason, usage and `[DONE]`. Streamed arguments parsed with city Seoul. After a client closed early the gateway logged a broken pipe and served the next request. A synthetic error event followed by `[DONE]` yielded only the error in the gateway test.
- The gateway refused multiple choices, `parallel_tool_calls: false`, tools with a schema on that earlier adapter, invalid reasoning effort and nonempty bias with HTTP 400. The tool probes check form. They cannot establish the meaning of every argument.
- A direct GBNF trial used the two-token letters `ヅ` and `丂` and three-token `ㄱ`. The four unconstrained requests in an eight-request batch each copied both banned letters. Each constrained request retained the jamo and neither banned letter. In another test eleven banned letters remained in reasoning and none appeared in the constrained answer. Some adversarial prompts hit the length limit. This evidence covers these inputs only.

### Earlier comparison, 2026-12-12

On the 48-slot configurations, one-second whole-GPU samples reached 25,560 MiB for `clean`, 28,014 MiB for `base` with concurrent diagnostics, 27,428 MiB with DFlash 2, 26,304 MiB with MTP, 26,156 MiB with INT8 and 25,852 MiB for the guard run. The first warm-up wave had median first-token times of 3.89 s in `clean`, 3.91 s in `base`, 3.92 s in `int8`, 3.90 s in `off`, 2.80 s for MTP, 1.40 s for DFlash 2 and 0.54 s for vLLM. The guard-on repeat in the same launch as `off` had a 1.16 s median.

`measure --concurrency 1,16,32,48 --requests 48 --max-tokens 512 --slo-ttft-p99 1 --slo-tpot-p99 0.05` used the bundled Korean prompts after a warm-up wave of 48. The table gives output tokens/s in concurrency order. The best qualifying level must meet both p99 bounds. The guard was off unless specified. Each row is a single sweep.

| Run | 1 | 16 | 32 | 48 | Best qualifying concurrency | p99 first token / per output token at 48 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| vLLM `control` | 208 | 1487 | 2055 | 3081 | 48 | 248 / 14.5 |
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

Quality of tool selection and arguments on a representative workload remains unmeasured. The earlier `mtp7` and `single` variant files have no recorded throughput sweep. The one-slot API checks do not supply those measurements. No run establishes safe GPU sharing or a bound for mixed long and short traffic.

## Sources

- [Engine facts B1–B9](../../ARCHITECTURE.md#13-engine-facts), [Qwen4 guide](https://github.com/jesdga95/basalt/blob/v0.7.3/docs/models/qwen4-35b-a3b.md), [sampling and grammar](https://github.com/jesdga95/basalt/blob/v0.7.3/docs/configuration/sampling.md) and [pack format](https://github.com/jesdga95/basalt/blob/v0.7.3/tools/model_file.py).
- [Product probes](../../src/polyagent_inference/engines/basalt/probes.py), [measurement method and run inventory](../operations/measurement.md).
