# Magnitude 0.3.33 on Qwen4

The [dedicated text profile](../../REFERENCE.md#magnitude-on-one-rtx-5090) uses the native inference server (ICN). Choose it for the split GGUF and low observed container memory use. Use [vLLM](vllm.md) for native strict functions with path constraints, or compare [Basalt](basalt.md#choosing-between-dedicated-text-profiles) for high text throughput.

## Premises

- One RTX 5090, 8 CPUs and a 64 GiB container limit. The [profile](../../src/polyagent_inference/profiles/examples/qwen4-rtx5090-magnitude-chat.json) pins the image digest. Require native build `0.1.0+src.b3115d1b4c6010ab18325bbb` and exactly one local model `local:qwen4-35b-a3b-nvfp4:fd999b59d985`, fixed context 32,768 and no drafter.
- The [model record](../../src/polyagent_inference/models/data/qwen4-35b-a3b.json) pins the two NVFP4 files and hashes. Shard 0 has 1,293 tensors, including 120 type-40 tensors, and a 248,320-entry vocabulary. Shard 1 holds `per_layer_token_embd.weight`. A whole-file GPU fit check would misrepresent placement. The planner reports fit as unverified.
- [Runs and source tree](../operations/measurement.md#runs-cited-by-the-wiki). The [scheduler](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/scheduler/src/policy.rs#L15-L19) plans one conversation at full depth. `parallel: 1` records this planning assumption. The HTTP admission ceiling is 16. Short requests can overlap.

## Options

| Option | Status | Basis |
|---|---|---|
| Direct ICN in the pinned image, isolated network, ephemeral `/data` | adopted | Authenticated discovery and generation survived restart. Allow for a fresh load and compilation. |
| Read-only mounts for the selected files | adopted | Digest checks protect every start. Two storage measurements cannot take a write lock. Disk-tier performance remains unknown. |
| Whole-output GBNF with reasoning off | adopted | [Letter guard](../techniques/script-guard.md) retained the permitted jamo. |
| Native non-strict functions with parallel calls on or off | adopted | [Tool choices](../api/chat-completions.md#tool-choices-honoured) verified through JSON and streaming responses. |
| [Guarded serial calls](../api/chat-completions.md#guarded-serial-calls) | adopted | The gateway compiles the permitted branches into one grammar. |
| Native strict functions | tried, not adopted | A forced call violated a path pattern even with `strict: true`. |
| JSON object | adopted | When asked for an array the control returned an array and the constrained answer an object. |
| Hard JSON Schema, caller bias and log probabilities | tried, not adopted | Schema enforcement is best effort. Positive bias failed. The completion omitted requested log probabilities. |

## Image input

Select the [Magnitude vision profile](../../REFERENCE.md#magnitude-on-one-rtx-5090). The two NVFP4 shards alone returned HTTP 400 for a PNG directly on ICN. The [pinned projector](https://huggingface.co/magnitudedev/Qwen4-35B-A3B-GGUF/blob/6205f4e2717c518d64219e7e67013b1553b12290/mmproj-BF16.gguf) enabled image input with the same model ID. Run the image probes after identification. The text profile excludes the projector even when it is cached.

The processor cap is 4,194,304 pixels. In the [single-card run](../operations/measurement.md#engine-choice-and-request-guarantees), 2048×2048, 2049×2048 and 4096×4096 PNGs each added 4,098 prompt tokens. Decoding happens before scaling. ICN rejected an 8192×8192 PNG for exceeding decoder capacity.

### Vision memory and mixed traffic

Size for the [client workload](../operations/measurement.md#engine-choice-and-request-guarantees) and allow for startup. Sampled GPU use on the whole RTX 5090 reached 26,165 MiB on Magnitude after the probes, before the first client workload. The order of Basalt and Magnitude changed between workloads.

| Dedicated vision profile, 32,768 context | Profile `parallel` | Peak MiB, 35 requests | Peak MiB, five short requests |
|---|---:|---:|---:|
| vLLM | 40 | 30,836 | 30,836 |
| Basalt v0.7.3 | 28 | 26,196 | 25,088 |
| Magnitude 0.3.33 | 1 | 25,560 | 25,106 |

Do not serialize all text behind an image based on Magnitude's `parallel` setting alone. In two warm trials four concurrent short answers each reached the client before the image answer. First content took 69–74 ms for those eight text requests and 58–80 ms for eight text-only controls. The two image streams finished in 1.28–1.37 s. Recheck with longer prompts and the intended arrival rate before setting a latency target.

## Results

### Startup and request boundaries

`fetch` resumed the last 442,368 bytes and verified both files. Docker runs with missing or corrupt shards failed before serving. A corrupt volume replacement invalidated the previous marker. Small volume and Compose controls used test files. Full generation used a host bind mount.

`up --check-in-network` took 18 s to identify the native build and model. The first Korean completion then took 171.5 s. After `docker restart` and a fresh identification it took 176.8 s. Both finished with `stop`. Allow time for measurement, compilation and loading before sending live traffic. ICN reported 20,719,235,472 model bytes on the GPU and 774,553,600 in system memory. Two storage cost probes could not create `.lock` beside the read-only shards. ICN also logged failed catalog lookups on the isolated network. Neither blocked local generation.

Missing and incorrect tokens returned 401 on model listings, chat, hardware, local models and instances. `/health` was public on the private network. `/` and `/rpc` returned 404. The image identifies the packaged distribution. The health check identifies the native ICN build inside it. The web application is outside this launch. The deployed token did not appear in `plan`, `render`, `probe`, startup output or the sampled engine and gateway logs. A search of `/data` and `/tmp` after generation found no literal prompt marker, Korean instruction fragment or Korean answer fragment. This plaintext check cannot exclude encoded data or prove non-retention. Keep the engine isolated even with authentication.

`probe` verified build, primary path, context, drafter setting, reasoning, grammar, JSON object and tool choices. For `ヅㄱ丂` the unguarded answer contained two banned letters and the guarded one zero, retaining `ㄱ`. No token in the primary shard’s decoded vocabulary contains any of the three full UTF-8 sequences (`e38385`, `e384b1` and `e4b882`). This establishes that the copies crossed token boundaries. The native API did not report the sampled token IDs. A permitted Hangul word survived.

Keep reasoning off when using a custom grammar. [ICN selects pure content](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/chat/src/templates.rs#L379-L396) for a raw grammar. At high effort the copy request's reasoning field fell from 254 characters to zero. [Requiring a thinking block](../operations/measurement.md#engine-choice-and-request-guarantees) put its tags in the answer and could exhaust the token budget. Bounding the block at 1,024 characters still left the reasoning field empty on all 12 replays. Even after extracting the answer and trimming whitespace, two of six lookup codes were wrong. At 256 output tokens and temperature 0 with the plain guard, high effort copied the lookup label and the document containing instructions in three trials each. With effort off, neither matched in any trial. The reasoning field stayed empty in both conditions. At the profile temperature and 1,024 tokens, high effort with the profile grammar copied the lookup three times and the document once in four trials each. Do not infer separate reasoning from an accurate answer or tags in its text.

### Reusing reasoning

Do not rely on a second guarded call to continue an answer. In a native ICN probe with placeholder reasoning and an answer prefix, the template closed the last assistant turn and opened another. Chat Completions returned the whole test value with or without `continue_final_message: true`. In [16 synthetic replays](../operations/measurement.md#engine-choice-and-request-guarantees), nine unguarded high-effort answers matched the requested string. All 16 second prompts retained the history and the full first reasoning. Guarded generation produced no banned letters but lost one match and gained none. A separate gateway comparison on the same inputs improved from six to eleven matches with a formatting reminder but still lost a label prefix and whitespace. For [exact copies](../api/chat-completions.md#exact-copies), select the authorized value directly.

### Tool and concurrency limits

Active tools with grammar or JSON output returned native HTTP 400. A named or required call emitted `/wrong/FAIL.ini` despite the strict path pattern. The gateway rejects native strict calls even with the guard off. For [guarded serial calls](../api/chat-completions.md#guarded-serial-calls), keep the guard on.

The template endpoint placed leading developer text in the system block and projected mid-conversation instructions into user messages. The gateway reports the leading conversion and rejects later instructions. On the restarted engine regular and streamed Korean replies contained `푸른 하늘`. Both paths handled tool results, explicit `none` and serial calls. With the same two-city prompt, serial mode produced one call and its parallel control two.

When 16 native streams were outstanding, the next native request returned 503 with `Retry-After: 1`. The gateway returned 502 `engine_failure` without that hint. Bound client concurrency and back off on transient failures. After those streams closed, 16 new short native requests returned 200. A single early close on each route was followed by a successful request. The gateway maps both saturation and other upstream failures to 502, so clients cannot reliably distinguish them by status.

A separate gateway saturation test read data from all 16 active SSE responses and verified overload on both routes. After one stream closed, an immediate replacement received 502. A retry succeeded 189 ms after closure and both routes again reported saturation. After all 16 closed, the gateway admitted another 16 simultaneous streams. Once those closed, ordinary requests on both routes returned 200. The observed recovery time is a single trial.

### Matched dedicated text workloads

On one card in succession, `measure --concurrency 1,4,8,16 --requests 24 --max-tokens 128 --without script_guard` used the bundled text prompts through each gateway, temperature 0 and `reasoning_effort=none`. All profiles had 32,768 context. Each cell below lists the four levels in order. The runs used different checkpoint formats and native optimizations, including DFlash 2 on Basalt. They compare complete profiles.

| Profile | Output tokens/s | First token p99, ms | Time per output token p99, ms |
|---|---|---|---|
| vLLM dedicated text | 206 / 593 / 902 / 1,218 | 51 / 75 / 86 / 139 | 4.7 / 6.1 / 7.5 / 9.7 |
| Basalt | 341 / 785 / 1,064 / 1,298 | 65 / 82 / 137 / 317 | 3.6 / 6.3 / 13.9 / 26.5 |
| Magnitude | 222 / 450 / 654 / 875 | 46 / 97 / 151 / 182 | 4.2 / 9.5 / 10.4 / 13.7 |

All measured levels met the 1 s / 50 ms bound with no failed streams. The separate Magnitude 16-request warm-up had 1.07 s first-token p99. At 16, 16 of 24 Magnitude answers and 17 of 24 on each other profile reached the token limit. With 24 samples p99 reflects the slowest observation. Recheck longer workloads before promising a service level.

| Profile | GPU used, MiB | Container memory, GiB | Block reads / writes at last sample | KMMLU correct / 500 |
|---|---|---|---|---|
| vLLM dedicated text | 30,886 | 52.92 | 46.1 GB / 40.6 MB | 282 |
| Basalt | 25,460 | 29.26 | 45.3 GB / 2.15 MB | 282 |
| Magnitude | 27,374 | 3.66 | 25.6 GB / 28.7 kB | 268 |

Sampled maxima during load and evaluation use `nvidia-smi` for the whole card and `docker stats` for the engine container. The container figure excludes some cache. Block I/O is cumulative since container start and depends on the host cache. These are observations for capacity planning, insufficient to size a smaller machine.

`evaluate --concurrency 8 --max-tokens 128 --without script_guard` used the same decoding controls. All 500 questions completed for each profile. Two Basalt answers reached the limit and could not be parsed. Only vLLM was correct on 41 paired questions against Magnitude, only Magnitude on 27 (McNemar p=0.114). The comparison does not establish equivalence. Keep the [4,096-token results](basalt.md#operating-point-2026-12-14) separate. Those evaluations used concurrency 16 and a reasoning budget, unlike this 128-token direct-answer comparison. Basalt and vLLM each answered 42 correctly that the other missed.

### Guarded operating points

Use each profile's own operating point for capacity planning. The earlier [vLLM and Basalt sweeps](basalt.md#choosing-between-dedicated-text-profiles) used 192 requests per level, up to 512 tokens and a requested 256-token reasoning budget. The vLLM figure below includes the tail rule. Magnitude uses the same bundled prompts with reasoning off because its custom grammar conflicts with thinking.

| Dedicated profile | Concurrent clients | Output tokens/s |
|---|---:|---:|
| vLLM, round 13 | 48 | 2,722 / 2,734 |
| Basalt, DFlash 2 | 28 | 2,202 / 2,215 |
| Magnitude, no drafter | 16 | 1,053 |

On Magnitude, `measure --concurrency 16 --requests 192 --max-tokens 512` used the bundled settings with one 16-request warm-up. At the admission ceiling, first-token p99 was 166 ms and time per output token p99 was 15.3 ms. No stream failed and no answer contained a banned letter according to the gateway. 59 answers reached the token limit. This single run does not measure sustained capacity beyond 16.

## Sources

- [Image release](https://github.com/magnitudedev/magnitude/releases/tag/%40magnitudedev/cli%400.3.33), [pinned files](https://huggingface.co/magnitudedev/Qwen4-35B-A3B-GGUF/tree/6205f4e2717c518d64219e7e67013b1553b12290/NVFP4) and [native server options](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/service/server/src/main.rs).
- [HTTP admission](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/serving/src/lib.rs#L132-L178), [message projection](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/serving/src/chat.rs#L1197-L1251), [tool conversion](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/serving/src/chat.rs#L1444-L1477), [JSON schema limits](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/serving/src/chat.rs#L1661-L1681) and [grammar selection](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/chat/src/templates.rs#L378-L390).
