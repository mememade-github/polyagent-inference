# Measurement and evaluation method

Run [the service commands](../../REFERENCE.md#service-commands) through the gateway. Establish the operating point, check prefix reuse and the worst stall, then compare techniques at the intended load. Keep inputs and settings fixed and use `--without TECHNIQUE` for the control. See [the measurement design](../../ARCHITECTURE.md) section 12.

## Reading a measurement

- Use `measure` for closed-loop streaming load and `evaluate` for multiple-choice accuracy. Both read one text answer per request. Omit `tools` and `tool_choice` from `--extra` and keep `n` at 1. Exercise [tools](../api/chat-completions.md#tool-choices-honoured) with a separate client.
- Count success only after a choice finishes. A stream must also end with `[DONE]`. Usage alone survived an interrupted stream in round 16. Removing the dedicated vLLM container during a retest caused `engine_stream_ended_early` without `[DONE]` and three failures in eight concurrent-load requests at level 4.
- For latency use `--slo-ttft-p99 1 --slo-tpot-p99 0.05` (seconds). Inspect the separate `warmup` wave for restart latency. One wave at the highest level covered the [slow first wave](../engines/vllm.md) in round 9. Use `--no-warmup` to include it in the measured levels.
- Keep the request count per level fixed. Each level starts by sending one request per concurrent client. At 16 of 128, this burst alone can set p95 and p99. Nearest-rank p99 over 100–128 requests is the second largest value. The last requests drain without replacement. At 48 clients throughput was about 2,750 output tokens/s over 192 requests and 2,975 over 256.
- Use `measure --image` for fresh images within [admission limits](vision-profile.md). Before the limit, at eight clients and the pixel cap, a repeated image hit the cache 99.8% of the time. First-token p99 was 0.89 s against 4.05 s with new images (round 12).
- Compare the same 500 KMMLU questions at temperature 0 with the exact paired McNemar test. Keep questions outside the repository (CC-BY-ND-4.0). The [vLLM build](../engines/vllm.md) refused batch-invariant mode. Repeat the control before interpreting small changes. Identical settings gave 0.554 and 0.574 with 84 changed answers in round 4, 0.722 and 0.732 at budget 256 in round 5 (p = 0.59), and 0.744 and 0.726 on the dedicated profile in round 6 (p = 0.243).

## Runs cited by the wiki

GPU comparisons use Qwen4-35B-A3B on one RTX 5090. Local checks use no model inference. Dates are in December 2026. A base revision with changes identifies a development build. Use the linked settings and scope when comparing against a current deployment.

### vLLM capacity and controls

The numbered runs identify controls for [engine facts](../../ARCHITECTURE.md#13-engine-facts) and the topic pages. The adopted [vLLM](../engines/vllm.md) build is `0.35.0rc1.dev499+gf07ca0633`.

| Decision | Day and source | Method and limits |
|---|---|---|
| Build, precision, reasoning and drafting | 9, development trees before `a8524a1`, then `a8524a1` | Early build and backend comparisons and round 4 included direct clients. Round 5 used product commands with the earlier guard. Round 6 used the bundled profiles of that revision. |
| Native tools and tool-flag A/B | 9–10, tool support after `2f30aff`, flags off at `0d65a7b` | Round 8 compared direct and gateway requests. Round 8b repeated gateway checks including history. For the shared profile compare three `measure` runs per launch with and without flags. |
| [Text capacity](memory-and-concurrency.md) and [checkpoint](../models/qwen4-35b-a3b.md) | 10, after `038d2ff`, cached verification at `4e6b268` | Round 9 used `fetch`, per-request timing with `Load.send`, then warmed sweeps before and after adjusting dedicated parallelism. Round 10 compared direct text and image requests with and without language-only mode. |
| [Guard leakage and cost](../techniques/script-guard.md) | 10, plugin control `038d2ff`, tail rule on that base and on `4e6b268` | Round 11 compared the plugins at dedicated 32 and MTP 8, with direct byte probes, gateway load and a separate offline vocabulary walk. Round 13 tested 16/48/12 sequences, two warmed 512-token sweeps per launch against round 9. |
| [Vision and overload](vision-profile.md) | 10, image development tree, then variants on `a45b225` and `783b1ca` | Round 12 compared cached and unique images and direct token counts. Round 14 mixed text and images without admission control. Round 15 ran text at 32 with capped images, open and closed loop, at image limits 1, 2 and 1000, sampling queue and memory every 5 s. |
| [Chat and stream completion](../api/chat-completions.md#what-the-gateway-accepts-today) | 10–11, round 16 on `4bab547`, interruption retest tree `5953735437e7` | Direct versus gateway JSON and role handling, container removal during streaming and concurrent `measure`. Vision admission during and after streaming used `1ae5b5e` with chat blob `3c10d5893eea`. |

### Engine choice and request guarantees

| Decision | Day and source | Method and limits |
|---|---|---|
| [Store and volume safety](launch.md#results) | 10 and 14, variants on `4e6b268`, `aadcd8b`, `d16a3ff` and tree `07eda2e7a6a5` | Local volume with invalid paths and symlinks. Fresh-home Basalt `up --check-in-network`, then a vLLM plan or caller write to the default models directory. |
| [Basalt v0.7.3 text trials](../engines/basalt.md) | 12, vLLM `d944578`, Basalt source trees `78647aa8372c`, `1baef10deaed`, `5b0d2ebce474`, `4a5e7004c95c` | Single-slot direct controls and profile variants. Use the isolated throughput repeat and accuracy after concurrent diagnostics ended. |
| [Basalt slot cap](../engines/basalt.md#short-requests-after-a-long-batch) | 14, variants after `6a4c219`, 40 slots at `d665844`, 28 at `1f673cf` | Sweep with and without drafting and guard. Follow one long batch with two short sweeps at each cap. Separate guard-free Compose launch. Local policy comparison used the planner without engine transport. |
| [vLLM mask and MTP](../techniques/script-guard.md#what-a-zero-count-means-for-tools) | 14–15, `d665844`, then launch tree `60cf5cb7fc2d` with gateway `6b7658ebedb5` | Dedicated text from a new derived-file directory, then MTP with paired copy requests. |
| [Dedicated workloads](../engines/magnitude.md#matched-dedicated-text-workloads) | 15, development build on `72fa22b`, gateway trees `96e3e5cf0bd8` and `f93c8652051d` | Matched `measure` and `evaluate` on Magnitude 0.3.33, Basalt v0.7.3 and vLLM. Separate restart, overload, disconnect and guarded-load controls. |
| [Basalt grammar composition](../engines/basalt.md#guard-and-tool-composition) | 15, tree `6b7658ebedb5` locally, `60cf5cb7fc2d` on GPU | Release handler with mock engine and byte-wise grammar state on CPU. Separately, direct and gateway HTTP on the 28-slot profile with image `0.7.3-r1`. |
| [Strict arguments and value limits](../api/chat-completions.md#enforcement-observed) | 15, `11c1416`, gateway trees `b1405439041e`, `ab9eb1d13d24`, `c06b7fac73df` | Paired direct and gateway calls on vLLM dedicated text, MTP and Basalt, including Basalt with `--no-grammar`. For value constraints vary only `strict` at temperature 0 with thinking off. Compare truncation in both modes. |
| [Guarded serial calls](../api/chat-completions.md#guarded-serial-calls) | 16, Runtime `d711312bda`, gateway development builds before mandatory indices | Six profiles in succession without co-tenants. Dedicated text used the combined grammar change on `5945cd8`, vision used `0d977aa`, and MTP and shared text used subsequent completion checks. A test transport relayed chat bodies and SSE. Compare plan and report with 1,024 agent tokens, 512 local, job-specific subsets and a separate 16-function stress request. Vision used 128×128 red and blue frames. Synthetic approval and read, no production proxy or tool backend. |
| [Native calls](../api/chat-completions.md#strict-function-arguments) | 16, source tree `c96b88afb831` | With auto, temperature 0 and 1,024 tokens, all three dedicated text engines returned a weather call with ID and Seoul argument in regular and streaming HTTP. Disable the guard on the grammar profiles for this native test. Basalt also used JSON object output. No tool executed. |
| [Truncated strict calls](../api/chat-completions.md#enforcement-observed) | 16, source tree `0569c02e5397` | Basalt 28 slots, strict document function at temperature 0. Both modes returned one call at 1,024 tokens and none at three. Both used a synthetic result with `none` to answer. No Runtime or tool backend. |
