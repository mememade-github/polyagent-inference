# Measurement and evaluation method

Speed is measured with `measure`, a closed-loop streaming load over a concurrency sweep against a latency bound; accuracy with `evaluate`, multiple-choice questions from the operator's own file, compared run against run with the exact McNemar test. On the adopted vLLM build, repeated accuracy runs moved by 0.010 to 0.020, none of them significant. This page also lists the server runs the wiki cites.

## Premises

- Commands: REFERENCE.md, service commands; method and order of measurement: ARCHITECTURE.md section 12.
- Accuracy set: 500 KMMLU questions, temperature 0, kept outside the repository (CC-BY-ND-4.0: name and scores only).
- Latency bound used for every recorded operating point: first-token p99 1 s, 50 ms per output token (`--slo-ttft-p99 1 --slo-tpot-p99 0.05`).
- A technique is judged against a control run with `--without TECHNIQUE` on the same inputs.

## Runs cited by the wiki

On 2026-12-09 unless the row gives another date. The result files are session scratch outside the repository; none is tracked.

| Run | Tree | How |
|---|---|---|
| Earlier runs (development build, build comparison, MoE backends, CPU offload, shared card with `parallel` 8) | uncommitted trees before `c244e12` and between `c244e12` and `a8524a1` | the product's commands, partly with scripts outside the repository |
| Round 4 | uncommitted tree between `c244e12` and `a8524a1` | scripts outside the repository, partly calling the engine directly |
| Round 5 | uncommitted tree before `a8524a1` (earlier `allow` tail rule) | the product's commands |
| Round 6 | `a8524a1`, up to comments | the product's commands |
| Round 7b | the tree before the last declaration changes in `engines/sglang/v1_0_0.py` | the product's `plan`, `up`, `probe`, `serve`, `measure`, and a client script for gateway checks |
| Round 7c | `0d65a7b` (identical under `src/`) | `plan`, `up`, `probe` and the gateway checks; no `measure` |
| llama.cpp runs | uncommitted trees before `c244e12`, development host, CPU | the product's `probe` and gateway requests |
| Round 8 | the tool-calling tree after `2f30aff` before the audit fixes, in three successive server copies, each checked against the working tree by file checksums. The dedicated profile ran on the first copy, which differed from the last in four files: `api/chat.py` (a comment), `engines/llamacpp/b13043.py` (a comment), the vLLM release module and `engines/sglang/v1_0_0.py` (each the tool-call evidence, `doc` instead of `probe`, and comments). The MTP, shared and SGLang profiles ran on the second copy, which differed from the last in `engines/sglang/v1_0_0.py` only. `plan` of every profile was repeated on the last copy | the product's `plan`, `up`, `probe`, `serve`, `measure`, and a client script for gateway checks (tool requests, the 24-prompt arms); a grammar with tools sent to the engine directly, because the product never sends that pair |
| Round 8, llama.cpp | the same trees, development host, CPU (`example-chat`); the gateway requests and `probe` repeated on the last copy | the product's `up`, `probe`, `serve` and gateway requests; a grammar with tools sent to the engine directly |
| Tool-flag A/B, 2026-12-10 | `qwen4-rtx5090-chat` without tool calling: the round-7c tree (`0d65a7b`, identical under `src/`); with it: the last round-8 copy | the product's `plan`, `up`, `serve` and `measure`, one launch per tree, three `measure` runs each |
| Round 8b, 2026-12-10 | the tool-calling tree after the audit fixes (the working tree; the server copy matched it in every source file by checksum) | the product's `plan`, `up`, `probe`, `serve` and a client script for gateway checks (echo loops, `strict`, `tool_choice: "none"`, and on the dedicated profile the round-8 checks again); one request sent to SGLang directly (a named function with `response_format`); no `measure` |
| Round 8b, llama.cpp | the same tree, development host, CPU | the product's `up`, `serve` and gateway requests (echo loops) |
| Round 9, 2026-12-10 | the `fetch` and warm-up tree (the working tree after `038d2ff`; the server copy matched it by checksum of every file under `src/` and `plugins/`). The `fetch` from nothing and step 1 ran before the warm-up code was added; the sweeps ran on the final code before the dedicated profiles' `parallel` changed (the shared profile's did not); a second `fetch` and the two changed profiles as bundled ran on the final tree | `fetch`; step 1: the product's `up`, `serve` and a client script that sends each request through the product's `Load.send` and summarises each step with its `level_report`, adding each request's start and first-token time; step 3: the product's `plan`, `up`, `probe`, `serve` and `measure` |
| Round 9, local | the same tree, development host; the `fetch` checks repeated on the tree after its audit fixes | `fetch` of `example-sglang-chat`'s checkpoint (interrupted, rerun, corrupted files, the hub unreachable); `measure` with its warm-up against `example-chat` on llama.cpp (CPU) |
| Round 11, 2026-12-10 | the tail-rule tree: an uncommitted worktree on base `038d2ff`, before its rebase onto `4e6b268`; the plugin files in each engine container matched it by sha256. The old side ran the same tree with the plugin of `038d2ff` (its files byte-identical to that commit). The three Qwen4 profiles as they were at `038d2ff` (`qwen4-rtx5090-dedicated-chat` with 32 sequences, `qwen4-rtx5090-dedicated-mtp-chat` with 8; the bundled ones now have 48 and 12) with the new plugin; the dedicated and MTP profiles with the old one | the product's `plan`, `up`, `probe`, `serve` and `measure` (three runs, the first as warm-up); a client script for the leak and Korean runs through the gateway, and for the forced byte path under MTP and the special-token runs sent to the engine directly; vLLM's own detokenizer run offline with the engine's tokenizer |
| Round 11, local | the same change rebased onto `4e6b268`, development host | a walk over the Qwen4 and Qwen2.5 vocabularies with the product's derived files and the plugin's tail table, outside the repository |
| Round 13, 2026-12-10 | the tail-rule tree on `4e6b268` as staged after its audit; the server copy matched it by sha256 of every file under `src/` and `plugins/`, and so did the package in the gateway's helper and the plugin in each engine container. The three bundled Qwen4 profiles (16, 48 and 12 sequences) | the product's `plan`, `up`, `probe`, `serve` and `measure` (round 9's options: `--max-tokens 512`, the latency bound, two runs per launch, each with its warm-up wave); round 11's client script for the leak run through the gateway and the forced byte path sent to the engine, and one for the byte path with `n` 2; the plugin's tests inside the engine image |
| Launch-audit fixes, local, 2026-12-10 | the uncommitted launch-audit fixes on `4e6b268`, development host, CPU | the product's `fetch`, `plan`, `up` (named volume; loopback with port 8080 already allocated; a scratch Docker network) and `down` with a copy of `example-chat` under another name and a model file under `--model-data-dir`; `up` with a model file whose repository ends in a slash, before and after the repository check; `fetch` of Qwen4-35B-A3B with an empty kept listing and the hub unreachable |

## Options

| Option | Status | Basis |
|---|---|---|
| The product's own `measure` and `evaluate`, through the gateway | adopted | the figures then rest on a named tree |
| KMMLU subset of 500 questions at temperature 0, paired McNemar | adopted | a paired test separates a real change from repeat noise |
| Order: operating point, prefix reuse, worst stall, then speculative decoding and precision at the real concurrency | adopted | ARCHITECTURE.md section 12 |
| Korean free-text quality | not tried | no evaluation set exists in the project; would need one with a scoring rule |
| Other Korean benchmarks | not tried | a question file in the `evaluate` format and a licence that allows the use |
| External load tools | not tried | the product's `measure` covers the sweep and reports the gateway's check totals |
| One warm-up wave at the highest level before the levels, reported apart as `warmup` (default; `--no-warmup`) | adopted | the slow start is the first wave after a launch, once per launch (results); one wave at the highest level was enough in every round-9 run, and keeping it in the document shows what a restarted service's first callers meet |
| A warm-up before each level | tried, not adopted | after one wave at the highest level, no later level showed a slow first wave (step 1), so per-level waves would add time and no change |

Batch-invariant mode, which would remove repeat noise: [../engines/vllm.md](../engines/vllm.md).

## Results

- Repeat noise: two identical temperature-0 runs gave 0.554 and 0.574, with 84 of 500 letters changed (round 4); a repeat at budget 256 gave 0.722 and 0.732, McNemar p 0.59 (round 5); the dedicated profile gave 0.744 and 0.726, p 0.243 (round 6). ARCHITECTURE.md section 12 treats single-run differences below about 0.03 as noise.
- `measure` p99 is nearest rank: over 100 to 128 requests it is the second-largest value, so one slow first token does not move it; two do.
- Operating points of the bundled profiles: [memory-and-concurrency.md](memory-and-concurrency.md).
- The slow start after a launch (round 9, step 1; five launches, per-request first-token times from the client script):

  | Launch, order of steps | First wave after the launch | Same level later |
  |---|---|---|
  | shared: 16, 16, 16, 8, 1, 4, 16 (bundled prompts) | the first 16 requests 453 to 474 ms, then 66 to 79 ms | first wave 111 to 140 ms; 8, 1, 4 and the bundled 16 not slow |
  | shared: 1, 4, 8, 16, 16, 8 | request 1: 210 ms (then 47 to 56); at 4 the first four 316 to 319 ms | 8 and 16 not slow |
  | shared: 16, 16 (bundled prompts), 16 | 473 to 483 ms | 111 to 133 ms |
  | MTP: 8, 8, 8, 1, 4 | 897 to 900 ms | 105 to 113 ms |
  | dedicated: 32, 32, 16, 8, 32 | 464 to 576 ms | 104 to 219 ms |

  The cost falls on the first wave only, once per launch, with prompts the engine had not seen as with the bundled ones (prefix caching does not explain it), and is larger with MTP. At the same moments each launch's log showed JIT compilation of Triton kernels during inference (four in the shared and dedicated launches, six in the MTP one; D26 lists every round-9 launch), and nothing like it afterwards; the two `_ple_conv` kernels compiled at the first batch of several requests, which is why the ascending launch paid at 1 and again at 4. That the compilation is the cause is as far as the log's timing shows. After a launch with `probe` first, the MTP profile's warm-up wave was not slow; the probes had already compiled two of the kernels, and the log showed none of the others, which is not explained.

## Open questions

- The gateway's own cost per token against the engine called directly: the harness supports it (`measure --url` at the engine), no figure is recorded.

## Sources

- ARCHITECTURE.md section 12; `src/polyagent_inference/measure/figures.py`; the runs above.
