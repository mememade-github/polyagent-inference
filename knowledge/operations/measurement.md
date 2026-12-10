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
| Round 10, 2026-12-10 | the server copy used for round 9, before its audit fixes; its commit was not recorded. It gave the product's `up`, `plan` and the engine bodies | the product's `up` of `qwen4-rtx5090-dedicated-chat` and `example-sglang-chat`, then a client script outside the repository sending `logprobs`, `n` and image requests straight to each engine, built from the body the gateway builds for a plain request; the vLLM launch rendered by the product plus `--no-language-model-only`, started by hand; llama.cpp `example-chat` on the server's CPU, started by hand from the rendered launch |
| Round 12, 2026-12-10 | the image input, `logprobs` and `n` change (uncommitted), in successive server copies: the local phase's tree for the vision profile's functional checks and the first sweep; then with `measure --image` sending a new image per request, the vLLM probe list and the comments of this round; the SGLang evidence switch only after its run. At the end the server copy matched the working tree by checksum of every file under `src/` and `plugins/` | the product's `plan`, `render`, `up`, `probe`, `serve` and `measure` (`--image`); a client script outside the repository for the gateway checks, for requests straight to the engine (prompt tokens per image size, `detail`) and for a load with two images per request built on the product's `Load` |
| Round 10, local | the change adding image input, `logprobs` and `n` (uncommitted), development host, CPU | the product's `up`, `probe` and `serve` of `example-chat`, and a client script sending gateway requests |
| Round 14, 2026-12-10 | the image input, `logprobs` and `n` change rebased onto `a45b225` (staged); the server copy matched it by checksum of every file under `src/` and `plugins/` | the product's `render` of every bundled profile (`example-chat` on the development host, its GGUF not being on the server), `plan`, `up`, `probe`, `serve` and `measure` (`--image`); a client script outside the repository on the product's `Load.send`, `level_report` and `GeneratedImages` for the mixed load, and on its `script_count` for 200 guarded image requests. Two launches of the vision profile: the first sent two images per second until its text level ended (the engine core exited, D35), the second bounded each phase to 90 s |
| Round 9, local | the same tree, development host; the `fetch` checks repeated on the tree after its audit fixes | `fetch` of `example-sglang-chat`'s checkpoint (interrupted, rerun, corrupted files, the hub unreachable); `measure` with its warm-up against `example-chat` on llama.cpp (CPU) |
| Round 11, 2026-12-10 | the tail-rule tree: an uncommitted worktree on base `038d2ff`, before its rebase onto `4e6b268`; the plugin files in each engine container matched it by sha256. The old side ran the same tree with the plugin of `038d2ff` (its files byte-identical to that commit). The three Qwen4 profiles as they were at `038d2ff` (`qwen4-rtx5090-dedicated-chat` with 32 sequences, `qwen4-rtx5090-dedicated-mtp-chat` with 8; the bundled ones now have 48 and 12) with the new plugin; the dedicated and MTP profiles with the old one | the product's `plan`, `up`, `probe`, `serve` and `measure` (three runs, the first as warm-up); a client script for the leak and Korean runs through the gateway, and for the forced byte path under MTP and the special-token runs sent to the engine directly; vLLM's own detokenizer run offline with the engine's tokenizer |
| Round 11, local | the same change rebased onto `4e6b268`, development host | a walk over the Qwen4 and Qwen2.5 vocabularies with the product's derived files and the plugin's tail table, outside the repository |
| Round 13, 2026-12-10 | the tail-rule tree on `4e6b268` as staged after its audit; the server copy matched it by sha256 of every file under `src/` and `plugins/`, and so did the package in the gateway's helper and the plugin in each engine container. The three bundled Qwen4 profiles (16, 48 and 12 sequences) | the product's `plan`, `up`, `probe`, `serve` and `measure` (round 9's options: `--max-tokens 512`, the latency bound, two runs per launch, each with its warm-up wave); round 11's client script for the leak run through the gateway and the forced byte path sent to the engine, and one for the byte path with `n` 2; the plugin's tests inside the engine image |
| Launch-audit fixes, local, 2026-12-10 | the uncommitted launch-audit fixes on `4e6b268`, development host, CPU | the product's `fetch`, `plan`, `up` (named volume; loopback with port 8080 already allocated; a scratch Docker network) and `down` with a copy of `example-chat` under another name and a model file under `--model-data-dir`; `up` with a model file whose repository ends in a slash, before and after the repository check; `fetch` of Qwen4-35B-A3B with an empty kept listing and the hub unreachable |
| Round 15, 2026-12-10 | the image input change with the bound on requests with images in flight, rebased onto `783b1ca` (staged); the server copy matched it by checksum of every file under `src/` and `plugins/` | the product's `plan`, `up` (its first create-then-start on a GPU engine), `probe`, `serve` (copies of the vision profile differing only in `in_flight`: 1, 2 and 1000) and `measure --image` within the limit; a client script outside the repository on the product's `Load.send`, `level_report` and `GeneratedImages` for text at 32 beside capped images, open-loop and closed-loop; the engine container's memory, cgroup `memory.stat` and `memory.events`, process memory, the engine's waiting requests and Docker's events, sampled every 5 s |

## Options

| Option | Status | Basis |
|---|---|---|
| The product's own `measure` and `evaluate`, through the gateway | adopted | the figures then rest on a named tree |
| KMMLU subset of 500 questions at temperature 0, paired McNemar | adopted | a paired test separates a real change from repeat noise |
| Order: operating point, prefix reuse, worst stall, then speculative decoding and precision at the real concurrency | adopted | ARCHITECTURE.md section 12 |
| Korean free-text quality | not tried | no evaluation set exists in the project; would need one with a scoring rule |
| Other Korean benchmarks | not tried | a question file in the `evaluate` format and a licence that allows the use |
| External load tools | not tried | the product's `measure` covers the sweep and reports the gateway's check totals |
| One warm-up wave at the highest level before the levels, reported apart as `warmup` (default; `--no-warmup`) | adopted | the slow start is the first wave after a launch, once per launch ([../engines/vllm.md](../engines/vllm.md)); one wave at the highest level was enough in every round-9 run, and keeping it in the document shows what a restarted service's first callers meet |
| `measure --image` with a new image per request | adopted | with one image for every request the vLLM build served each after the first from its image cache (hit rate 99.8 %) and its prefix cache: at the pixel cap and concurrency 8, first-token p99 0.89 s against 4.05 s with new images (round 12, [memory-and-concurrency.md](memory-and-concurrency.md)) |
| More images per request in `measure` | not tried | `--image` sends one; round 12 sent two with a client script on the product's `Load`; an option would need a run that the script's figures cannot give |
| A warm-up before each level | tried, not adopted | after one wave at the highest level, no later level showed a slow first wave (step 1), so per-level waves would add time and no change |

Batch-invariant mode, which would remove repeat noise: [../engines/vllm.md](../engines/vllm.md).

## Results

- Repeat noise: two identical temperature-0 runs gave 0.554 and 0.574, with 84 of 500 letters changed (round 4); a repeat at budget 256 gave 0.722 and 0.732, McNemar p 0.59 (round 5); the dedicated profile gave 0.744 and 0.726, p 0.243 (round 6). ARCHITECTURE.md section 12 treats single-run differences below about 0.03 as noise.
- `measure` p99 is nearest rank: over 100 to 128 requests it is the second-largest value, so one slow first token does not move it; two do.
- Operating points of the bundled profiles: [memory-and-concurrency.md](memory-and-concurrency.md).
- The slow start after a launch (round 9, step 1): [../engines/vllm.md](../engines/vllm.md).
- Even settled, a level's first-token p95 and p99 come from its own start: a closed loop sends its first `concurrency` requests at once, and with 128 requests at 16 they are 12.5 % of the samples (about 120 to 130 ms against a median near 72 ms in the tool-flag A/B, [../engines/vllm.md](../engines/vllm.md)).
- Throughput at a level depends on the requests per level: the level's wall time includes the drain of its last requests, so 48 gave about 2,750 tokens per second over 192 requests and 2,975 over 256.
- Earlier figures (rounds 5, 6 and 8, before the warm-up) were each the first `measure` after a launch and carry its slow first wave in their p95 and p99; they are replaced by the table of [memory-and-concurrency.md](memory-and-concurrency.md).

## Open questions

- The gateway's own cost per token against the engine called directly: the harness supports it (`measure --url` at the engine), no figure is recorded.

## Sources

- ARCHITECTURE.md section 12; `src/polyagent_inference/measure/figures.py`; the runs above.
