# Measurement and evaluation method

Speed is measured with `measure`, a closed-loop streaming load over a concurrency sweep against a latency bound; accuracy with `evaluate`, multiple-choice questions from the operator's own file, compared run against run with the exact McNemar test. On the adopted vLLM build, repeated accuracy runs moved by 0.010 to 0.020, none of them significant. This page also lists the server runs the wiki cites.

## Premises

- Commands: REFERENCE.md, service commands; method and order of measurement: ARCHITECTURE.md section 12.
- Accuracy set: 500 KMMLU questions, temperature 0, kept outside the repository (CC-BY-ND-4.0: name and scores only).
- Latency bound used for every recorded operating point: first-token p99 1 s, 50 ms per output token (`--slo-ttft-p99 1 --slo-tpot-p99 0.05`).
- A technique is judged against a control run with `--without TECHNIQUE` on the same inputs.

## Runs cited by the wiki

All on 2026-12-09. The result files are session scratch outside the repository; none is tracked.

| Run | Tree | How |
|---|---|---|
| Earlier runs (development build, build comparison, MoE backends, CPU offload, shared card with `parallel` 8) | uncommitted trees before `c244e12` and between `c244e12` and `a8524a1` | the product's commands, partly with scripts outside the repository |
| Round 4 | uncommitted tree between `c244e12` and `a8524a1` | scripts outside the repository, partly calling the engine directly |
| Round 5 | uncommitted tree before `a8524a1` (earlier `allow` tail rule) | the product's commands |
| Round 6 | `a8524a1`, up to comments | the product's commands |
| Round 7b | the tree before the last declaration changes in `engines/sglang/v1_0_0.py` | the product's `plan`, `up`, `probe`, `serve`, `measure`, and a client script for gateway checks |
| Round 7c | `0d65a7b` (identical under `src/`) | `plan`, `up`, `probe` and the gateway checks; no `measure` |
| llama.cpp runs | uncommitted trees before `c244e12`, development host, CPU | the product's `probe` and gateway requests |

## Options

| Option | Status | Basis |
|---|---|---|
| The product's own `measure` and `evaluate`, through the gateway | adopted | the figures then rest on a named tree |
| KMMLU subset of 500 questions at temperature 0, paired McNemar | adopted | a paired test separates a real change from repeat noise |
| Order: operating point, prefix reuse, worst stall, then speculative decoding and precision at the real concurrency | adopted | ARCHITECTURE.md section 12 |
| Korean free-text quality | not tried | no evaluation set exists in the project; would need one with a scoring rule |
| Other Korean benchmarks | not tried | a question file in the `evaluate` format and a licence that allows the use |
| External load tools | not tried | the product's `measure` covers the sweep and reports the gateway's check totals |

Batch-invariant mode, which would remove repeat noise: [../engines/vllm.md](../engines/vllm.md).

## Results

- Repeat noise: two identical temperature-0 runs gave 0.554 and 0.574, with 84 of 500 letters changed (round 4); a repeat at budget 256 gave 0.722 and 0.732, McNemar p 0.59 (round 5); the dedicated profile gave 0.744 and 0.726, p 0.243 (round 6). ARCHITECTURE.md section 12 treats single-run differences below about 0.03 as noise.
- `measure` p99 is nearest rank: over 100 to 128 requests it is the second-largest value, so one slow first token does not move it; two do.
- Operating points of the bundled profiles: [memory-and-concurrency.md](memory-and-concurrency.md).

## Open questions

- The gateway's own cost per token against the engine called directly: the harness supports it (`measure --url` at the engine), no figure is recorded.

## Sources

- ARCHITECTURE.md section 12; `src/polyagent_inference/measure/figures.py`; the runs above.
