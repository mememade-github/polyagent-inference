# Launch and serving

`up` starts the engine container from the plan, waits for health, and stops the launch when the running release differs from the declared one; `serve` runs the gateway in front of it. The engine stays on an internal Docker network reachable by the gateway only, and the commands reach it through a helper container on that network.

## Premises

- Commands and placeholders: REFERENCE.md, service commands. Launch path and helper: ARCHITECTURE.md section 6. Network rules: section 11.
- Images pinned by digest in every served profile; `identify` reads the engine's own report (ARCHITECTURE.md section 4.4).
- Commit `0d65a7b`, 2026-12-09.

## Options

| Option | Status | Basis |
|---|---|---|
| `fetch` brings the checkpoint: a GGUF file, or every file of a safetensors repository at its pinned commit, each checked against the hub's listing, resumable, a token only from `HF_TOKEN` (ARCHITECTURE.md section 6) | adopted | round 9: Qwen4 from nothing on the server and Qwen2.5 on the development host; the first engine start needs no hand-placed folder ([../models/qwen4-35b-a3b.md](../models/qwen4-35b-a3b.md), [../models/qwen2.5-0.5b-instruct.md](../models/qwen2.5-0.5b-instruct.md)) |
| Engine on an internal network, commands through a helper (`--check-in-network`, `--via-network`) | adopted | keeps the engine port away from anyone but the gateway; ran in every server round |
| Engine published on loopback when the gateway runs on the host | adopted | ARCHITECTURE.md section 6 |
| A Compose document (`render`) for sites with their own tooling | adopted | ARCHITECTURE.md section 6; not started from that form in a recorded run |
| `up` ends as soon as the engine container stops, and saves its whole log | adopted | before, an engine that died during start left `up --check-in-network` waiting for its helper's timeout |
| Gateway listen backlog of 128 | adopted | the default of 5 reset one connection at concurrency 32 (`Connection reset by peer`), and that level missed the latency bound (first-token p99 1.3 s; round 5); with 128 none was reset (`api/server.py`) |
| A longer engine-ready timeout (`VLLM_ENGINE_READY_TIMEOUT_S`, 600 s by default, D7) | not tried | the Qwen4 starts stayed well inside it ([memory-and-concurrency.md](memory-and-concurrency.md)) |
| The `polyagent-inference` console script from an installed build | not tried | REFERENCE.md: only runs from a checkout or a copy of `src/` and `plugins/` are recorded |

## Results

- Start times (`up` until healthy): [memory-and-concurrency.md](memory-and-concurrency.md) for the Qwen4 profiles, [../engines/sglang.md](../engines/sglang.md) for `example-sglang-chat`.
- A failed start or a release mismatch keeps the engine's log at `STORE/logs/<container>-<UTC time>.log` and names it in the error; MTP within 26.0 GB is a recorded case (D9).

## Sources

- REFERENCE.md; ARCHITECTURE.md sections 4.4, 6, 11, 13 (D7, D9); `src/polyagent_inference/api/server.py`.
- Rounds 5 to 7c, round 9 and the earlier runs of [measurement.md](measurement.md).
