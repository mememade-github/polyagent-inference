# Launch and serving

`up` starts the engine container from the plan, waits for health, and stops the launch when the running release differs from the declared one; `serve` runs the gateway in front of it. The engine stays on an internal Docker network reachable by the gateway only, and the commands reach it through a helper container on that network.

## Premises

- Commands and placeholders: REFERENCE.md, service commands. Launch path and helper: ARCHITECTURE.md section 6. Network rules: section 11.
- Registry images pinned by digest for vLLM. The [Basalt profile](../engines/basalt.md) uses a local image built from a digest-pinned base and a hash-checked release archive. `identify` reads the engine's own report (ARCHITECTURE.md section 4.4).
- The [run table](measurement.md#runs-cited-by-the-wiki) identifies the launch configurations and store checks.
- When `fetch` must come before `plan`, `render` and `up`: ARCHITECTURE.md section 6.

## Options

| Option | Status | Basis |
|---|---|---|
| `fetch` brings the checkpoint: a [split GGUF](../engines/magnitude.md#startup-and-request-boundaries), a single file checked against its declared hash when supplied, or a complete safetensors repository checked against the pinned listing, resumable, a token only from `HF_TOKEN` (ARCHITECTURE.md section 6) | adopted | The [Basalt transfer](../engines/basalt.md#pack-and-launch) used an empty directory. Round 9 covered the [Qwen4 safetensors checkpoint](../models/qwen4-35b-a3b.md). |
| A Docker volume counts as holding the checkpoint only through a marker written after a complete copy, naming repository, revision and (for a single file) its sha256 (ARCHITECTURE.md section 6) | adopted | A folder name or file size cannot identify a revision or prove a complete copy. |
| `--model-data-dir`: the operator's model data files read with the bundled ones (REFERENCE.md, service commands) | adopted | Supply a new definition without editing package data. Duplicate names are rejected. |
| Engine on an internal network, commands through a helper (`--check-in-network`, `--via-network`) | adopted | keeps the engine port away from anyone but the gateway; ran in every server round |
| Prepare only the store root before binding the models directory | tried, not adopted | [Fresh store runs](#results) left the default models directory unwritable |
| Prepare the store root and models directory as the caller | adopted | [Fresh store runs](#results) verified subsequent writes on the host |
| Engine published on loopback when the gateway runs on the host | adopted | ARCHITECTURE.md section 6 |
| A Compose document (`render`) for sites with their own tooling | adopted | See the [Basalt v0.7.3 launch without the guard](../engines/basalt.md#api-checks) and ARCHITECTURE.md section 6 |
| `up` ends as soon as the engine container stops, and saves its whole log | adopted | before, an engine that died during start left `up --check-in-network` waiting for its helper's timeout |
| `up` creates the container, then starts it; a failed `docker start` is cleaned up like any failed start | adopted | before, a host port already allocated left the container in `Created` state with no log saved (reproduced on `4e6b268`) |
| Gateway listen backlog of 128 | adopted | the default of 5 reset one connection at concurrency 32 (`Connection reset by peer`), and that level missed the latency bound (first-token p99 1.3 s; round 5); with 128 none was reset (`api/server.py`) |

## Gateway replacement

Keep the engine and gateway on a dedicated internal network. Attach the gateway to a second trusted network for the proxy. When recreating the engine, use the dedicated network for `--network`. Check live network membership on both sides. Docker retained the original launch network in `HostConfig.NetworkMode` after a move, even on restart of a disposable test container.

Drain requests before changing the gateway address. Before resuming, send a generation through the running proxy with the worker's normal route and key. Verify the deployment, answer and stream completion. With default DNS caching, a [LiteLLM 1.113.3 run](measurement.md#runs-cited-by-the-wiki) failed twice trying the previous address after a fresh client had resolved the new address and received the right answer. [Runtime's proxy configuration](https://github.com/mememade-github/polyagent-runtime/blob/a1df540161aa898ea872cb0193eb60102432570a/deploy/compose.yaml#L141-L142) sets `AIOHTTP_TTL_DNS_CACHE=0` for new connections. If the proxy still uses the retired address, refresh its connections during the drain and repeat the request. Check the last committed tool receipt before resuming an interrupted task.

## Results

- Use a store whose root and models directory the caller can write. A network helper mounts the models read-only, but Docker can create missing host directories as root. In the [fresh store runs](measurement.md#runs-cited-by-the-wiki), a grammar-only Basalt launch left the next vLLM plan unable to create its mask. Creating only the store root still left the default `models` directory unwritable. The CLI now prepares both directories as the caller before starting a helper. With a new home the caller could create a checkpoint folder and file after launch. Existing ownership is unchanged.
- Start times (`up` until healthy): [memory-and-concurrency.md](memory-and-concurrency.md) for the Qwen4 profiles.
- A failed start or a release mismatch keeps the engine's log at `STORE/logs/<container>-<UTC time>.log` and names it in the error; MTP within 26.0 GB is a recorded case (D9).
- A repository name must have an owner and a nonempty repository component. A trailing slash is rejected before volume updates so another checkpoint cannot be removed (ARCHITECTURE.md sections 4.1 and 6).
- A volume copy resolves a checkpoint directory symlink and rejects symlinks inside a safetensors folder before changing the volume (ARCHITECTURE.md section 6).
- An empty kept listing of Qwen4-35B-A3B with the hub unreachable: `fetch` reported the kept listing as not usable and failed naming the listing URL, instead of returning the checkpoint path.

## Sources

- REFERENCE.md; ARCHITECTURE.md sections 4.4, 6, 11, 13 (D7, D9); `src/polyagent_inference/api/server.py`, `launch/docker.py`, `cli.py`.
- Rounds 5, 6 and 9 and the earlier runs of [measurement.md](measurement.md).
