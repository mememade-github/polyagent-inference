# Launch and serving

`up` starts the engine container from the plan, waits for health, and stops the launch when the running release differs from the declared one; `serve` runs the gateway in front of it. The engine stays on an internal Docker network reachable by the gateway only, and the commands reach it through a helper container on that network.

## Premises

- Commands and placeholders: REFERENCE.md, service commands. Launch path and helper: ARCHITECTURE.md section 6. Network rules: section 11.
- Registry images pinned by digest for llama.cpp, SGLang and vLLM. The [Basalt profile](../engines/basalt.md) uses a local image built from a digest-pinned base and a hash-checked release archive. `identify` reads the engine's own report (ARCHITECTURE.md section 4.4).
- Commit `0d65a7b`, 2026-12-09; the volume marker, the start cleanup and `--model-data-dir` on the launch-audit fixes based on `4e6b268` (2026-12-10).
- When `fetch` must come before `plan`, `render` and `up`: ARCHITECTURE.md section 6.

## Options

| Option | Status | Basis |
|---|---|---|
| `fetch` brings the checkpoint: a single GGUF or Basalt file checked against its declared hash when supplied, or a complete safetensors repository checked against the pinned listing, resumable, a token only from `HF_TOKEN` (ARCHITECTURE.md section 6) | adopted | The [Basalt transfer](../engines/basalt.md#pack-and-launch) used an empty directory. Round 9 covered the Qwen4 safetensors checkpoint on the server and Qwen2.5 on the development host. The first engine start needs no hand-placed folder ([../models/qwen4-35b-a3b.md](../models/qwen4-35b-a3b.md), [../models/qwen2.5-0.5b-instruct.md](../models/qwen2.5-0.5b-instruct.md)) |
| A Docker volume counts as holding the checkpoint only through a marker written after a complete copy, naming repository, revision and (for a single file) its sha256 (ARCHITECTURE.md section 6) | adopted | the earlier check (a GGUF file of the same size by string prefix, a folder by name) let a 3-byte file match a 30-byte one (audit) and took a cut-short copy or another revision for the pinned checkpoint; the runs below |
| `--model-data-dir`: the operator's model data files read with the bundled ones (REFERENCE.md, service commands) | adopted | adding a model needed an edit of the package; the runs below |
| Engine on an internal network, commands through a helper (`--check-in-network`, `--via-network`) | adopted | keeps the engine port away from anyone but the gateway; ran in every server round |
| Prepare only the store root before binding the models directory | tried, not adopted | [Fresh store runs](#results) left the default models directory unwritable |
| Prepare the store root and models directory as the caller | adopted | [Fresh store runs](#results) verified subsequent writes on the host |
| Engine published on loopback when the gateway runs on the host | adopted | ARCHITECTURE.md section 6 |
| A Compose document (`render`) for sites with their own tooling | adopted | ARCHITECTURE.md section 6; not started from that form in a recorded run |
| `up` ends as soon as the engine container stops, and saves its whole log | adopted | before, an engine that died during start left `up --check-in-network` waiting for its helper's timeout |
| `up` creates the container, then starts it; a failed `docker start` is cleaned up like any failed start | adopted | before, a host port already allocated left the container in `Created` state with no log saved (reproduced on `4e6b268`) |
| Gateway listen backlog of 128 | adopted | the default of 5 reset one connection at concurrency 32 (`Connection reset by peer`), and that level missed the latency bound (first-token p99 1.3 s; round 5); with 128 none was reset (`api/server.py`) |
| A longer engine-ready timeout (`VLLM_ENGINE_READY_TIMEOUT_S`, 600 s by default, D7) | not tried | the Qwen4 starts stayed well inside it ([memory-and-concurrency.md](memory-and-concurrency.md)) |
| The `polyagent-inference` console script from an installed build | not tried | REFERENCE.md: only runs from a checkout or a copy of `src/` and `plugins/` are recorded |

## Results

- Use a store whose root and models directory the caller can write. A network helper mounts the models read-only, but Docker can create missing host directories as root. In the [fresh store runs](measurement.md#runs-cited-by-the-wiki), a grammar-only Basalt launch left the next vLLM plan unable to create its mask. Creating only the store root still left the default `models` directory unwritable. The CLI now prepares both directories as the caller before starting a helper. With a new home the caller could create a checkpoint folder and file after launch. Existing ownership is unchanged.
- Start times (`up` until healthy): [memory-and-concurrency.md](memory-and-concurrency.md) for the Qwen4 profiles, [../engines/sglang.md](../engines/sglang.md) for `example-sglang-chat`.
- A failed start or a release mismatch keeps the engine's log at `STORE/logs/<container>-<UTC time>.log` and names it in the error; MTP within 26.0 GB is a recorded case (D9).
- Launch-audit fixes, local ([measurement.md](measurement.md)), llama.cpp b13043 on CPU with a copy of `example-chat` under another name, through a named volume: the first `up` copied the checkpoint and wrote the marker; a second `up` with the hub unreachable printed `checkpoint already in volume`, with no `present and verified` line (no hashing; 0.6 s of CPU), and the engine answered `/health` with `ok` (that pair of runs on a scratch Docker network, because host port 8080 was taken); a marker naming another revision, and a folder without a marker holding a 3-byte GGUF, were each copied again (a file left from the other revision was gone); with host port 8080 already allocated `up` exited 1 naming the cause, saved the (empty) log and removed the container. A model file of the operator's (`my-qwen`, the pinned Qwen2.5 GGUF) went through `plan`, `fetch`, `up` and `down` with `--model-data-dir`.
- A model file whose repository is `Qwen/Qwen2.5-0.5B-Instruct-GGUF/` (trailing slash), `up` through a named volume holding another folder: before the repository check `up` ran `rm -rf /models/.checkpoint.json /models/`, emptied the volume and failed; with the check `fetch` and `up` exit 1 naming the model file and the repository, and the other folder stays (ARCHITECTURE.md sections 4.1 and 6).
- A store whose checkpoint folder is a symbolic link, `up` through a named volume: before the fix the link itself was copied (dangling inside the container), the marker written, and the next `up` said `checkpoint already in volume`; after it the volume holds the real GGUF file in a folder of mode 755, readable by another user. A safetensors folder with `tokenizer.json` a link: `up` exit 1 naming the link, the volume untouched (ARCHITECTURE.md section 6).
- An empty kept listing of Qwen4-35B-A3B with the hub unreachable: `fetch` reported the kept listing as not usable and failed naming the listing URL, instead of returning the checkpoint path.

## Sources

- REFERENCE.md; ARCHITECTURE.md sections 4.4, 6, 11, 13 (D7, D9); `src/polyagent_inference/api/server.py`, `launch/docker.py`, `cli.py`.
- Rounds 5 to 7c, round 9 and the earlier runs of [measurement.md](measurement.md).
