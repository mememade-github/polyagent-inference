# REFERENCE.md — Commands & Procedures

> Commands, configuration and checks for this repository.
> For product context, see [PROJECT.md](PROJECT.md).

## Privilege boundary

The development container is not a security sandbox. It mounts the host's
`/var/run/docker.sock` and gives the container user access to it. Docker's
documentation treats that access as equal to root on the host: anyone in the
container can start privileged containers and mount the host filesystem. Do
not run untrusted code or untrusted tools in it expecting isolation from the
host. For host isolation, run the container inside a VM or on a dedicated
machine.

## Configuration (`.devcontainer/.env`)

Copy `.devcontainer/.env.example` to `.devcontainer/.env` before the first
start. The Compose commands below pass `--env-file .devcontainer/.env` and fail
when it is absent. A variable of the same name in the shell that runs
`docker compose` takes precedence over the file, except `TYPESAFE_API_KEY`,
which Compose does not read.

The second column is the value in effect with an unedited copy of
`.env.example`. Where that file leaves a variable empty, the fallback in
`docker-compose.yml` applies.

| Variable | With `.env.example` | Used by | Purpose |
|----------|---------------------|---------|---------|
| `COMPOSE_PROJECT_NAME` | `polyagent-inference` | Compose | Project name and volume prefix |
| `CONTAINER_NAME` | `polyagent-inference-dev` | `docker-compose.yml` | Container name |
| `IMAGE_NAME` | `polyagent-inference-dev` | `docker-compose.yml` | Image name |
| `IMAGE_TAG` | `latest` | `docker-compose.yml` | Image tag |
| `TZ` | `UTC` | `docker-compose.yml` | Timezone |
| `TYPESAFE_API_KEY` | *(empty)* | `.devcontainer/.env` only | Optional key for the typesafe-ai skill. Never commit it. |
| `DNS_PRIMARY` | `8.8.8.8` | `docker-compose.yml` `dns` | First DNS resolver. Set it to your network's resolver if internal names must resolve. |
| `PROJECT_NODE_VERSION` | *(empty)* | Dockerfile `ARG` | Project Node.js version. Empty installs none. |
| `HOST_WORKSPACE_PATH` | *(empty)* | `docker-compose.yml` `volumes` | Empty binds the parent of `.devcontainer` to `/workspaces`. Set a path the Docker daemon can see when that differs, for example inside another container or with a remote daemon. |

## DevContainer lifecycle

The container is the base's development container with product names. The
startup steps, persistent volumes, entry paths A and B and the tools in the
image are described in the
[upstream reference](https://github.com/mememade-github/polyagent-devcontainer/blob/9ad4ee8d272c49c98c70c7efa29aa41cdb4cca10/REFERENCE.md#devcontainer-lifecycle)
at the pinned base commit. The imported base files also cite these sections of
that reference: Hooks, Codex sandbox bypass, Runtime layout and Tool versioning
policy.

For path B, run from the repository root:

```bash
# Build and start, or reapply configuration
docker compose --env-file .devcontainer/.env -f .devcontainer/docker-compose.yml up -d --build --force-recreate --remove-orphans
# Status and logs
docker compose --env-file .devcontainer/.env -f .devcontainer/docker-compose.yml ps
docker compose --env-file .devcontainer/.env -f .devcontainer/docker-compose.yml logs
# Stop (named volumes are kept)
docker compose --env-file .devcontainer/.env -f .devcontainer/docker-compose.yml down
```

Path A uses **Dev Containers: Rebuild Container** after a configuration change.

See [DevContainer base maintenance](DEVCONTAINER-BASE.md) for which files come
from the base and how to update the pin.

## Service commands

Run from a checkout or a copy of `src/` and `plugins/`, with Python 3.10 or
later and nothing else installed. (`pyproject.toml` also declares a
`polyagent-inference` console script; no installed build has been tried.) Placeholders: `STORE` store root, `MODELS`
models directory, `PROFILE` a profile file or the name of a bundled example,
`NET` the engine's Docker network, `PUBLIC` a network that is not internal,
`ENGINE` the engine container's name (`polyagent-inference-<profile name>`,
at most 63 characters, or the profile is refused),
`PORT` the engine's port (8080 Basalt or Magnitude, 8000 vLLM), `DEFS` a folder of
your own model data files.

```bash
export PYTHONPATH=src
pai() { python3 -m polyagent_inference.cli --home STORE --models-dir MODELS "$@"; }   # bash and zsh
pai fetch PROFILE                  # when it must come first: ARCHITECTURE.md section 6;
                                    # download into MODELS/<repository name>/ and check each declared digest;
                                    # run again to continue; a file that does not match is replaced in the same run;
                                    # a folder's listing is kept, so a complete folder is checked without the network;
                                    # a token, if needed, only from HF_TOKEN; a failure names the file and its URL
pai plan PROFILE                   # the plan as JSON, mounts as they will be bound; on rejection the reasons, exit 1
pai render PROFILE --network NET   # the launch as a Compose document
pai up PROFILE --network NET       # start the engine, wait for health, check its release; prints the engine URL
pai up PROFILE --network NET --check-in-network   # the same when NET is internal: the check runs in a helper on NET
                                    # a failed start or a release mismatch keeps the engine's log at STORE/logs/<container>-<UTC time>.log
pai identify PROFILE --engine-url http://ENGINE:PORT
pai probe PROFILE --engine-url http://ENGINE:PORT [--via-network NET]          # one line per probe; exit 1 if any failed
pai serve PROFILE --engine-url http://ENGINE:PORT --port 8100 [--via-network NET [--publish-network PUBLIC]]
                                    # refuses to start when the engine reports another release
pai down PROFILE                   # remove the engine container; exit 1 if there is none
pai measure PROFILE --url http://127.0.0.1:8100 --concurrency 1,4,8 --requests 24 --max-tokens 512 \
    [--without script_guard] [--slo-ttft-p99 2 --slo-tpot-p99 0.05] [--out RESULT.json] [--via-network NET] [--no-warmup] \
    [--image 1024x1024]
                                    # streaming load per level, as one JSON document; exit 1 if a request failed;
                                    # first one wave at the highest level, reported apart as `warmup`;
                                    # --image: a generated solid-colour PNG of that size before each prompt,
                                    # each request's of a new colour, so the engine caches none of them;
                                    # a level above the profile's serving.images.in_flight is refused first;
                                    # measure and evaluate refuse --extra with n other than 1 (one choice is read)
                                    # or with tools or tool_choice (a tool call carries no text to time or grade);
                                    # a stream that ends without [DONE] or a finish_reason counts as a failed request
pai evaluate PROFILE --url http://127.0.0.1:8100 --questions QUESTIONS.jsonl --out RUN.jsonl [--against EARLIER.jsonl] \
    [--without script_guard] [--no-temperature]
                                    # multiple-choice accuracy; RUN.jsonl keeps id, letter and right or wrong only
```

`--models` names a Docker volume or another host directory instead of
`MODELS`. Host mounts expose the checkpoint folder or, for split GGUF,
each selected file separately. With a
volume, `up` fetches and copies the checkpoint in unless the volume's marker
names the pinned one; what the marker guarantees is in ARCHITECTURE.md
section 6. No run has yet used a token against a gated repository.
`--model-data-dir DEFS`, before the command, reads your model data files
(`DEFS/<model>.json`, the bundled files' format) with the bundled ones, so a
profile can name a model the package does not ship; a model name found in both
is an error naming both files. Give it to each command that reads the model:
`fetch`, `plan`, `render`, `up`, `serve` and `probe`.
Options before the command are spelled in full; an abbreviation such as `--hom`
is refused.
`--url` of `measure` and `evaluate` is the gateway or an engine; through the
gateway the result also carries the totals of its output checks. Use
`--direct-engine` only for an operator-controlled engine URL. It sends the
profile's engine credential to that URL when the adapter requires one.
Leave it off for the gateway. In a helper
(`--via-network`) they see, at their host paths, only this package's source
folder, `--prompts`, `--questions` and `--against` (each file read-only), a
profile given as a file (read-only), and the folder of `--out` (read-write);
not the store or the models. A missing input file or `--out` folder is an
error before the helper starts. `evaluate` checks the question file (four
options, an answer from A to D, no id twice, at least one question) and
`--against` before it sends anything. A failed question is reported on stderr
by its id, the answer's status and at most the first 200 characters of its
message; an endpoint that echoes the request may put question text there.
`QUESTIONS.jsonl` has one JSON object per line: `id`, `question`, `options`
(four texts) and `answer` (a letter from A to D).
`--via-network` runs the command in a helper container
`polyagent-inference-helper-<command>` on that network, with the engine image
as its default image (`--helper-image` to change it). A gateway in such a
helper is reachable only from containers on `NET`, at
`http://polyagent-inference-helper-serve:8100`, unless `--publish-network`
names a non-internal network; then it is published on the host at
`http://127.0.0.1:8100`.

**Choosing a bundled vLLM Qwen4 profile.** `parallel` is the engine's cap on
running requests; the operating point is the level `measure` names as
`best_concurrency`: among the levels of a sweep that met your latency bound
(`--slo-ttft-p99`, `--slo-tpot-p99`; a level with a failed request meets
none), the one with the highest throughput. With first token p99 1 s and
50 ms per output token, each bundled profile met the bound up to its own
`parallel`; the measured figures, and what was seen above each `parallel`, are in
[knowledge/operations/memory-and-concurrency.md](knowledge/operations/memory-and-concurrency.md).
`qwen4-rtx5090-chat` leaves the card's other services room (26.0 of 31.8 GB,
16 sequences; measured with those services stopped, so 16 with them running
is unconfirmed). `qwen4-rtx5090-dedicated-chat` takes the card (29.4 GB, 48
sequences) and gives the most throughput under load.
`qwen4-rtx5090-dedicated-mtp-chat` (29.0 GB, MTP, 12 sequences) is the fastest
for one request at a time; above 12 requests queue.
`qwen4-rtx5090-dedicated-vision-chat` takes the card with image input (up to 2
images per request, each scaled to at most 4,194,304 pixels; 29.4 GB, 40
sequences). Text meets the bound up to 40; images at the pixel cap meet it
only one at a time. At most 1 request with images runs at a time; the gateway
answers another with HTTP 429 and `Retry-After: 1`, so retry it later. One
caller sending capped images back to back keeps text at 32 within both bounds,
which a limit of 2 did not; the figures are in
[knowledge/operations/vision-profile.md](knowledge/operations/vision-profile.md). The
other profiles are text-only: they refuse image parts. All four cap reasoning at
256 tokens ([knowledge/techniques/reasoning-policy.md](knowledge/techniques/reasoning-policy.md)), and mask letters other than Hangul, Latin and Greek in the answer. All four launch vLLM with its `qwen4` tool-call parser
(`--enable-auto-tool-choice --tool-call-parser qwen4`), so `tools` are accepted;
`GET /polyagent/plan` lists, under `caller_fields.tools`, the tool choices
each profile's engine honours. The mask also binds a tool call's arguments: a
caller whose arguments must hold Chinese or Japanese switches the guard off for
that request with `"polyagent": {"techniques": {"script_guard": false}}`.

To qualify a deployment, POST the exact Chat Completions body to `/polyagent/plan`.
HTTP 200 gives the engine release, profile, applied techniques, caller fields and
sampling decisions that would accompany the completion. Request validation and resolution
errors match those of generation. Use synthetic content matching the intended
request shape on this trusted endpoint. No capacity is reserved. Check readiness,
actual generation, usage and stream completion separately.

**Probes never send input over a declared limit.** An engine may stop for every
caller on such input (observed on vLLM `0.1.dev26393+gf247de72b` with
1025 `logit_bias` entries); the adapters refuse it before sending, and unit
tests cover that. Keep the engine port reachable by the gateway only.

### Basalt on one RTX 5090

`qwen4-rtx5090-basalt-chat` serves text on a dedicated RTX 5090. It uses
the Basalt v0.7.3 Linux x64 release, a 34.4 GB Qwen4 pack, DFlash 2 and an
answer grammar. Allow the container 8 CPUs and 64 GiB of host memory.
Both Docker and the rendered Compose file request all visible GPUs.
Use a host where Docker sees only the dedicated card.
Check the [driver requirements](https://github.com/jesdga95/basalt/blob/v0.7.3/docs/platforms.md)
and [measured limits](knowledge/engines/basalt.md).

Build from the checkout root. The Dockerfile pins the Linux amd64 base,
checks the release archive before extracting it and starts `basalt serve`.
Using the upstream image's `--config` would conflict with the model path.
The resulting tag is local. Record the image ID on each host.

```bash
build_dir=$(mktemp -d)
archive=basalt-v0.7.3-linux-x64.tar.gz
image=polyagent-inference-basalt:0.7.3-r1
curl --fail --location --output "$build_dir/$archive" "https://github.com/jesdga95/basalt/releases/download/v0.7.3/$archive" &&
  docker build --tag "$image" --file src/polyagent_inference/engines/basalt/Dockerfile "$build_dir" &&
  docker image inspect "$image" --format '{{.Id}}' &&
  rm "$build_dir/$archive" && rmdir "$build_dir"
```

Use the `pai` function and internal `NET` from [Service commands](#service-commands).
Create the network first with `docker network create --internal NET` if
it does not exist. For an existing network, check that
`docker network inspect NET` shows `Internal` set to `true` and only trusted
containers attached. The engine accepts unauthenticated requests.
Run `fetch` before mounting the host directory. `plan` needs no copy of the
pack. It checks the weight footprint, while `up` checks the running release.
Confirm the capacity probe reports 28 slots of 32,768 tokens each before
starting the gateway. Stop on a failed probe. If the engine reduced the
slot count, lower `serving.parallel` in a separate profile and remeasure.

```bash
profile=qwen4-rtx5090-basalt-chat
engine_url=http://polyagent-inference-$profile:8080
pai fetch "$profile" &&
  pai plan "$profile" --network NET &&
  pai up "$profile" --network NET --check-in-network --helper-image python:3.12-slim &&
  pai probe "$profile" --engine-url "$engine_url" --via-network NET --helper-image python:3.12-slim &&
  pai serve "$profile" --engine-url "$engine_url" --via-network NET --helper-image python:3.12-slim --port 8100
```

In another shell, set `profile` to the same name, define `pai` and run the sweep twice. Check
both warm-up and steady-state results. The [latency objective](knowledge/operations/measurement.md)
applies to the bundled short prompts after warm-up. Long inputs can queue
for tens of seconds and slow the next short requests. Warm up again
after a batch of long generations. Limit clients to 28 concurrent requests.
The engine queues excess requests.
Stop the gateway before `pai down "$profile"`.

```bash
pai measure "$profile" --url http://polyagent-inference-helper-serve:8100 \
  --via-network NET --helper-image python:3.12-slim --concurrency 1,16,24,28 \
  --requests 192 --max-tokens 512 --slo-ttft-p99 1 --slo-tpot-p99 0.05
```

The profile's `script_guard` allows Hangul, Latin and Greek in the answer.
It takes the format slot. Include `"polyagent":{"techniques":{"script_guard":false}}`
for native tools or JSON output. Keep the guard on for
[guarded serial calls](knowledge/api/chat-completions.md#guarded-serial-calls). When the guard is off, `auto`
can yield a tool call or a formatted answer. The gateway checks JSON only
on the answer branch. Only the gateway should reach the engine, which
accepts raw GBNF when the profile includes the guard.

For a comparison, save a copy of the [profile](src/polyagent_inference/profiles/examples/qwen4-rtx5090-basalt-chat.json)
under a new name and set `name` accordingly. Use its path as `PROFILE`
and its new name in `ENGINE`. Remove `speculative_decoding` to disable
drafting or change its parameters to `{"method":"mtp","tokens":1}`.
Removing `script_guard` from the profile closes raw GBNF at launch.

For [image input](knowledge/engines/basalt.md#image-input), select
[`qwen4-rtx5090-basalt-vision-chat`](src/polyagent_inference/profiles/examples/qwen4-rtx5090-basalt-vision-chat.json)
for all commands, the engine hostname and the chat model. Omit `image_url.detail`.
Check the colour, pixel and slot probes before use.

### Magnitude on one RTX 5090

Use a dedicated card, a private Docker network `NET` and a separate Python
helper image. The [profile](src/polyagent_inference/profiles/examples/qwen4-rtx5090-magnitude-chat.json)
runs the native ICN server from the pinned 0.3.33 image. Allow space for
both shards (43.9 GB combined), twice that for a separate models volume.
ICN must discover exactly one model. The container checks all selected
digests at each start and keeps its writable state in tmpfs.

For [image input](knowledge/engines/magnitude.md#image-input), select
[`qwen4-rtx5090-magnitude-vision-chat`](src/polyagent_inference/profiles/examples/qwen4-rtx5090-magnitude-vision-chat.json)
as `profile` in the example below, including for `fetch`. Send the same
name as the chat model. Allow another 903 MB
for the BF16 projector. Omit `image_url.detail`. Check the colour and pixel
probes before use.

Set `MAGNITUDE_ICN_AUTH_TOKEN` in the launching shell and keep it available
for engine clients including `identify`, `probe` and `serve`. Use a different
token for each deployment. The example generates one for a fresh launch.
Use trusted helpers and an isolated engine network. The token also grants
access to ICN administration. Docker administrators can read the resolved
environment. Keep `docker inspect` and `docker compose config` output private.

```bash
profile=qwen4-rtx5090-magnitude-chat
engine_url=http://polyagent-inference-$profile:8080
export MAGNITUDE_ICN_AUTH_TOKEN
MAGNITUDE_ICN_AUTH_TOKEN=$(python3 -c 'import secrets; print(secrets.token_hex(32))') &&
  pai fetch "$profile" &&
  pai up "$profile" --network NET --check-in-network --helper-image python:3.12-slim &&
  pai probe "$profile" --engine-url "$engine_url" --via-network NET --helper-image python:3.12-slim &&
  pai serve "$profile" --engine-url "$engine_url" --via-network NET --helper-image python:3.12-slim --port 8100
```

Keep the default letter guard for [guarded serial calls](knowledge/api/chat-completions.md#guarded-serial-calls).
To request native tools,
a JSON object or a reasoning effort other than `none`, explicitly send
`"polyagent":{"techniques":{"script_guard":false}}` in that request.
Do this only if the caller accepts unrestricted letters. For `measure`
and `evaluate` through the gateway the switch is `--without script_guard`.
Native tools require unstructured output and non-strict functions.

Discovery precedes the first model load. Check real generation before
admitting clients. Use the [observed limits](knowledge/engines/magnitude.md)
to select a workload. After stopping the gateway use `pai down "$profile"`
and unset the token.

## Verification

From the repository root, with Python 3.10 or later and pytest:

```bash
python3 -m pytest -p no:cacheprovider
```

This runs the package tests and the base lock test, which checks that every
base-owned file still matches the Git blob recorded in
`devcontainer-base.lock.json`. The image's system `python3` and `pytest` are
enough; the package has no runtime dependencies.

To check the emitted serial tool grammars against an independent parser, run
`uv run --no-project --python 3.11 --with pytest --with gbnf==0.0.32 python -m pytest -p no:cacheprovider tests/test_serial_tools.py`.
The grammar parsing cases for both adapters skip without the optional test package.

The vLLM plugin's tests use the standard library's `unittest` and need the
logits processor interface of the vLLM release under test: set `VLLM_SOURCE`
to the folder that holds the `vllm` package. Without it they are skipped;
without torch the tensor tests are skipped.

```bash
cd plugins/vllm && VLLM_SOURCE=/path/to/folder-with-vllm PYTHONPATH=src:tests python3 -m unittest discover -s tests -v
```

Inside the engine image, on CPU and offline (the image has torch, not pytest; what ran where:
ARCHITECTURE.md section 6):

```bash
docker run --rm --network none --entrypoint sh -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD/plugins/vllm:/plugin:ro" -w /plugin IMAGE -c \
  'export VLLM_SOURCE=$(python3 -c "import importlib.util, os; print(os.path.dirname(importlib.util.find_spec(\"vllm\").submodule_search_locations[0]))"); PYTHONPATH=src:tests python3 -m unittest discover -s tests'
```

| Check | Command | When |
|-------|---------|------|
| Fast checks | `bash scripts/meta/completion-checker.sh` | After a change to what it checks: shell syntax, hook and rule JSON, Codex TOML, the tracked-content leak scan and mirror drift |
| Mirror drift | `bash scripts/sync-agents-mirror.sh --dry` | After editing `.claude/` |
| Template checks | `bash .devcontainer/verify-template.sh` | On demand, after changes to the hooks, the adapter or the fast checker |

The fast checks and the template checks read tracked files through
`git ls-files`, so files not yet added to the index are not checked.
