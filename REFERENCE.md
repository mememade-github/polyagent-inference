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

## Verification

From the repository root, with Python 3.10 or later and pytest:

```bash
python3 -m pytest -p no:cacheprovider
```

This runs the package test and the base lock test, which checks that every
base-owned file still matches the Git blob recorded in
`devcontainer-base.lock.json`. The image's system `python3` and `pytest` are
enough; the package has no runtime dependencies.

| Check | Command | When |
|-------|---------|------|
| Fast checks | `bash scripts/meta/completion-checker.sh` | After a change to what it checks: shell syntax, hook and rule JSON, Codex TOML, the tracked-content leak scan and mirror drift |
| Mirror drift | `bash scripts/sync-agents-mirror.sh --dry` | After editing `.claude/` |
| Template checks | `bash .devcontainer/verify-template.sh` | On demand, after changes to the hooks, the adapter or the fast checker |

The fast checks and the template checks read tracked files through
`git ls-files`, so files not yet added to the index are not checked.
