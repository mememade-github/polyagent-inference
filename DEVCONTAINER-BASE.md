# DevContainer base maintenance

[Polyagent DevContainer](https://github.com/mememade-github/polyagent-devcontainer) supplies the base. [devcontainer-base.lock.json](devcontainer-base.lock.json) records the pinned commit and the Git blob of every base-owned file. Base-owned files are byte-identical to the base at the pin; do not edit them here. Update them from upstream as a set. The lock test in [tests/test_devcontainer_base.py](tests/test_devcontainer_base.py) compares blobs after Git's end-of-line normalization and runs offline.

Every other tracked file belongs to this product. The nine shared paths below are product files at paths the base also uses; the importer skips them. The remaining product files (the Python package, tests, `pyproject.toml`, the project rule and its mirror, the importer, the lock, `.devcontainer/LICENSE` and this file) have no base counterpart.

## Shared paths

The importer lists these paths in `SHARED_PATHS` in [scripts/update_devcontainer_base.py](scripts/update_devcontainer_base.py).

| Path | What to carry forward |
| --- | --- |
| `.devcontainer/devcontainer.json` | Port upstream changes. Keep the product name and service under [DevContainer settings](#devcontainer-settings). |
| `.devcontainer/docker-compose.yml` | Port upstream changes. Keep the product service, container and image names under [Compose definition](#compose-definition). |
| `.devcontainer/.env.example` | Port upstream variables. Keep the product identifiers under [Base environment inputs](#base-environment-inputs) and update the [configuration table](REFERENCE.md#configuration-devcontainerenv). |
| `.gitignore` | Replace its upstream prefix with the new upstream blob, then retain the `# Polyagent Inference` block. |
| `README.md` | Keep product scope, prerequisites and attribution. Review changed upstream prerequisites and notices. |
| `LICENSE` | Keep the product license at the root. Copy a changed upstream license to [.devcontainer/LICENSE](.devcontainer/LICENSE), as [Attribution](README.md#license--attribution) describes. |
| `PROJECT.md` | Keep product context and the pointer to the product rule for clients that load project context. Review any changed base session-start requirements. |
| `REFERENCE.md` | Keep product commands. Move the link to the upstream reference to the new pin and port upstream changes to the sections this file keeps. |
| `UPGRADING.md` | Keep product release-specific steps. Add actions operators need when an upstream update affects them. |

## DevContainer settings

[The product DevContainer JSON](.devcontainer/devcontainer.json) is the base file at the pin with two values changed.

| Upstream key | Disposition |
| --- | --- |
| `name` | Changed to `Polyagent Inference` so the editor shows the product. |
| `service` | Changed to `polyagent-inference`, the service in the product Compose file. |
| All other keys | Retained unchanged: `dockerComposeFile`, `workspaceFolder`, `containerEnv`, `customizations`, `postCreateCommand`, `postStartCommand`, `waitFor`, `remoteUser`, `updateRemoteUserUID`, `init`, `shutdownAction` and `mounts`, including the host `~/.ssh` bind. |

## Compose definition

[The product Compose file](.devcontainer/docker-compose.yml) is the base file at the pin with the service renamed to `polyagent-inference` and these defaults changed: container name `polyagent-inference-dev` and image name `polyagent-inference-dev`. The build, volumes, DNS list, environment, TTY and stdin, init and healthcheck are the base's. It defines one development service and no engine, GPU or model service.

## Base environment inputs

| Base input | Disposition |
| --- | --- |
| `COMPOSE_PROJECT_NAME`, `CONTAINER_NAME`, `IMAGE_NAME` | Retained with product values `polyagent-inference`, `polyagent-inference-dev` and `polyagent-inference-dev`. The project name scopes the named volumes. |
| `IMAGE_TAG`, `TZ`, `TYPESAFE_API_KEY`, `DNS_PRIMARY`, `PROJECT_NODE_VERSION`, `HOST_WORKSPACE_PATH` | Retained with the base values. |

The [project rule](.claude/rules/project/polyagent-inference.md) belongs to this product. Regenerate its mirror with the upstream sync script.

## Update the pin

Updating the pin requires a local clone of the base repository. Start from a clean branch at the repository root. Set `upstream` to the base clone and `revision` to the target tag or commit; fetch the target and the commit recorded in the lock in that clone if necessary. Run the blocks in the same Bash shell.

```bash
pin=$(git -C "${upstream:?set upstream to the base clone}" rev-parse --verify "${revision:?set revision to the new base pin or tag}^{commit}") &&
  python3 scripts/update_devcontainer_base.py --review "$upstream" "$pin"
```

The review prints the upstream patch for the shared paths. Port what the [Shared paths](#shared-paths) table asks for, then import the pin.

```bash
(
  set -e
  python3 scripts/update_devcontainer_base.py "$upstream" "$pin"

  ignore=$(mktemp)
  trap 'rm -f "$ignore"' EXIT
  git -C "$upstream" show "$pin:.gitignore" > "$ignore"
  printf '\n' >> "$ignore"
  sed -n '/^# Polyagent Inference$/,$p' .gitignore >> "$ignore"
  cat "$ignore" > .gitignore
)
```

The importer writes every file in the new base tree except the shared paths, sets each file's mode from the base tree, removes files listed in the old lock that are absent at the new pin, and rewrites the lock. If a new base path overlaps a product file, resolve its ownership before retrying. Because `core.filemode` is off in this checkout, compare the index modes with `git ls-tree -r "$pin"` in the base clone and set them with `git update-index --chmod=+x` or `--chmod=-x` where they differ.

Then regenerate the mirror and run the checks in [Verification](REFERENCE.md#verification):

```bash
bash scripts/sync-agents-mirror.sh
python3 -m pytest -p no:cacheprovider
bash scripts/meta/completion-checker.sh
bash .devcontainer/verify-template.sh
```
