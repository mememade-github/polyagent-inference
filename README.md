# Polyagent Inference

A local LLM service. It is planned in three layers:

1. a standard call API, compatible with the OpenAI API;
2. an inference framework layer that runs vLLM, SGLang or llama.cpp;
3. the model, which the service does not fix in advance.

The service will ship with no built-in authentication. It is meant for trusted
networks only.

This repository is an initial skeleton. It holds the development container, the
agent governance imported from the base, and an empty Python package. The API,
the engine layer and the design are not written yet.

## Requirements

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) or Docker Engine with Compose v2.
- For path A: [VS Code](https://code.visualstudio.com/) with the [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers).

## Open the development container

```bash
git clone https://github.com/mememade-github/polyagent-inference.git
cd polyagent-inference
cp .devcontainer/.env.example .devcontainer/.env
```

**A: VS Code.** Open the folder and run **Dev Containers: Reopen in Container**.

**B: Docker Compose.** From the repository root:

```bash
docker compose --env-file .devcontainer/.env -f .devcontainer/docker-compose.yml up -d --build
docker exec -it polyagent-inference-dev bash
```

The container name comes from `CONTAINER_NAME` in `.devcontainer/.env`. See
[Configuration](REFERENCE.md#configuration-devcontainerenv) for the other
settings and [Privilege boundary](REFERENCE.md#privilege-boundary) before you
start it.

## Tests and development

Test commands are in [Verification](REFERENCE.md#verification). Agent guidance
is in [AGENTS.md](AGENTS.md) and the
[project rule](.claude/rules/project/polyagent-inference.md); project context is
in [PROJECT.md](PROJECT.md).

## License & attribution

See [LICENSE](LICENSE) for the product license and copyright.

The container files and the imported governance, including agent rules, skills,
hooks and their supporting scripts, come from
[Polyagent DevContainer](https://github.com/mememade-github/polyagent-devcontainer).
Retain its [MIT notice](.devcontainer/LICENSE). The imported skills retain
their accompanying notices. Bundled vendor tools and other dependencies remain
subject to their own licenses and terms.
