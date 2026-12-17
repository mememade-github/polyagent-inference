# Polyagent Inference

Polyagent Inference serves local language models through three layers.

1. An OpenAI-compatible API
2. An inference framework that runs vLLM, Basalt or Magnitude
3. A model selected by the profile

The gateway has no built-in authentication. It is meant for trusted
networks only, and an engine's port must be reachable only by the gateway.

What works: a profile (JSON) names a model, a checkpoint, an engine release and
techniques; `plan` resolves it or says why not; `up` launches the engine
container and checks its release; `probe` checks the engine's declared
behaviour; `serve` runs the gateway, which applies the techniques per request,
passes tool calls through where the engine release declares them for the
model, and reports what it applied; `measure` and `evaluate` measure speed and
multiple-choice accuracy against the gateway or an engine.

The service bundles eight Qwen4-35B-A3B profiles on one RTX 5090.
Four run vLLM. One shares the card
with other services. The dedicated profiles serve text, text with MTP
speculative decoding, or text and images. The [Basalt v0.7.3 text and vision profiles](REFERENCE.md#basalt-on-one-rtx-5090)
use DFlash 2 and an optional answer grammar with a separate Qwen4 pack on a
dedicated RTX 5090. For [single strict calls with the guard](knowledge/api/chat-completions.md#guarded-serial-calls),
disable parallel calls and choose `auto` or `required` according to whether a direct answer is allowed.
For [strict tool arguments](knowledge/api/chat-completions.md#strict-function-arguments),
check the profile's `strict_tool_choice` and `parallel_tool_calls` limits together.
The [Magnitude text and vision profiles](REFERENCE.md#magnitude-on-one-rtx-5090)
run the authenticated native inference server on a dedicated card with
a split NVFP4 GGUF. See [engine selection](knowledge/engines/magnitude.md)
for the request limits and measured workloads.
The design is in [ARCHITECTURE.md](ARCHITECTURE.md);
what is and is not implemented is in [PROJECT.md](PROJECT.md); the commands are
in [REFERENCE.md](REFERENCE.md#service-commands).

Requirements to run the service: Python 3.10 or later (standard library only),
Docker, and a GPU with the NVIDIA container runtime.

## Requirements for the development container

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
