# Serving Qwen4-35B-A3B

Start with the requested effect. Read its row and follow the [evidence rules](README.md) when a decision changes. For a failed workflow check [execution and delivery](api/chat-completions.md#verifying-tool-outcomes) before changing decoding.

## Requests

| Task | Implementation | Check and limits |
|---|---|---|
| Resolve a [complete request](api/chat-completions.md#what-the-gateway-accepts-today) | [normalize](../src/polyagent_inference/api/normalize.py) → [resolve](../src/polyagent_inference/core/request.py) | [Combination tests](../tests/test_composition.py) and the caller fields in the chosen plan |
| Stream chat and history | [gateway](../src/polyagent_inference/api/chat.py) → [SSE](../src/polyagent_inference/http.py) | [Gateway tests](../tests/test_gateway.py), [stream termination](operations/measurement.md#reading-a-measurement) |
| Preserve the [letter guard](techniques/script-guard.md) with tools | [technique](../src/polyagent_inference/techniques/quality/script_guard.py) → [vLLM mask](../plugins/vllm/src/polyagent_vllm/token_mask.py) or [combined grammar](../src/polyagent_inference/engines/tool_grammar.py) | [Mask](../plugins/vllm/tests/test_token_mask.py) and [grammar](../tests/test_serial_tools.py) tests with [GBNF parser](../REFERENCE.md#verification), [Basalt conflict](engines/basalt.md#guard-and-tool-composition), [serial calls](api/chat-completions.md#guarded-serial-calls) |
| Validate a [strict call](api/chat-completions.md#strict-function-arguments) | [schema](../src/polyagent_inference/api/tool_schema.py) → [decoder](../src/polyagent_inference/api/serial_tools.py) for serial calls → [result](../src/polyagent_inference/api/tool_results.py) | [Strict tests](../tests/test_strict_tools.py), [observed enforcement](api/chat-completions.md#enforcement-observed) |
| Check an agent task | [Runtime operations](api/chat-completions.md#verifying-tool-outcomes) | [Repair and independent checks](api/chat-completions.md#repair-and-retest), [call limits and cell interruption](operations/measurement.md#workspace-execution), [browser](api/chat-completions.md#ordered-observations), [document, MCP or command value](api/chat-completions.md#exact-copies) |
| Analyze a still image | [input](../src/polyagent_inference/api/images.py) → [admission](../src/polyagent_inference/api/bounds.py) | [Slot tests](../tests/test_image_slots.py), [vision controls](operations/measurement.md#vision-and-mixed-traffic) |
| Inspect [log probabilities and choices](api/chat-completions.md#log-probabilities-and-choices-per-engine) | [output probes](../src/polyagent_inference/engines/output_probes.py) | [Per-choice tests](../tests/test_logprobs_and_choices.py) |

## Deployment

Use [service commands](../REFERENCE.md#service-commands). The gateway has no client authentication. Restrict access to trusted clients. [Magnitude setup](../REFERENCE.md#magnitude-on-one-rtx-5090) requires a private engine token.

- [Select a checkpoint](models/qwen4-35b-a3b.md) → [store](../src/polyagent_inference/launch/store.py) and [tests](../tests/test_store.py).
- [Launch and replace the gateway](operations/launch.md) → [Docker](../src/polyagent_inference/launch/docker.py) and [tests](../tests/test_docker.py). Verify the [proxy route](operations/launch.md#gateway-replacement).

| Engine and release evidence | Declarations and probes | Local tests |
|---|---|---|
| [Magnitude](engines/magnitude.md#sources) | [ICN](../src/polyagent_inference/engines/magnitude/v0_3_33.py) · [probes](../src/polyagent_inference/engines/magnitude/probes.py) | [Adapter](../tests/test_magnitude.py) |
| [Basalt](engines/basalt.md#sources) | [Server](../src/polyagent_inference/engines/basalt/v0_7_3.py) · [probes](../src/polyagent_inference/engines/basalt/probes.py) | [Adapter](../tests/test_basalt.py) |
| [vLLM](engines/vllm.md#sources) | [Build](../src/polyagent_inference/engines/vllm/releases/dev499_gf07ca0633.py) · [probes](../src/polyagent_inference/engines/vllm/probes.py) | [Adapter](../tests/test_vllm_adapter.py) |

## Techniques

- [Profile planning](../src/polyagent_inference/core/planner.py) and [planner tests](../tests/test_planner.py). Check [reasoning](techniques/reasoning-policy.md) and [sampling](../src/polyagent_inference/techniques/quality/sampling_preset.py) against the selected guard.
- [Cache precision](techniques/kv-cache-precision.md), [drafting](techniques/speculative-decoding.md) and [speed tests](../tests/test_speed_techniques.py). Compare [text capacity](operations/memory-and-concurrency.md), [long batches](engines/basalt.md#short-requests-after-a-long-batch) and [mixed traffic](engines/magnitude.md#vision-memory-and-mixed-traffic).
- [Measurement method](operations/measurement.md) · [implementation](../src/polyagent_inference/measure/) · [tests](../tests/test_measure.py) · [current decisions](log.md)
