# Serving Qwen4-35B-A3B

Choose a profile for one RTX 5090. Each profile selects a checkpoint and an engine release. Restrict the engine and gateway to trusted clients. The gateway has no client authentication. [Magnitude](../REFERENCE.md#magnitude-on-one-rtx-5090) also requires a private engine token.

## Deployment

- [Choose the checkpoint](models/qwen4-35b-a3b.md) and compare [dedicated text workloads](engines/magnitude.md#matched-dedicated-text-workloads).
- Check the release limits for [vLLM](engines/vllm.md), [Basalt](engines/basalt.md) or [Magnitude](engines/magnitude.md).
- Size [text concurrency and memory](operations/memory-and-concurrency.md) and check [Basalt after long batches](engines/basalt.md#short-requests-after-a-long-batch).
- For images, compare [vision memory and mixed traffic](engines/magnitude.md#vision-memory-and-mixed-traffic). Check [vLLM admission](operations/vision-profile.md), [Basalt latency](engines/basalt.md#image-input) or the [Magnitude projector](engines/magnitude.md#image-input).
- Check [storage and launch conditions](operations/launch.md) before running the [service commands](../REFERENCE.md#service-commands). Verify the proxy route after [replacing a gateway](operations/launch.md#gateway-replacement).

## Requests

Check [chat fields](api/chat-completions.md), [native tool choices](api/chat-completions.md#tool-choices-honoured), [guarded calls, required proposals and repeated checks](api/chat-completions.md#guarded-serial-calls) and [strict arguments](api/chat-completions.md#strict-function-arguments).
Verify [ordered workspace steps, full listings, browser targets, repeated observations, repair budgets and receipt checks](api/chat-completions.md#verifying-tool-outcomes) and choose [direct delivery of documents, MCP strings or inline and paged command output](api/chat-completions.md#exact-copies) according to the required fidelity. Check the limits of [reusing reasoning on Magnitude](engines/magnitude.md#reusing-reasoning).

## Techniques

- Choose [letter restrictions](techniques/script-guard.md), [reasoning budgets and grammar compatibility](techniques/reasoning-policy.md), [drafting](techniques/speculative-decoding.md) and [KV cache precision](techniques/kv-cache-precision.md).
- [Measure speed and accuracy](operations/measurement.md) against a control with the same inputs.

See [implemented scope](../PROJECT.md), [design and engine facts](../ARCHITECTURE.md#13-engine-facts), [current decisions](log.md) and [evidence rules](README.md).
