# Overview

Polyagent Inference serves local language models through an OpenAI-compatible gateway. A profile selects one model and one engine. Each engine release declares the techniques and request combinations it can carry.

## Premises

- **Purpose.** Serve a caller's chat request through a standard API, apply per-model optimizations (for example a token mask, a reasoning budget, speculative decoding) and report what was applied. The design is ARCHITECTURE.md sections 1 to 12.
- The [Basalt v0.7.3 text profile](engines/basalt.md) serves a separate Qwen4 pack. See [the operating points](engines/basalt.md#choosing-between-dedicated-text-profiles) for when to use it.
- **Target served configuration.** Qwen4-35B-A3B (NVFP4 W4A16 checkpoint) on vLLM `0.35.0rc1.dev499+gf07ca0633`, one NVIDIA RTX 5090 (31.8 GB on the profile's scale), with Korean answers as the target of `script_guard` (the profiles' `allow` list) and of the bundled `measure` prompts. See [models/qwen4-35b-a3b.md](models/qwen4-35b-a3b.md) and [engines/vllm.md](engines/vllm.md).
- [Magnitude 0.3.33](engines/magnitude.md) serves the split NVFP4 GGUF on a dedicated card. Use the native endpoint with a private token.
- **The card.** One RTX 5090. Either shared with two small services (profile `qwen4-rtx5090-chat`, 26.0 GB) or given to the engine alone (the dedicated profiles). See [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md).
- **Trust.** The gateway has no built-in client authentication. Use trusted networks and restrict access to the engine. [Magnitude](../REFERENCE.md#magnitude-on-one-rtx-5090) requires a separate engine token.
- **Evidence rule.** A statement about an engine names its release and rests on that release's documentation or on an observed run (the project rule). A technique is accepted on a measured difference against a control run with it switched off ([operations/measurement.md](operations/measurement.md)).
- **Licences.** The repository is public (MIT). KMMLU, the accuracy benchmark used, is CC-BY-ND-4.0: its name and scores only, never its questions.

## Options

| Option | Status | Basis |
|---|---|---|
| Technique-shaped abstraction (technique, primitive, engine adapter, planner) | adopted | The same script policy uses a token mask on the adopted vLLM build and an answer grammar on Basalt v0.7.3 (ARCHITECTURE.md section 2). |
| One engine process per profile, the gateway routing by `model` | adopted | ARCHITECTURE.md section 6 and [alternatives for launch, translation and routing](operations/extension-options.md) |
| Several engine calls per request (regenerate after a failed check, best-of-n) | not tried | not possible in this design (ARCHITECTURE.md section 7); needs a gateway operation that issues engine calls |

Tool calling: [api/chat-completions.md](api/chat-completions.md). Changing the weights: [models/qwen4-35b-a3b.md](models/qwen4-35b-a3b.md).

## Results

Compare the [vLLM text profiles](operations/memory-and-concurrency.md), [vision profile](operations/vision-profile.md) and [Basalt text profile](engines/basalt.md#choosing-between-dedicated-text-profiles) at their tested operating points.

## Sources

- [Design](../ARCHITECTURE.md), [implemented scope](../PROJECT.md) and [operating commands](../REFERENCE.md#service-commands).
