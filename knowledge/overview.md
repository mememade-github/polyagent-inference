# Overview

Polyagent Inference is a local LLM service: an OpenAI-compatible gateway in front of one inference engine ([vLLM](engines/vllm.md) or [Basalt](engines/basalt.md)) that holds one model. The service fixes neither model nor engine; a profile names both, and techniques add speed and quality elements that each engine release can or cannot carry. This page holds the premises that shape decisions across the wiki.

## Premises

- **Purpose.** Serve a caller's chat request through a standard API, apply per-model optimizations (for example a token mask, a reasoning budget, speculative decoding) and report what was applied. The design is ARCHITECTURE.md sections 1 to 12.
- The [Basalt v0.7.3 text profile](engines/basalt.md) serves a separate Qwen4 pack. See [the operating points](engines/basalt.md#choosing-between-dedicated-text-profiles) for when to use it.
- **Target served configuration.** Qwen4-35B-A3B (NVFP4 W4A16 checkpoint) on vLLM `0.35.0rc1.dev499+gf07ca0633`, one NVIDIA RTX 5090 (31.8 GB on the profile's scale), with Korean answers as the target of `script_guard` (the profiles' `allow` list) and of the bundled `measure` prompts. See [models/qwen4-35b-a3b.md](models/qwen4-35b-a3b.md) and [engines/vllm.md](engines/vllm.md).
- [Magnitude 0.3.33](engines/magnitude.md) serves the split NVFP4 GGUF on a dedicated card. Use the native endpoint with a private token.
- **The card.** One RTX 5090. Either shared with two small services (profile `qwen4-rtx5090-chat`, 26.0 GB) or given to the engine alone (the dedicated profiles). See [operations/memory-and-concurrency.md](operations/memory-and-concurrency.md).
- **Trust.** No authentication; trusted networks only; an engine port is reachable by the gateway alone (ARCHITECTURE.md section 11).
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
