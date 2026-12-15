# Where to add a serving feature

Decide first when the decision takes effect. Select a checkpoint and a process at launch, translate the caller's constraint for each request and install worker code only for a rule that must run during decoding. A router can select a replica but the chosen process still has to enforce the rule.

## Premises

- [Current deployment](../overview.md) and [API scope](../api/chat-completions.md#scope-of-other-endpoints). The unit of compatibility is a release, family, artifact and profile, including the parser and sampling backend.
- This is a source comparison. The other projects below have no benchmark or compatibility result here. The B, V, D, S and L references are in [ARCHITECTURE.md section 13](../../ARCHITECTURE.md). V refers to the v0.35.0 source survey. Use D and the [served build](../engines/vllm.md) for Qwen4.

## Options

| Option | Status | Basis |
|---|---|---|
| Declare a primitive, choose a realization at planning time and reject an unsupported combination before sending it | adopted | [Planner](../../src/polyagent_inference/core/planner.py) and [request checks](../../src/polyagent_inference/api/chat.py). See [script guard](../techniques/script-guard.md) for the mask and grammar tradeoff. |
| Replace the adapter with a common parameter map or forward native fields | not tried | Replay the same calls with a missing field, an unknown field and mutually exclusive constraints. Compare the wire request, the refusal and generated text, including streamed tools. A silent drop fails this test. |
| Embed an engine in the gateway or introduce an RPC worker | not tried | Require an operation the existing HTTP path cannot carry. Test cancellation, worker failure and independent upgrade of two releases with incompatible dependencies. |
| Install an HTTP plugin to expose a new operation | not tried | Start with a caller and a release providing the operation. Verify routes with the plugin absent and present and the generation result in both cases. |
| Replace profile startup with a scheduler, model swap or live adapter load | not tried | Switch between two models under load. Measure cold starts and peak memory, verify active streams complete against the old weights and repeat probes before dispatch to the new process. Keep management requests separate from chat. |
| Split a model across devices or use replicas with cache-aware routing | not tried | Compare tensor and pipeline splits, independent replicas and data parallelism on the same cards. Replay shared prefixes and unrelated prompts separately. Record first-token latency, total throughput, eviction, device and host memory including any shared embedding tables. Check request isolation before sharing prefixes across callers. |
| Change cache policy, sampler backend or speculative method | not tried | For the additional settings below, run the same workload with each change alone. Repeat the constraints, tools, byte-split and log-probability probes alongside the [paired measurements](measurement.md). See [tested speculation settings](../techniques/speculative-decoding.md). |

## Results

### What each engine can change

- **vLLM v0.35.0.** Start with [`vllm serve`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/api_server.py). [`build_app`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/launchers/app.py) and [endpoint plugins](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/plugins/endpoint_plugins/interface.py) concern the HTTP process. A [batch logits processor](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/custom_logitsprocs.md) loads with the worker and takes request data through `vllm_xargs` (V1–V5). Check the runner before reusing a processor from before the [v0.34.0 removal of Model Runner V1](https://github.com/vllm-project/vllm/releases/tag/v0.34.0). Check the [GGUF plugin prerequisite](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/quantization/gguf.md) separately from quantization. [Engine arguments](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py) cover prefix caching, LoRA and parallelism. The [speculative configuration](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/speculative.py) distinguishes lookup, suffix, MTP and separate drafts. A configuration name does not establish a compatible checkpoint (V14).
- **Magnitude 0.3.33.** Keep [model discovery, context and the native route](../engines/magnitude.md) in the adapter. Use the shared file set and authenticated HTTP destination for new variants.
- **Basalt v0.7.3.** Check [the pack, launch flags and request conflicts](../engines/basalt.md) together. A different pack for the same family changes the tokenizer source and the memory calculation.

### Which responsibility to reuse

| Need | Source example and decision |
|---|---|
| Register a model for particular engines | Xinference v5.0.0 separates [LLM lifecycle](https://github.com/xorbitsai/inference/blob/v5.0.0/xinference/model/llm/core.py), [family specifications](https://github.com/xorbitsai/inference/blob/v5.0.0/xinference/model/llm/llm_family.py) and [vLLM request translation](https://github.com/xorbitsai/inference/blob/v5.0.0/xinference/model/llm/vllm/core.py). Keep model traits distinct from release-specific ways of satisfying them. Recheck any guided JSON translation against the target version. |
| Isolate a runtime | LocalAI v5.0.0 has a [gRPC backend interface](https://github.com/mudler/LocalAI/blob/v5.0.0/backend/backend.proto) and [vLLM grammar conversion](https://github.com/mudler/LocalAI/blob/v5.0.0/backend/python/vllm/backend.py). KServe v0.21.0 [starts an engine in Python](https://github.com/kserve/kserve/blob/v0.21.0/python/huggingfaceserver/huggingfaceserver/vllm/vllm_model.py). Triton's [vLLM backend v24.08](https://github.com/triton-inference-server/vllm_backend/blob/v24.08/src/model.py) reads model configuration and sampling parameters. Choose where to load dependencies and where request semantics are checked independently. |
| Describe or supervise a launch | [GPUStack v2.3.1](https://github.com/gpustack/gpustack/blob/v2.3.1/gpustack/worker/backends/base.py) has a backend server class, [Ollama v0.40.21](https://github.com/ollama/ollama/blob/v0.40.21/docs/modelfile.mdx) a Modelfile, [llama-swap v280](https://github.com/mostlygeek/llama-swap/blob/v280/README.md) commands per model and [OpenLLM v0.6.30](https://github.com/bentoml/OpenLLM/blob/v0.6.30/README.md) a model repository. A launch recipe still needs an observable test of the model and template it started. |
| Map a request or route traffic | [LiteLLM v1.113.0](https://github.com/BerriAI/litellm/blob/v1.113.0/litellm/llms/hosted_vllm/chat/transformation.py) transforms hosted vLLM chat parameters. [vLLM production stack 0.1.14](https://github.com/vllm-project/production-stack/blob/vllm-stack-0.1.14/src/vllm_router/routers/routing_logic.py) defines routing and [vLLM Router 6c23542](https://github.com/vllm-project/router/blob/6c23542b6aff4200d652b7f2afd125ebeccfb80b/README.md) describes cache-aware selection. Verify request semantics independently of which replica received the request. |

### Checks before reusing a translation

- LocalAI v5.0.0 [declares both `LogitBias` and `Grammar`](https://github.com/mudler/LocalAI/blob/v5.0.0/backend/backend.proto#L338-L343). Its [vLLM sampling map](https://github.com/mudler/LocalAI/blob/v5.0.0/backend/python/vllm/backend.py#L560-L606) omits `LogitBias`. A [separate branch](https://github.com/mudler/LocalAI/blob/v5.0.0/backend/python/vllm/backend.py#L789-L799) translates a nonempty `Grammar` into JSON or grammar when guided decoding is available. Xinference v5.0.0 [builds a new configuration](https://github.com/xorbitsai/inference/blob/v5.0.0/xinference/model/llm/vllm/core.py#L2461-L2570) that translates JSON formats but leaves out `logit_bias` and `logits_processors`. [After this selection](https://github.com/xorbitsai/inference/blob/v5.0.0/xinference/model/llm/vllm/core.py#L2964), a [compatibility branch](https://github.com/xorbitsai/inference/blob/v5.0.0/xinference/model/llm/vllm/core.py#L3055-L3071) removes keys outside the installed `SamplingParams` signature and logs a warning. An absent warning cannot confirm delivery of a key filtered earlier. Trace each constraint to the worker and check the caller's response when it cannot be applied.

## Sources

The linked tags and commits identify the files compared. [Launch](launch.md) covers checks on a running engine. [Measurement](measurement.md) identifies which profiles and engine versions have actually run.
