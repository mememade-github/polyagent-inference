# Magnitude integration plan

Magnitude is the third Qwen4 engine target. The gateway currently runs [vLLM](vllm.md) and [Basalt](basalt.md). Magnitude has no registered adapter, probe set or launch profile here.

## Premises

- Evaluate [CLI 0.3.33](https://github.com/magnitudedev/magnitude/releases/tag/%40magnitudedev/cli%400.3.33) on a dedicated RTX 5090 with Qwen4-35B-A3B. The question is whether [tiered MoE storage](https://github.com/magnitudedev/magnitude/tree/7f57385b23d5131e70c17a400fddaa02bd1981d6) makes a larger working set useful within the same latency and quality budgets.
- The [catalog](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/catalog/models.json#L414-L498) and [revision lock](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/catalog/models.lock.json) select a separate NVFP4 GGUF distribution. Compare complete serving configurations. Differences in checkpoint and template can affect the result.

## Options

| Option | Status | Decision test |
|---|---|---|
| Dedicated text profile, one choice, no draft | not tried | Prove cold start, model identity, complete JSON and SSE answers, cancellation and observable errors. |
| Script guard by grammar or token suppression | not tried | Check phase, Unicode and split-byte escapes, exact decoded tool arguments and conflicts with JSON or tool grammars. Declare only the coverage demonstrated. |
| Active tools including strict arguments | not tried | Exercise automatic, required, named and disabled choices, parallel suppression, rejection and truncation in both response modes. Compare a conflicting prompt with constraints on and off. |
| DFlash 2 and images | not tried | Add the relevant drafter or projector only in a separate comparison with the working text profile. Measure memory, correctness and contention. |

## Results

The following are release source and registry observations. No Magnitude model was launched.

- [Docker Hub](https://hub.docker.com/v2/repositories/magnitudedev/magnitude/tags/0.3.33) lists `magnitudedev/magnitude:0.3.33` with index digest `sha256:86a24164d027c624c7094893b8adc6dbcd197f1dfe394b14b3b4b827152dc9a7`. [Docker deployment](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/docs/installation/docker.mdx) shares port 10100 with a browser app. External container clients need a network key. Auto-generation can print the key in startup logs.
- The pinned [file metadata](https://huggingface.co/api/models/magnitudedev/Qwen4-35B-A3B-GGUF/revision/6205f4e2717c518d64219e7e67013b1553b12290?blobs=true) lists two NVFP4 shards totalling 43,887,394,816 bytes. The [planner](../../src/polyagent_inference/core/planner.py#L165-L174) compares a single weight footprint to GPU memory on a GPU profile. Leave fit explicitly unverified until residency is measured. For tiered execution, test the adapter’s VRAM, host memory and storage requirements separately before changing the common fit check. The [store](../../src/polyagent_inference/launch/store.py) fetches one named file or a repository listing. Pointing at the first shard alone would leave the second unverified.
- [Chat validation](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/serving/src/chat.rs#L1044-L1153) accepts `n=1` and only `-100` bias values. General numeric bias remains unsupported. [Admission](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/serving/src/lib.rs#L138-L177) limits simultaneous inference requests to 16. Measure the sustainable concurrency separately.
- The [function parser](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/serving/src/chat.rs#L284-L295) accepts `strict`. The [tool conversion](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/serving/src/chat.rs#L1444-L1477) passes name, description and parameters without that flag. Templates can still constrain calls. [String constraints](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/templates/native/src/templates-support.cpp#L124-L149) can be relaxed. [Response schemas](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/serving/src/chat.rs#L1661-L1681) are best effort. [Preparation](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/inference/engine/chat/src/preparation.rs#L150-L161) rejects a custom grammar alongside a nonempty template grammar. Determine which combinations reach this branch with the actual template.

## Open questions

1. **Can the release serve the pinned files reproducibly?** Pin the container by digest. Mount only the selected model files read-only, register the folder and keep `/data` writable and separate. Verify both SHA-256 values on download, reuse and volume copy. Test missing or corrupt shards. After [health](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/packages/acn/src/server.ts#L733-L743) and version checks, resolve the exact ID from `/inference/v1/models` and require a successful generation after restart.
2. **What belongs in shared code?** Keep release declarations, model ID mapping, template behavior, launch settings and probes in the adapter. Extend the artifact store and volume identity for a named file set. Give engine clients one authenticated destination for JSON, streaming, probes and direct measurement. Use `/inference` as the prefix for `/v1` routes and the server root for `/health`. Restrict credentials to the configured origin and protect launch logs, rendered plans and error messages. Preserve the public API and the existing engines' unauthenticated paths.
3. **Which guarantees survive?** Use the existing planner, explicit incompatibilities and [strict argument checks](../api/chat-completions.md#strict-function-arguments). Replay the caller's original schema through the full client route, check decoded values and the final stream report, and confirm unsupported combinations fail before generation. A narrower schema is a diagnostic control only. Do not disable a requested guard or weaken strictness to obtain a call.
4. **When would this profile be preferable?** Compare with the [dedicated baselines](basalt.md#choosing-between-dedicated-text-profiles) on matched prompts, context and response budgets. Separate cold and warm runs. Record latency percentiles, throughput, VRAM, RAM, storage traffic and paired quality. Test overload and recovery, including what the gateway returns for upstream 503. Publish only the verified operating point and its limits.

## Sources

The source links above pin commit `7f57385b23d5131e70c17a400fddaa02bd1981d6`. See the release's [endpoint list](https://github.com/magnitudedev/magnitude/blob/7f57385b23d5131e70c17a400fddaa02bd1981d6/docs/api/endpoints.mdx) and the project's [measurement method](../operations/measurement.md).
