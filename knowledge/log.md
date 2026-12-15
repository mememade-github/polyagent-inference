# Knowledge log

## [2026-12-15] ingest | Qwen4 engine selection

Use [vLLM or Basalt](engines/basalt.md#choosing-between-dedicated-text-profiles) for current deployments. Use the vLLM build for [strict path patterns](api/chat-completions.md#strict-value-constraints) and serial calls. Verify the target values before executing a tool. The third target, [Magnitude](engines/magnitude.md), needs a verified launch and workload comparison before selection.
