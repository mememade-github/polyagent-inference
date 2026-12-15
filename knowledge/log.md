# Knowledge log

## [2026-12-15] ingest | Qwen4 engine selection

Use [vLLM or Basalt](engines/basalt.md#choosing-between-dedicated-text-profiles) for current deployments. Apply the [tool and response guarantees](api/chat-completions.md#strict-function-arguments) for the selected profile. The third target, [Magnitude](engines/magnitude.md), needs a verified launch and workload comparison before selection.
