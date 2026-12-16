# Knowledge log

## [2026-12-16] apply | [Guarded serial calls](api/chat-completions.md#guarded-serial-calls)

Check the full request before deployment. Check native tool limits separately from guarded serial calls on the two grammar profiles. Use [unambiguous JSON](api/chat-completions.md#what-the-gateway-accepts-today) and require every requested choice to finish before accepting the response. Require [string arguments](api/chat-completions.md#strict-function-arguments) and normal stream completion even for non-strict tools. Validate execution policy separately.

## [2026-12-16] maintain | Evidence for operating decisions

Use the [retention criteria](README.md) when replacing an operating point or retiring a release.

## [2026-12-15] ingest | Qwen4 engine selection

Choose a dedicated profile by [workload and request limits](engines/magnitude.md). Use the vLLM build for [strict path patterns](api/chat-completions.md#strict-value-constraints) with serial calls. Verify the target values before executing a tool.
