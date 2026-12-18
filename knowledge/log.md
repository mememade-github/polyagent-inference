# Current operating decisions

- After [gateway replacement](operations/launch.md#gateway-replacement), verify the worker’s actual proxy route.
- Select capacity by [workload](engines/magnitude.md#matched-dedicated-text-workloads). Account for [long batches](engines/basalt.md#short-requests-after-a-long-batch) and [image traffic](operations/measurement.md#vision-and-mixed-traffic).
- Check the full request with `POST /polyagent/plan`. Preserve the requested [guard and tool choice](api/chat-completions.md#guarded-serial-calls).
- For [agent work](api/chat-completions.md#verifying-tool-outcomes), match the requested operations to approved effects and the received answer. Use [direct delivery](api/chat-completions.md#exact-copies) for an authorized exact copy.
