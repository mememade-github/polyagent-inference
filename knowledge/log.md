# Current operating decisions

- Size the service for [the actual workload](engines/magnitude.md#matched-dedicated-text-workloads). Include [long batches](engines/basalt.md#short-requests-after-a-long-batch) and [image traffic](operations/vision-profile.md) where applicable.
- Check the complete request with `POST /polyagent/plan`. Distinguish [native tool limits](api/chat-completions.md#tool-choices-honoured) from [guarded serial calls](api/chat-completions.md#guarded-serial-calls).
- Wait for [response completion](api/chat-completions.md#what-the-gateway-accepts-today) and verify [arguments and the approved target](api/chat-completions.md#strict-function-arguments) before executing a call.
