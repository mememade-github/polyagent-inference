# Current operating decisions

- Size the service for [the actual workload](engines/magnitude.md#matched-dedicated-text-workloads). Include [long batches](engines/basalt.md#short-requests-after-a-long-batch), [vLLM image traffic](operations/vision-profile.md) and [Basalt mixed latency](engines/basalt.md#image-input) where applicable.
- Use a [vision profile](index.md#deployment) for screen captures. Allow for [startup and mixed traffic](engines/magnitude.md#vision-memory-and-mixed-traffic). Include the [Magnitude projector](engines/magnitude.md#image-input) only on its vision profile. Keep [reasoning off with its grammar](engines/magnitude.md#startup-and-request-boundaries).
- Check the complete request with `POST /polyagent/plan`. Distinguish [native tool limits](api/chat-completions.md#tool-choices-honoured) from [guarded serial calls](api/chat-completions.md#guarded-serial-calls).
- Wait for [response completion](api/chat-completions.md#what-the-gateway-accepts-today). Verify [the approved target and receipt](api/chat-completions.md#verifying-tool-outcomes). For [exact copies](api/chat-completions.md#exact-copies), check character eligibility and the entire returned value.
