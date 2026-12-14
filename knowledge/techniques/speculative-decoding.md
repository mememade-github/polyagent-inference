# speculative_decoding

`speculative_decoding` drafts tokens with the checkpoint's prediction head (`mtp`) or from n-gram matches in the text so far (`ngram`). [Basalt v0.7.3](../engines/basalt.md) uses the pack’s DFlash 2 block drafter (`dflash2`, seven draft tokens, B4) by default in the dedicated profile. On vLLM with Qwen4 and one RTX 5090, MTP with one draft token is the fastest choice for one request at a time on a card the engine has to itself, at the cost of a smaller KV cache; n-gram drafting pays only when the answer copies long spans of the prompt.

## Premises

- vLLM `0.35.0rc1.dev499+gf07ca0633`, `--speculative-config` (D9, D17, D18; the `Speculation` row of ARCHITECTURE.md section 5). The token-mask plugin follows at most 8 draft tokens per step (ARCHITECTURE.md section 6).
- Qwen4 profiles with a reasoning budget of 256 and `script_guard` on unless stated. `measure` prompts are the bundled Korean prompts; "copy-heavy" is a 1,500-character passage returned with three words replaced.

## Options

| Option | Status | Basis |
|---|---|---|
| MTP, one draft token, whole card, `parallel` 12 | adopted | `qwen4-rtx5090-dedicated-mtp-chat`: fastest at concurrency 1 and 8, within the bound up to 12; at 16 its KV cache is full and requests wait (round 9, [../operations/memory-and-concurrency.md](../operations/memory-and-concurrency.md)) |
| MTP within the shared card's 26.0 GB | tried, not adopted | does not start: `ValueError: No available memory for the cache blocks` (D9) |
| MTP with 16 or 32 sequences | tried, not adopted | its smaller KV cache ran 12 to 13 requests at once, the rest queued (D17; round 9) |
| MTP, two draft tokens | tried, not adopted | no faster than one (D17) |
| MTP, three draft tokens (with `index_share_for_mtp_iteration`) | not tried | a launch at 29.0 GB; then `measure` at concurrency 1 and 8 against one token |
| n-gram, 4 tokens, 5-token window, for general chat | tried, not adopted | slower on ordinary chat, with about half the KV cache (results) |
| n-gram for copy-heavy output (edit a given text) | tried, not adopted | pays only on such output (results); no bundled profile carries it, a profile for that traffic would |
| Method `suffix` (V7) | not tried | a declaration from the build's source, a launch, `measure` on repetitive output |
| Adaptive verification, a quantized draft output layer | not tried | not among the facts read for this build; a source check first |
| A draft model | not tried | not implemented (ARCHITECTURE.md section 10); whether the build can attach one to Qwen4 is unchecked |

## Results

- MTP profile (round 6, `a8524a1`, product commands): per-position acceptance 0.756; KMMLU against the dedicated profile without MTP (both in the memory page's table): McNemar p 0.135, within noise. Speed and memory in [../operations/memory-and-concurrency.md](../operations/memory-and-concurrency.md).
- MTP weights and the profile's KV cache: [../operations/memory-and-concurrency.md](../operations/memory-and-concurrency.md).
- MTP with tool calls (round 8, product commands, `qwen4-rtx5090-dedicated-mtp-chat` launched with the `qwen4` tool-call parser): all fourteen probes passed, the five tool probes included; through the gateway `auto`, `required` and a streamed call each gave a parsed call. The engine logged that it set 2,048 scheduled tokens per step from the speculative decoding settings (D25).
- n-gram through the product (round 5, earlier guard rule; dedicated profile with `ngram` added): KV cache 200,083 tokens, against the dedicated profile's in the memory page. Copy-heavy, 2,048 tokens, 24 requests: 385 / 1,654 tokens per second at concurrency 1 / 8 against 202 / 1,088 without (1.9 and 1.5 times); per-position acceptance 0.28 to 0.24. Ordinary chat at 8: 773 against 995 tokens per second; acceptance about 0.01. All nine probes passed with it.
- n-gram without reasoning (round 4, scripts outside the repository): D18.

## Sources

- ARCHITECTURE.md sections 5, 6, 10, 13 (D9, D17, D18, D25, V7).
- Rounds 4 to 6 and 8 of [../operations/measurement.md](../operations/measurement.md).
