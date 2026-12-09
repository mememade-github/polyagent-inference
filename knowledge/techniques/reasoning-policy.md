# reasoning_policy

`reasoning_policy` sets the reasoning effort, a reasoning token budget, or both, as defaults a caller can override. On Qwen4 a budget is what makes reasoning usable for short answers: without one many answers never finish, and with 256 tokens every answer finished and multiple-choice accuracy was well above reasoning off. The bundled Qwen4 profiles use a budget of 256.

## Premises

- vLLM `0.35.0rc1.dev499+gf07ca0633`: the budget becomes `thinking_token_budget` (D13); effort becomes `reasoning_effort`, and the Qwen4 parser turns thinking off for `none` (D5).
- How a caller's `reasoning_effort` combines with the policy: ARCHITECTURE.md section 10.
- Qwen4 profiles: `{"budget": 256}`, policy `default`. KMMLU, 500 questions, temperature 0 unless stated.

## Options

| Option | Status | Basis |
|---|---|---|
| Budget 256 | adopted | within noise of 128 and 512, well above 64 and reasoning off, faster than 512 (results) |
| Budget 64 | tried, not adopted | significantly lower accuracy (results) |
| Budget 128 | tried, not adopted | lower, within noise (results) |
| Budget 512 | tried, not adopted | higher, within noise, and slower (results) |
| Budget 1024 | tried, not adopted | D13 (round 4); not compared with 256 in a paired run |
| Reasoning without a budget | tried, not adopted | answers left unfinished at the length limit (D13) |
| Reasoning off (`effort` `none`) as the default | tried, not adopted | significantly lower accuracy (results); a caller can still ask for it |
| Effort levels other than `none` and `high` | not tried | a profile per level and a paired `evaluate` |

A reasoning budget on llama.cpp: [../engines/llamacpp.md](../engines/llamacpp.md).

## Results

- Budget sweep with the product's `evaluate` (round 5 of [../operations/measurement.md](../operations/measurement.md), earlier guard rule; `qwen4-rtx5090-dedicated-chat`, concurrency 32, guard on), each against budget 256 at 0.722 (its repeat is on the measurement page): 64 0.650 (McNemar p 1.1e-4), 128 0.698 (p 0.19; one request of this run failed), 512 0.748 (p 0.13), reasoning off 0.582 (p 7.6e-10). The runs took 22, 33, 48 and 69 s for 64, 128, 256 and 512, and 6 s with reasoning off.
- Engine called directly (round 4, scripts outside the repository): reasoning off, no budget, budget 256 and budget 1024: D13.
- Probe `reasoning_budget`, and effort through the gateway: the `ReasoningBudget` and `Reasoning` rows of the declaration table in ARCHITECTURE.md section 5.

## Sources

- ARCHITECTURE.md sections 5, 10, 13 (D5, D13, L5).
- Rounds 4 and 5 of [../operations/measurement.md](../operations/measurement.md).
