# script_guard

`script_guard` keeps letters of unwanted scripts out of the answer by masking every token that holds one. For Korean answers from Qwen4 the bundled profiles allow Hangul, Latin and Greek in the answer phase; with it on, the product's check counted no letter outside that list in 100 answers, against 1,243 letters in 70 of 100 with it off, at the same speed and with accuracy within noise.

## Premises

- Rule and mask derivation: ARCHITECTURE.md section 4.3 (letters only, after NFKC; the tail rule; 95,944 of 248,077 Qwen4 ids masked for `allow` Hangul, Latin, Greek).
- Qwen4 profiles: `allow` `["hangul", "latin", "greek"]`, phase `answer`, policy `optional`, realized as the vLLM plugin mask ([../engines/vllm.md](../engines/vllm.md)). Examples on Qwen2.5: `forbid` Han, Hiragana, Katakana on llama.cpp and SGLang.
- A token mask cannot stop a banned letter spelled byte by byte through a lead byte it shares with a permitted letter; the `script_count` output check counts what gets through.

## Options

| Option | Status | Basis |
|---|---|---|
| `allow` Hangul, Latin, Greek, answer phase | adopted | results below |
| `forbid` Han, Hiragana, Katakana for Korean answers | tried, not adopted | left 18 of 48 free-text answers with letters of other scripts or symbols and raised Latin words from 5.0 to 9.0 per answer (round 4, scripts outside the repository) |
| The first `allow` tail rule | tried, not adopted | left 125 Hangul syllables and 29 of the 94 compatibility jamo unspellable on the Qwen4 vocabulary; replaced by the rule of section 4.3 |
| GBNF grammar realization (`forbid` only) | adopted | the fallback realization when the mask does not resolve; passed `constraint_script_grammar` on llama.cpp b13043 and the adopted vLLM build; did not bind on SGLang v1.0.0 ([../engines/sglang.md](../engines/sglang.md)) |
| A stateful byte-level guard inside the plugin, meant to close the byte-by-byte path | not tried | needs a design of plugin state across tokens, then the guard-on script count at concurrency 32 |
| `logit_bias` on vLLM | not tried | at most 1024 entries, clamped to ±100, `SOFT` (D4) |
| The mask over tool calls | adopted | calls stay well-formed under the mask; the guard keeps unwanted letters out of the arguments as well (results below) |
| An argument that must hold Chinese or Japanese: the caller switches the guard off for that request (`"polyagent": {"techniques": {"script_guard": false}}`) | adopted | with the guard on such arguments are rewritten, sometimes into a wrong or empty value; switched off, they kept the requested script (results below) |

The regular-expression realization: [../api/chat-completions.md](../api/chat-completions.md).

## Results

Product commands, `qwen4-rtx5090-dedicated-chat`, round 6 (`a8524a1`; [../operations/measurement.md](../operations/measurement.md)):

- `measure` at concurrency 8, 512 tokens, 100 answers: the check counted 0 letters outside the list with the guard on and 1,243 letters in 70 answers with `--without script_guard`; 1,003 against 1,013 tokens per second.
- A text analysis outside the repository (the product keeps no answer text), 96 answers: 0 such letters and 0 replacement characters with the guard on; 467 letters in 55 answers (451 Han) with it off.
- During the concurrency-32 sweep the check counted 1 letter in 1 answer, consistent with the byte-by-byte path; the text was not kept.
- `evaluate` (KMMLU, 500 questions, concurrency 32): 0.718 with `--without script_guard`, against the guard-on run in the table of [../operations/memory-and-concurrency.md](../operations/memory-and-concurrency.md); McNemar p 0.079, within noise.
- SGLang and the Qwen2.5 `forbid` mask: [../engines/sglang.md](../engines/sglang.md).

Tool calls, round 8 ([../operations/measurement.md](../operations/measurement.md)), `qwen4-rtx5090-dedicated-chat` through the gateway, 24 prompts per arm with five tools (8 Korean, 8 English with one asking to keep Greek, 8 asking for Chinese or Japanese in an argument), 1,024 tokens, eight at a time, the profile's sampling (temperature 1.0), one run per arm. Well-formed is structural: HTTP 200, `finish_reason` `tool_calls`, known names, arguments a JSON object with the required keys, no call markup in `content`.

| Arm | Well-formed | Answers with letters outside Hangul, Latin, Greek in the arguments | The gateway's check above 0 |
|---|---|---|---|
| guard on | 23 of 24 (one Korean prompt answered in text, asking for the recipient's number) | 0 | 0 |
| guard switched off per request | 24 of 24 | 9 (all 8 Chinese or Japanese prompts, and one Korean message with `永远是第一位所以` inside) | 9 |

- Guard on, the Chinese or Japanese arguments were rewritten: `" Tokyo"`, a search query of `"'"` (the content lost), `"다나aka (Tanaka-san)"` with romanised Japanese, a note body of `"  1.  1. "`, `"Shanghai"`, a query in Hangul and Vietnamese Latin, English for Chinese, and an event with an empty title and location. Greek (`Ζεύς`) stays allowed.
- Guard switched off, each kept the requested script (`東京`, `北京烤鸭 菜谱`, `田中さん` / `明日よろしくお願いします`, `学习计划`, `上海`, `學而時習之`, `王小明` / `生日快乐！`, `花見` / `大阪城`); the check counted those letters in the arguments (for example 16 for the Japanese message, streamed and not).

## Sources

- ARCHITECTURE.md sections 4.3, 5, 7, 10, 12, 13 (D4).
- Rounds 4, 6 and 8 of [../operations/measurement.md](../operations/measurement.md).
