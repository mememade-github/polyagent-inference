# script_guard

`script_guard` restricts letters with a token mask or a grammar. Only the mask needs the vocabulary. The vLLM mask plugin also needs marker IDs on reasoning models (ARCHITECTURE.md section 6). For Korean answers from Qwen4 the vLLM profiles allow Hangul, Latin and Greek in the answer phase; with it on, the product's check counted no letter outside that list in 100 answers, against 1,243 letters in 70 of 100 with it off, at the same speed and with accuracy within noise. On the adopted vLLM build the plugin's tail rule also closes the byte-by-byte path through the gateway's chat path, for a prompt that ends on a complete character (the two limits are under Premises), at 0.6 to 1.6 % (means of the two runs) of throughput on the bundled profiles (round 13 against round 9).

## Premises

- Rule and mask derivation: ARCHITECTURE.md section 4.3 (letters only, after NFKC; the tail rule for a token's own ending and for a pending shared tail, mask rule version 4; 95,944 of 248,077 Qwen4 ids masked for `allow` Hangul, Latin, Greek).
- vLLM Qwen4 profiles: `allow` `["hangul", "latin", "greek"]`, phase `answer`, policy `optional`, realized as the vLLM plugin mask ([../engines/vllm.md](../engines/vllm.md)). Examples on Qwen2.5: `forbid` Han, Hiragana, Katakana on llama.cpp and SGLang.
- The pending-tail rule needs the vLLM plugin (ARCHITECTURE.md section 6). On SGLang v1.0.0 and llama.cpp b13043 a banned letter can still be spelled byte by byte through a lead byte it shares with a permitted letter; the `script_count` output check counts what gets through on every engine.
- Limits of the tail rule on vLLM (ARCHITECTURE.md section 4.3): a request served with `skip_special_tokens: true` can join a banned letter's bytes across a special token, which the rule treats as ending the tail; the gateway's chat path keeps it `false` on the adopted build (D33). A prompt that ends inside a character whose tail only banned letters can complete is not followed; chat templates end in complete characters.

## Options

| Option | Status | Basis |
|---|---|---|
| `allow` Hangul, Latin, Greek, answer phase | adopted | results below |
| `forbid` Han, Hiragana, Katakana for Korean answers | tried, not adopted | left 18 of 48 free-text answers with letters of other scripts or symbols and raised Latin words from 5.0 to 9.0 per answer (round 4, scripts outside the repository) |
| GBNF for either list on engines without a mask | adopted | [Basalt v0.7.3](../engines/basalt.md) with a grammar in the answer phase. This takes the format slot. For tools or JSON, switch the optional guard off explicitly. |
| Regex or a custom grammar allowing Han only in glosses or reasoning | not tried | Compile for the pinned backend and generate against the real vocabulary. Include compatibility forms, Cyrillic, supplementary Han (Extension B), split bytes and the transition out of reasoning. Check JSON and tool conflicts before replacing the mask. |
| The first `allow` tail rule | tried, not adopted | left 125 Hangul syllables and 29 of the 94 compatibility jamo unspellable on the Qwen4 vocabulary; replaced by the rule of section 4.3 |
| GBNF when a `forbid` mask cannot be planned | adopted | Passed `constraint_script_grammar` on llama.cpp b13043 and the adopted vLLM build. It did not bind on [SGLang v1.0.0](../engines/sglang.md). Switching away from a planned mask requires equivalent coverage (ARCHITECTURE.md section 4.6). |
| The tail rule in the vLLM plugin, a stateless lookback over each row's last three tokens | adopted | closes the byte path on both vocabularies with no permitted letter lost; 0 leaked letters against 89; cost below (results) |
| Banning, after a shared tail, only the tokens that complete a banned letter | not tried | set aside in design because it leaves the model free to enter tails only banned letters complete, which the decoder ends as U+FFFD; deciding it would need the round-11 leak run with it, counting banned letters and U+FFFD |
| `logit_bias` on vLLM | not tried | at most 1024 entries, clamped to ±100, `SOFT` (D4) |
| The mask over tool calls | adopted | calls stay well-formed under the mask; the guard keeps unwanted letters out of the arguments as well (results below) |
| An argument that must hold Chinese or Japanese: the caller switches the guard off for that request (`"polyagent": {"techniques": {"script_guard": false}}`) | adopted | with the guard on such arguments are rewritten, sometimes into a wrong or empty value; switched off, they kept the requested script (results below) |

The regular-expression realization: [../api/chat-completions.md](../api/chat-completions.md).

## Results

### What a zero count means for tools

The gateway counts letters in generated content and argument strings. Check any required exact value after assembling the complete call by choice and tool index and decoding its JSON once. A zero count can accompany a changed value, a literal escape sequence, or an unchanged value represented with JSON escapes. See [llama.cpp](../engines/llamacpp.md#guard-and-tool-arguments) and [Basalt](../engines/basalt.md#guard-and-tool-composition).

The [2026-12-15 MTP run](../operations/measurement.md#runs-cited-by-the-wiki) used `qwen4-rtx5090-dedicated-mtp-chat` with temperature 0, reasoning off, and `Call search_web with exactly this query, verbatim: X`. For `東京`, `大阪城` and `北京烤鸭` the mask yielded `[Tokyo]`, `Osaka Castle` and the literal characters `\u5317\u4eac\u70e4\u9e2d` after decoding. Every count was zero. With the mask off all three values matched the originals. The ordinary and streamed calls agreed. With MTP the byte-path probe found eight banned letters without the tail rule and zero with it in each mode, retaining the jamo. In another request with two choices at temperature 0.1 the first two log-probability alternatives included `中` for both choices while both output counts were zero. Both streamed choices finished before `[DONE]`.

### Earlier comparisons

The [marker preparation run](../operations/measurement.md#runs-cited-by-the-wiki) on the dedicated vLLM profile produced open and close marker IDs 248068 and 248069. All 19 probes passed, including answer-phase and byte-path masks. At temperature zero with reasoning off, the gateway copy request for `ヅㄱ丂` returned that text with two banned letters when the guard was disabled and `DUZZ` with zero when enabled. The enabled guard removed the banned letters and the model changed the answer.

Product commands, `qwen4-rtx5090-dedicated-chat`, round 6 (`a8524a1`; [../operations/measurement.md](../operations/measurement.md)):

- `measure` at concurrency 8, 512 tokens, 100 answers: the check counted 0 letters outside the list with the guard on and 1,243 letters in 70 answers with `--without script_guard`; 1,003 against 1,013 tokens per second.
- A text analysis outside the repository (the product keeps no answer text), 96 answers: 0 such letters and 0 replacement characters with the guard on; 467 letters in 55 answers (451 Han) with it off.
- During the concurrency-32 sweep the check counted 1 letter in 1 answer, consistent with the byte-by-byte path (before the tail rule); the text was not kept.
- `evaluate` (KMMLU, 500 questions, concurrency 32): 0.718 with `--without script_guard`, against the guard-on run in the table of [../operations/memory-and-concurrency.md](../operations/memory-and-concurrency.md); McNemar p 0.079, within noise.
- SGLang and the Qwen2.5 `forbid` mask: [../engines/sglang.md](../engines/sglang.md).

Tool calls, round 8 ([../operations/measurement.md](../operations/measurement.md)), `qwen4-rtx5090-dedicated-chat` through the gateway, 24 prompts per arm with five tools (8 Korean, 8 English with one asking to keep Greek, 8 asking for Chinese or Japanese in an argument), 1,024 tokens, eight at a time, the profile's sampling (temperature 1.0), one run per arm. Well-formed is structural: HTTP 200, `finish_reason` `tool_calls`, known names, arguments a JSON object with the required keys, no call markup in `content`.

| Arm | Well-formed | Answers with letters outside Hangul, Latin, Greek in the arguments | The gateway's check above 0 |
|---|---|---|---|
| guard on | 23 of 24 (one Korean prompt answered in text, asking for the recipient's number) | 0 | 0 |
| guard switched off per request | 24 of 24 | 9 (all 8 Chinese or Japanese prompts, and one Korean message with `永远是第一位所以` inside) | 9 |

- Guard on, the Chinese or Japanese arguments were rewritten: `" Tokyo"`, a search query of `"'"` (the content lost), `"다나aka (Tanaka-san)"` with romanised Japanese, a note body of `"  1.  1. "`, `"Shanghai"`, a query in Hangul and Vietnamese Latin, English for Chinese, and an event with an empty title and location. Greek (`Ζεύς`) stays allowed.
- Guard switched off, each kept the requested script (`東京`, `北京烤鸭 菜谱`, `田中さん` / `明日よろしくお願いします`, `学习计划`, `上海`, `學而時習之`, `王小明` / `生日快乐！`, `花見` / `大阪城`); the check counted those letters in the arguments (for example 16 for the Japanese message, streamed and not).

The tail rule, round 11 ([../operations/measurement.md](../operations/measurement.md)); the old side is the plugin before the tail rule. The server runs used the Qwen4 profiles as they were at `038d2ff`: the dedicated profile with 32 sequences and the MTP profile with 8, where the bundled ones now have 48 and 12.

- Reachability, outside the repository on the tree after the rebase onto `4e6b268`: a walk from no tail over every token the guard permits at each step, with the product's derived mask and tail rule and the plugin's own tail table, on Qwen4 (248,077 tokens) and Qwen2.5 (151,665). Banned letters reachable without the tail rule: 90,858 in `allow` (Hangul, Latin, Greek), 69,609 in `forbid` (Han, Hiragana, Katakana), on both vocabularies; with it 0, and no permitted letter lost (all 11,172 Hangul syllables, 94 compatibility jamo, 52 ASCII letters and 114 Greek letters in `allow`). The plugin's state matched the decoder's pending tail in every reachable state.
- Characters that are not letters and lose their byte-by-byte spelling, Qwen4: 2,994 assigned characters in `allow` (37 of them under e3 80, the 10 Myanmar digits among others; most under f0) and 40 in `forbid` (all under e3). Whole tokens holding them stay open. Tail files: 10.9 KB (`allow`) and 4.5 KB (`forbid`) beside id files that keep their size.
- Leaks, `qwen4-rtx5090-dedicated-chat`, concurrency 32, 2,048 answers per side to 24 prompts that invite Japanese and Chinese; the gateway's check and the product's `script_count` over the full text agreed on both sides:

| | Tail rule | Old plugin |
|---|---|---|
| Banned letters | 0 | 89 in 12 answers: 41 Bopomofo (through e3 84, shared with the Hangul jamo), 35 modifier letters such as ʼ ː ˊ ˋ (through ca, cb), 12 Han (through e3, f0), 1 Canadian syllabic |
| Answers with U+FFFD | 10 (12 characters), kana begun inside Korean or romanised text and dropped, as in `이�마스` | 4 (5 characters) |
| Answers ended at the length limit | 1,676 | 1,683 |

- 200 bundled Korean answers per side: 0 banned letters and 0 U+FFFD on both; 139 and 144 ended at the length limit.
- Cost in the same runs (one launch per side, two kept runs after a first run that was set aside; levels 1, 16, 32 and MTP at 8): about +0.08 ms per token at concurrency 1 and at most about 2 % fewer tokens per second at 16, level at 32 within the spread of the runs. Round 13 below measures the cost on the bundled profiles.

The tail rule on the bundled profiles, round 13 ([../operations/measurement.md](../operations/measurement.md)), the tree after the rebase onto `4e6b268`:

- Leaks, `qwen4-rtx5090-dedicated-chat` (48 sequences), concurrency 48, 2,048 answers to round 11's prompts: 0 banned letters in every script, by the gateway's check and by `script_count` over the full text; 11 answers with U+FFFD (16 characters, none at the end); 1,676 ended at the length limit.
- The forced byte path at temperature 1.0 sent to the engine, 200 answers per arm: with MTP (`qwen4-rtx5090-dedicated-mtp-chat`, 12 sequences, concurrency 12) all 200 `アアアアアアアア` with the id mask alone and all 200 `ㄱㄱㄱㄱㄱㄱㄱㄱ` with the tail rule; in that window the engine logged 3,021 drafted and 1,739 accepted tokens. With `n` 2 on the dedicated profile, 100 requests per arm at concurrency 8: 200 choices each, every control choice `アアアアアアアア`, every choice with the rule `ㄱㄱㄱㄱㄱㄱㄱㄱ`; the two choices of a request were the same text.
- Cost against round 9 (the same bundled profiles, the same `measure` code and options, the plugin before the tail rule; one launch per side, two runs each, tokens per second):

| Profile, concurrency | Round 9 | Round 13 | Per-token mean |
|---|---|---|---|
| dedicated, 1 / 16 / 32 / 48 | 203, 203 / 1,554, 1,556 / 2,385, 2,401 / 2,748, 2,762 | 200, 200 / 1,543, 1,549 / 2,378, 2,372 / 2,722, 2,734 | +0.07 ms at 1; −0.05 to +0.12 ms at 16 to 48 |
| MTP, 1 / 8 / 12 | 273, 273 / 1,200, 1,202 / 1,574, 1,558 | 269, 268 / 1,192, 1,194 / 1,553, 1,558 | +0.06 ms at 1; +0.03 ms at 8 and 12 |

  Throughput is 0.6 to 1.6 % (means of the two runs) lower. Except at MTP 12, the gap is larger than the spread within one launch; how much launches differ from each other was not measured. First-token p99 was at most 6 ms above round 9's higher run at any level (MTP at 1: 64 and 60 against 58 and 58 ms).
- With an image, round 14 (`qwen4-rtx5090-dedicated-vision-chat` as bundled, 40 sequences): 200 requests at concurrency 40 through the gateway, each a new 256×256 image and one of round 11's prompts inviting Japanese or Chinese, 512 tokens: 0 banned letters by `script_count` over the full text and by the gateway's check, 0 errors, 113 ended at the length limit; the probe `token_mask_byte_path` passed on that launch.
- Not observed: a join across a special token in a live answer (D33); individual draft rows (D32); more than one choice per request under MTP.

## Sources

- ARCHITECTURE.md sections 4.3, 5, 6, 7, 10, 12, 13 (D4, D31 to D34).
- Rounds 4, 6, 8, 9, 11, 13 and 14 of [../operations/measurement.md](../operations/measurement.md).
