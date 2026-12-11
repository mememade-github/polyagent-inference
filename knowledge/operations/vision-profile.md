# The vision profile

`qwen4-rtx5090-dedicated-vision-chat` takes the whole card with image input (29.4 GB, 40 sequences, at most 1 request with images at once): text meets the bound up to 40, images at its pixel cap one at a time. The gateway refuses a request with an image beyond that 1 with HTTP 429, because without that bound an image queue grew until the container's memory limit killed the engine core (D35). With 1, under the worst load it allows (one client sending capped images back to back), text at 32 keeps both its first token and its pace within the bound; 2 was tried and not adopted: under two such clients text kept its first token (p99 0.71 s) but not its pace (56 ms per token at p99, against 50).

## Premises

- vLLM `0.35.0rc1.dev499+gf07ca0633` ([../engines/vllm.md](../engines/vllm.md)); checkpoint and its image input: [../models/qwen4-35b-a3b.md](../models/qwen4-35b-a3b.md); one RTX 5090 given to the engine alone; the engine container's memory limit 64 GiB (`memory_gb`).
- Rounds 12, 14 and 15 ([measurement.md](measurement.md)); the latency bound of [measurement.md](measurement.md). The gateway's bound on requests with images in flight and its HTTP 429: ARCHITECTURE.md sections 7 and 8, [../api/chat-completions.md](../api/chat-completions.md).

## Options

| Option | Status | Basis |
|---|---|---|
| `qwen4-rtx5090-dedicated-vision-chat`: 29.4 GB, `parallel` 40, 2 images of at most 4,194,304 pixels, `in_flight` 1 | adopted | round 12 (vision results below): text and a new 256×256 image per request met the bound up to 40 and missed it at 48 (KV cache full); as bundled, after text, small images and 40 requests with two images at the cap each, the lowest free memory was 1,248 MiB (1,218 to 1,264 on the copies, up to 48 running), like the dedicated profile's 1,216; 0 engine error lines |
| The same with 28.0 GB | tried, not adopted | 2,688 to 2,706 MiB left free under every load, about 1.4 GB more margin than needed; KV cache 224,202 tokens against 324,230, so text and small images missed the bound at 32 |
| A `parallel` low enough for images at the cap to meet the bound | tried, not adopted | what ran was concurrency 1 and 2 on the copy with `parallel` 32, not a launch with a lower `parallel`: one capped image alone reached its first token in 0.58 s (p95), two such requests at once missed the bound (p99 1.08 s), and one request with two capped images missed it alone (1.12 s); so no `parallel` makes two capped images at once meet it. A launch with a lower `parallel` was not run. Beside text, what keeps capped images from queueing is the bound on requests with images (round 15, below) |
| `in_flight` 1 on the vision profile | adopted | round 15 (below): the engine stayed up with flat memory, and under its worst case (one caller sending capped images back to back) text at 32 meets both bounds (first token 0.54 s, 35 ms per token at p99) |
| `in_flight` 2 | tried, not adopted | round 15: also up and flat and serves more images (1.4 against 1.1 capped images per second, closed loop), but under its worst case text misses the per-token bound (56 ms against 50) |
| No bound on requests with images | tried, not adopted | the engine core was killed at the container's memory limit (D35) |
| A bound weighted by pixels, or a smaller `--mm-processor-cache-gb` | not tried | today a 256×256 image takes a place like a capped one; would need the same runs per weight |

## Results

Round 12 ([measurement.md](measurement.md); the plugin before the tail rule; image columns above concurrency 2 sent with no bound on requests with images, levels the gateway now refuses): copies at 29.4 GB with `parallel` 32 and 48, then the bundled profile; tokens per second and first-token p95 / p99 in ms, one `measure` run of 128 requests per level, each request with an image of its own (`--image`); in brackets the bundled profile in round 14 with the tail rule, all levels within the bound; two images per request through a script on the product's `Load`:

| Concurrency | text | 256×256 | one image at the cap | two images at the cap |
|---|---|---|---|---|
| 1 | 203; 51 / 55 (200; 52 / 55) | 199; 67 / 70 (196; 68 / 69) | 157; 579 / 627 | 127; 1,122 / 1,122 |
| 2 | | | 245; 615 / 1,084 | 238; 2,080 / 2,080 |
| 4, 8 | | | 346; 1,126 / 2,116 and 430; 4,470 / 5,355 | |
| 16 | 1,500; 128 / 155 (1,491; 135 / 139) | 1,425; 196 / 198 (1,405; 219 / 222) | | |
| 32 | 2,272; 188 / 190 (2,237; 180 / 182) | 2,170; 390 / 391 (2,165; 359 / 360) | | 265; 32,119 / 36,868 |
| 40 | 2,594; 237 / 240 (2,547; 231 / 233) | 2,404; 425 / 427 (2,364; 430 / 431) | | 273; 48,390 / 53,787 |
| 48 (copy) | 2,590; 3,239 / 3,573 | 2,380; 2,273 / 3,387 | | 258; 57,808 / 64,354 |

- Rows 1 to 40 of the text and 256×256 columns and row 40 of the last are the bundled profile; the rest the copies. Weights 23.17 GiB (22.33 text-only), KV cache 321,643 tokens bundled (the dedicated profile's in [memory-and-concurrency.md](memory-and-concurrency.md) at the same budget), engine encoder cache 4,096 tokens (D28). At 48 the engine ran at most 41 requests with 29 waiting at 100 % KV cache.
- `measure --image`, round 15 (a copy with `in_flight` 2; the bundled limit of 1 admits level 1 only, 32 to 64 requests per level): 256×256 at 1 and 2 gave 195 and 348 tokens per second, first-token p99 68 and 116 ms; capped images 155 and 242, p99 579 ms and 1.09 s.
- Images at the cap: on the 28.0 GB copy throughput peaked at 490 tokens per second at 12 and fell above. The same image in every request is served from the engine's caches and gives lower figures: [measurement.md](measurement.md). Memory: once healthy 29,800 MiB used; the first images add about 1 GB (D27), after which no load lowered the free memory further.

Text at concurrency 32 (512 tokens) beside capped 2048×2048 images, a new one each, round 15, one launch as bundled except `in_flight` (a client script on the product's `Load`): open loop, two image requests started per second (128 tokens each); closed loop, as many clients as the limit, each sending its next image when the last ended (16 tokens each). Text first-token and per-token times in ms:

| Image load | text tokens/s | first token p50 / p95 / p99 | per token mean / p99 | images served / refused with 429 | images' first token p99 |
|---|---|---|---|---|---|
| none, 90 s (the first load after `probe`) | 2,242 | 80 / 365 / 399 | 13.7 / 14.8 | – | – |
| limit 1, open loop, 15 min | 1,776 | 79 / 222 / 512 | 17.7 / 20.5 | 315 / 1,485 | 0.71 s |
| limit 1, one client, 10 min | 965 | 87 / 523 / 540 | 32.6 / 35.2 | 677 / 0 | 0.70 s |
| limit 2, open loop, 15 min | 1,499 | 81 / 488 / 568 | 21.0 / 26.2 | 534 / 1,266 | 1.09 s |
| limit 2, two clients, 10 min | 623 | 143 / 608 / 708 | 50.5 / 56.0 | 860 / 0 | 1.22 s |

- 0 errors among text and served images; text first-token p99 per minute stayed within 417 to 713 ms in every run. At most one request waited in the engine; lowest free GPU memory 1,250 MiB; 0 engine error lines.
- The container's anonymous memory rose once from 4.1 to 8.1 GiB over the first eight minutes of images, then stayed at 8.1 to 8.2 GiB through the 52 minutes that followed (shared memory 32.1 GiB throughout): D35.
- The same load with the bound out of effect (`in_flight` 1000): D35, the engine core killed at the memory limit after 12.5 minutes.
- Round 16, the profile as bundled (`in_flight` 1), the gateway-audit tree: while one capped red image request streamed (0.03 to 3.94 s, answer "Colour: Red"), a second image request sent at 1.39 s got HTTP 429 `images_in_flight` with `Retry-After: 1` in 3 ms, and a text request sent at the same moment got HTTP 200 in 0.48 s; all twenty-one probes passed.
- December 11 gateway retest on vLLM `0.35.0rc1.dev499+gf07ca0633`, [run and source](measurement.md). A 2048×2048 red image streamed a correct colour and ended with `[DONE]`. While it streamed, another image received HTTP 429 with `Retry-After: 1` and a text request succeeded. A blue image sent 21 ms after the first stream ended returned HTTP 200 and “Blue”.

## Open questions

- Whether a limit of 3 or more also stays flat, and what it costs text: not run.

## Sources

- Rounds 12, 14 and 15 ([measurement.md](measurement.md)); ARCHITECTURE.md section 13, D27, D28 and D35.
