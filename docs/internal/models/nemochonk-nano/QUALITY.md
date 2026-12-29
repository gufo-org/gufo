# NemoChonk-Nano-95B-A7B quality

As of December 19, 2026, Unsloth UD-Q4_K_XL (revision `25d0e957`) with its
MTP Q8_0 sidecar, gfx1151.

## Logits against a near-F32 reference

`nemochonk_nano_oracle` teacher-forces 3,200 tokens and compares every row's
full-vocabulary distribution with a dump from the same build at F16 hi + lo
activations (`kF16x2`, near F32):

| Implementation | Mean KL against the reference |
| --- | ---: |
| Gufo production (F16 activations into the matrix cores) | 4.26e-4 |
| llama.cpp CPU, same GGUF and tokens | 7.9e-4 |

Summation order alone moves KL against llama.cpp by about 4e-4, so llama.cpp
differences below 2e-4 are noise. An earlier exact F32 Gufo engine (lossless
Q8_0/MXFP4 repacks, BF16 router) measured mean KL 8.2e-4 and 97.7% top-1
agreement against llama.cpp CPU on 256 Wikipedia tokens.

The tokenizer matches `llama-tokenize` on a 4,447-token mixed document.

## Vision against the official checkpoint

As of December 26, 2026, the reference is `encode` of
`tests/oracle/nemochonk_vision_reference.py`, the fork's graph in PyTorch on
the CPU, in FP32 and over the mmproj's weights, which equal the official
checkpoint's. It reads Gufo's pixels, which are bit-exact with
mistral-common's for PNG. Relative L2 distance of the output rows, with the
official BF16 arithmetic as the control:

| Image | Rows | Official BF16 | Before | Now |
| --- | ---: | ---: | ---: | ---: |
| 7 × 5 | 1 | 2.8% | 5.4% | 0.1% |
| Texture 1,540 × 28 | 55 | 14.0% | 10.4% | 0.6% |
| Photo 224 × 224 | 64 | 22.8% | 28.9% | 1.5% |
| Photo 448 × 336 | 192 | 8.9% | 10.6% | 0.9% |
| Receipt 400 × 600 | 330 | 12.1% | 13.4% | 1.2% |
| Photo 640 × 480 | 414 | 13.8% | 16.6% | 3.2% |
| Photo 1,024 × 683 | 925 | not run | 33.0% | 8.1% |
| Photo 1,024 × 1,024 | 1,369 | not run | 19.9% | 3.2% |
| Photo 1,920 × 1,080 | 1,705 | not run | 17.7% | 2.9% |
| Checker 1,900 × 1,200 | 1,925 | not run | 10.1% | 1.0% |
| Photo 4,032 × 3,024 | 2,310 | not run | 18.0% | 3.3% |
| Photo 1,540 × 1,540 | 3,025 | not run | 17.0% | 1.4% |
| Noise 1,540 × 1,540 | 3,025 | not run | 9.4% | 0.5% |

"Before" is Gufo `12fc67413`, whose residual and activations were BF16. The
difference moves greedy replies, so the encoder was also compared on its
answers, UD-Q4_K_XL with MTP and `reasoning_effort` `low`:

| Test | Before | Now |
| --- | ---: | ---: |
| 200 images with known answers: small text, counting, grids, tables, a label in noise | 0.954 | 0.956 |
| 60 prompts of 4 to 9 drawn images, all described right | 60 | 60 |
| 120 prompts of 5 to 9 shapes and photos, a description missing | 4 | 3 |
| 300 images of four small codes, codes read right of 1,200 | 1,076 | 1,065 |
| 900 more of these images, codes read right of 3,600 | 3,327 | 3,330 |

On the first 300 images, main alone read 11 codes and the new encoder alone 5
(replies cut at the token limit left out), which chance explains (sign test
p = 0.21) but a small loss would too. The 900 images were made to decide it:
15 codes to 15, and 26 to 29 with the cut replies.

`nemochonk_nano_vision_kernels_test` compares every kernel with FP64 loops,
including activations beyond FP16's range.
`nemochonk_nano_vision_check --together` checks that an image keeps its bits
when it is encoded with others, with yields or after a cancelled encode.
Images of one colour, checkerboards of 1, 14 and 28 pixels, noise and extreme
shapes give finite rows.

Greedy answers about three images, and to a second question on each, are the
same with and without MTP, and the second turn reuses the whole first prompt.
As of December 20, 2026, a JPEG decoded by Gufo instead of Pillow moves the
rows of a 420 × 300 pattern by 10%.

## Streamed experts

As of December 20, 2026, the oracle's 3,200-token dump with streamed experts
is identical (md5) for an 8 GB and a 27 GB expert cache and for 333- and
4,096-row passes. It equals a resident dump with the scale fold off. Against
the default resident dump it measures mean KL 3.7e-4 and 98.9% top-1
agreement, below the 4.26e-4 that production measures against the near-F32
reference. With every expert cached, 512 streamed decode steps equal
resident ones bit for bit.

## Invariants

These hold for every change and are rechecked before each commit:

- **Chunk invariance.** The oracle's output dump (md5) is identical for
  prompt passes of 333 and 16,384 rows. Every prompt pass, including
  one-token chunks, runs the same kernels.
- **Speculative equals autoregressive.** `nemochonk_nano_spec_check` decodes
  greedily at depth 3 after 8,000- and 30,000-token prompts: MTP output equals
  AR output, and the drafts after one 32,768-row pass equal the drafts after
  512-row passes.
- **Batched equals alone.** `nemochonk_nano_batch_check` decodes 2 to 16
  sessions together, one token a pass and with drafts, and compares each
  session with its own run bit for bit.
- **Screened equals whole.** Tokens picked from the screened output head and
  their logits equal the whole head's in `nemochonk_nano_spec_check`. The
  screen's bound is a probability: a row that reaches the maximum is missed
  with a chance of at most 2^-50.
- **Cache restore.** `nemochonk_nano_cache_test` restores snapshots, in-pass
  checkpoints and prefix reuse and compares each continuation with an
  uncached run bit for bit. `nemochonk_nano_restore_test` restores a whole
  prompt into a session that held another one, through the runner: tokens and
  drafts, sampled and greedy, equal those of the session that ran the prompt.

## Benchmark runs

The generated Strix Halo tables in [BENCHMARKS.md](BENCHMARKS.md) come from one
`tools/bench/bench-model.py` run on December 24, 2026: Gufo `722812fb`
(binary SHA-256 `2493722d`), Unsloth revision `25d0e957`, `performance`
platform profile, GPU at 38 to 41 °C at the start of each table. On the mixed
text, greedy MTP output equals AR output at all 11 depths; every multi-user
completion, on both texts, equals its one-user AR reference. At depth 0 and with one user the MTP rates
differ (85.1 and 92.4 tok/s, mixed text) because the two prompts are cut
differently and get different answers: 69 and 74 of the 128 tokens were
accepted drafts. AR measures 52.4 and 52.5 tok/s there.

## Text LoRA

On December 28, 2026, the [LoRA comparison](BENCHMARKS.md#text-lora-on-strix-halo-december-28-2026)
used CMake release builds of `761e3558` and `07564bb3` with the same Gufo
0.45.0 SDK dependencies, ROCm 10.1 and `gfx1151`. One Ryzen AI Max+ 395 ran
one server at a time in the `quiet` profile. Each table started within 5 °C
of idle (GPU 39–48 °C, CPU 39–49 °C). These runs do not replace the December
24 `performance` measurements.

Run `tools/bench/model-bench.py` for `nemochonk-nano` with the Preview
UD-Q4_K_XL weights at `25d0e957` and Q8_0 MTP. Use `run --target gufo
--mode ar --mode mtp --depths 0,4096,8192,16384,32768,65536,131072` with
`--table` set to `single-ar`, `single-drafter`, `multi-ar` and `multi-drafter`
in turn. Keep the four tables together, with separate results and log
directories per build. Both stock runs matched on all 21 single-user outputs,
token counts and draft counts. On mixed text, MTP matched AR at all seven
depths in each build.

A third run added `--lora NemoChonk-Uncensored.gguf` (OpenUncensored v2,
rank 3, scale 1) to the LoRA build's server arguments. It covered depth zero
with MTP and both multi-user tables. The adapter updates attention, shared
and latent projections, not routed experts.

For routed experts, `nemochonk_nano.stream_kernels` compares every adapted
slot with a single-token launch before router weighting. At 17, 21, 32 and
110 rows, all 2,764,800 values matched in the two layouts combined. With
experts streamed from disk, four pairs of simultaneous requests selected the
rank-3 adapter and a synthetic expert adapter. All eight matched their own
solo text, log probabilities and finish reason. Switching back to stock
matched the base model after every pair.

## Reproduce

```sh
B=build/nc-gpu/extensions/build/nemochonk_nano/build
$B/nemochonk_nano_oracle --model <Q4 shard 1> --ids ids.bin --n 3200 \
  --ref ref.bin --out y.bin --pass 16384        # then --pass 333; md5 equal
$B/nemochonk_nano_spec_check --model <Q4 shard 1> --mtp <MTP> \
  --ids long.bin --prompt 30000 --gen 16 --depth 3 --chunk 32768 --fast 1
$B/nemochonk_nano_cache_test --model <Q4 shard 1> --mtp <MTP> --ids long.bin
$B/nemochonk_nano_restore_test --model <Q4 shard 1> --mtp <MTP>
python3 -I src/models/nemochonk_nano/tests/oracle/nemochonk_vision_reference.py \
  --weights <official vision safetensors> --image img.png --out ref \
  --dtype f32 --dtype bf16
$B/nemochonk_nano_vision_check --mmproj <mmproj-BF16.gguf> --image img.png \
  --ref ref --repeat 3
```
