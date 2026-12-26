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

As of December 20, 2026, `nemochonk_nano_vision_check` compares the
encoder's rows with `tests/oracle/nemochonk_vision_reference.py`, the fork's
graph in PyTorch on the CPU over the official `consolidated` tensors
(mistralai revision `8b1fcd46`) and mistral-common's preprocessing. The
encoder reads the reference's pixels; Gufo's own PNG pixels are bit-exact.

| Image | Rows | Gufo vs F32: mean cosine, rel L2 | Torch BF16 vs F32: rel L2 |
| --- | ---: | --- | ---: |
| Pattern 420 × 300 | 165 | 0.99724, 6.7% | 11.0% |
| Transparent PNG 420 × 300 | 165 | 0.99500, 13.0% | 7.7% |
| Checker 1,900 × 1,200 | 1,925 | 0.99388, 12.2% | 11.7% |
| Shapes 800 × 500 | 522 | 0.98602, 15.5% | 16.6% |

Gufo is as close to F32 as BF16 itself is: 11.8% mean rel L2 over the four
images, against 11.75% for Torch BF16. Which image lands closer moves with
any change of rounding. The hipblasGemmEx encoder measured 5.4, 8.8, 11.7
and 16.4%, and the 32-key attention alone 6.2, 7.7, 11.2 and 14.0%. Each
GEMM rounds as well with hipBLASLt as with hipblasGemmEx: 99.9% of outputs
are the correctly rounded BF16 of an FP64 product. A JPEG decoded by Gufo instead of
Pillow moves the rows of a 420 × 300 pattern by 10% rel L2. Over HTTP, the
model reads shapes, colors and text in the test images; greedy answers are
the same with and without MTP, and a second turn reuses the image prefix.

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

The Strix Halo tables in [BENCHMARKS.md](BENCHMARKS.md) come from one
`tools/bench/bench-model.py` run on December 24, 2026: Gufo `722812fb`
(binary SHA-256 `2493722d`), Unsloth revision `25d0e957`, `performance`
platform profile, GPU at 38 to 41 °C at the start of each table. On the mixed
text, greedy MTP output equals AR output at all 11 depths; every multi-user
completion, on both texts, equals its one-user AR reference. At depth 0 and with one user the MTP rates
differ (85.1 and 92.4 tok/s, mixed text) because the two prompts are cut
differently and get different answers: 69 and 74 of the 128 tokens were
accepted drafts. AR measures 52.4 and 52.5 tok/s there.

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
