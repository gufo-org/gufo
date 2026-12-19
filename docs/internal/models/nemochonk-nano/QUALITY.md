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

## Invariants

These hold for every change and are rechecked before each commit:

- **Chunk invariance.** The oracle's output dump (md5) is identical for
  prompt passes of 333 and 16,384 rows. Every prompt pass, including
  one-token chunks, runs the same kernels.
- **Speculative equals autoregressive.** `nemochonk_nano_spec_check` decodes
  greedily at depth 3 after 8,000- and 30,000-token prompts: MTP output equals
  AR output, and the drafts after one 32,768-row pass equal the drafts after
  512-row passes.
- **Cache restore.** `nemochonk_nano_cache_test` restores snapshots, in-pass
  checkpoints and prefix reuse and compares each continuation with an
  uncached run bit for bit.

## Reproduce

```sh
B=build/nc-gpu/extensions/build/nemochonk_nano/build
$B/nemochonk_nano_oracle --model <Q4 shard 1> --ids ids.bin --n 3200 \
  --ref ref.bin --out y.bin --pass 16384        # then --pass 333; md5 equal
$B/nemochonk_nano_spec_check --model <Q4 shard 1> --mtp <MTP> \
  --ids long.bin --prompt 30000 --gen 16 --depth 3 --chunk 32768 --fast 1
$B/nemochonk_nano_cache_test --model <Q4 shard 1> --mtp <MTP> --ids long.bin
```
