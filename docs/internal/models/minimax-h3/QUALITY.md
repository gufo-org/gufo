# MiniMax H3 quality

**BF16 FL2VA and Ref2VA pass their component checks; full-video perceptual quality
is not qualified.** Independent teachers follow the released
[Diffusers implementation](https://github.com/huggingface/diffusers/tree/fe15005a333d1270b490e4885a6ea13b66b1092a).
The [quality contract](../../../../src/models/minimax_h3/tests/fixtures/quality-contract-v1.json)
binds weights, inputs, shapes and thresholds.

| Boundary versus independent teacher | Relative L2 | Relative maximum error |
| --- | ---: | ---: |
| Prompt layers 1 / 50, six-token fixture | 0 | 0 |
| BF16 transformer block, 528 rows | 0.004610 | 0.004831 |
| Complete forward, 256×256×22 video velocity | 0.01936 | 0.04586 |
| Complete forward, 256×256×22 audio velocity | 0.01126 | 0.02162 |
| Complete forward, 512×512×22 video velocity | 0.01327 | 0.01546 |
| Complete forward, 512×512×22 audio velocity | 0.007311 | 0.01499 |
| Selected VisualVAE frames | 8.15e-7 | 2.25e-6 |
| AudioVAE waveform | 1.09e-5 | Absolute maximum 6.03e-5 |
| AudioVAE frequency magnitudes | 3.63e-6 | 5.83e-6 |

The block limit is 0.01 for both relative errors; denoiser/VAE limits are
component-specific in the contract. All comparisons require finite outputs and
identical input tensors. Equal Gufo/PyTorch seeds do not generate equal noise.

## Full-resolution kernel qualification

At **1344×768×124**, the optimized 50-block forward preserves every baseline
video/audio velocity value: **3,580,416 video + 13,248 audio FP32 values**.
This is one forward with six conditioning rows and zero initial latents,
not a full video or an independent full-resolution teacher comparison.
Full-size attention samples have FP64-relative L2 **0.002379**.
It predates the [kernels below](#native-projections-and-attention), whose
attention rounds in another order.
[Evidence, September 21, 2026](artifacts/full-resolution-kernels.json).

## Native projections and attention

Projections of up to 4,096 rows used rocBLAS, which adds up the FP32 products
in another order than the native kernels. Attention rounded its keys before
scaling the scores and moved its softmax base to the maximum of every tile; now
the scale is part of the keys and the base moves only near overflow. Both change
the last bit of a block. An FP64 evaluation of whole blocks, on the inputs of a
real generation, is the reference for before → after:

| Rows | Block | Relative L2 | Relative maximum error |
| ---: | ---: | ---: | ---: |
| 1,872 | 0 | 0.002299 → 0.002302 | 0.001377 → 0.001377 |
| 1,872 | 25 | 0.002278 → 0.002272 | 0.001101 → 0.001101 |
| 1,872 | 49 | 0.006026 → 0.004494 | 0.004603 → 0.005255 |
| 7,136 | 0 | 0.008650 → 0.002634 | 0.010126 → 0.001401 |
| 7,136 | 25 | 0.002169 → 0.002161 | 0.001983 → 0.001983 |
| 7,136 | 49 | 0.003625 → 0.003718 | 0.001029 → 0.001029 |
| 37,716 | 0 | 0.005109 → 0.005110 | 0.012200 → 0.012200 |
| 37,716 | 25 | 0.002140 → 0.002130 | 0.002500 → 0.002500 |
| 37,716 | 49 | 0.004546 → 0.003640 | 0.003831 → 0.003118 |

The 37,716-row values are over 2,048 sampled rows. The large differences are
single activations far above the others that round to the neighboring BF16
value, not a trend. Over the 49 evaluations of `exact` the last bits add up:
with the same seed, two 512×512 clips differ from the previous ones by 40.5 and
46.2 dB PSNR (SSIM 0.985 and 0.992) and show the same scene and motion.

The native VisualVAE projections and attention change decoded frames of the
same latent by at most one level of 255, at least 90.6 dB PSNR. In a `dev`
frame, 0.006% of the values change.

## Text prompts

The text encoder runs the transformer's attention kernel, which rounds in another
order than the kernel before it, so every prompt's embedding changes in its last
bits. On 11 prompts of 200 to 1,456 tokens from MiniMax's guides and scripts,
December 29, 2026, both are equally far from an FP32 teacher:

| Relative L2 of hidden state 50 from FP32, geometric mean | After / before | After / release |
| --- | ---: | ---: |
| All values | 1.01 | 1.03 |
| Median row | 1.00 | 0.94 |
| Mean row | 0.98 | 0.92 |

One prompt's total varies more, from 0.90 to 1.27 times, because a few rows with
very large activations dominate it.

MiniMax adds seven tokens to Qwen3-VL's, `<d>` and `</d>` around dialogue among
them, and lists them only in `tokenizer_config.json`. Token ids match those of
Transformers with that file (`minimax_h3_tokenizer_corpus_test`).

## Reference conditioning

The teacher is the released Diffusers pipeline on one request with a 3584×2048
image, a 1568×672 clip of 22 frames with sound, and a sound file, for a
512×512×22 video: 8,257 prompt tokens and 24,642 transformer rows.
`tools/h3/h3_reference_golden.py` writes its tensors and
`minimax_h3_references_real` compares every stage, December 29, 2026.

These stages compute in FP32 or not at all:

| Stage | Difference from the teacher |
| --- | --- |
| Prepared image and clip | None in 91.6 million values |
| Resampled sound | Relative L2 5.6e-8 |
| Token ids, tags and rotary positions | None |
| VisualVAE posterior, image and clip | Relative L2 1.30e-6 and 1.42e-6 |
| AudioVAE rows, clip and sound file | Relative L2 2.57e-6 and 6.44e-6 |
| Packed rows and positions, given the teacher's noise | None |

The other stages compute in BF16 in the release. Two BF16 orders of operations
differ from each other by more than either differs from FP32, so FP32 is the
teacher there, and the release's own distance from it is the limit, with 10%
of tolerance:

| Relative L2 from FP32 | Release | Gufo |
| --- | ---: | ---: |
| Vision tower | 0.0767 | 0.0618 |
| Vision tower, intermediate layers | 0.0408 | 0.0352 |
| Hidden state 50 | 0.649 | 0.423 |
| Hidden state 50, median row | 0.0653 | 0.0525 |
| Refined prompt | 0.00765 | 0.00767 |
| Video velocity, first step | 0.0694 | 0.0528 |
| Audio velocity, first step | 0.0384 | 0.0291 |

A few prompt rows with very large activations dominate hidden state 50. The
refined prompt and the velocities start from the release's BF16 prompt embedding
in every column. With the refiner's other attention kernel, equally far from FP32,
the velocities were at 0.0482 and 0.0318: a change of rounding moves them that much.

Longer sequences have no teacher of their own. The refiner gives the same rows for
the prompt repeated three times, 24,771 tokens, at 0.00768 from FP32. The frozen
transformer block 0 repeated 270 times, 142,560 rows, keeps its distance to the
teacher: 0.0054 against 0.0049 for the 528 rows once (`minimax_h3_dit_block0_long`).

On the noise picture of the vision fixture, the release is 0.0394 from FP32 and
Gufo 0.0488, where the kernel before it had 0.0422; on twelve real pictures they
are 0.0508, 0.0462 and 0.0503. The maximum error allowed on that fixture is 3.0
instead of 2.0, since the release's BF16 output is itself 2.17 from FP32.

The rotary positions of keyframe and text canvases now use the release's exact
linear interpolation. That moves 80 of 75,460 tested axes by one FP32 step, on
custom canvases only; no preset's usual canvas changes.

Videos made from references have not been generated or judged.

## Remaining limits

A separate 7,136-row real-weight block has relative
maximum error **0.010417**, above the frozen small-block 0.01 ceiling;
the optimization does not add error but this stress case is not a strict pass.
[Attention evidence](artifacts/native-attention.json).
Full-video prompt adherence, temporal consistency, perceptual quality and A/V
sync remain unmeasured. `fast`/`aggressive` are approximate presets and do not
inherit the exact route's numerical qualification.

## Reproduce

Run the smallest affected oracle; complete video generation is separate,
explicitly requested work.

```sh
nix develop -c cmake --build --preset gpu-test --target minimax_h3_dit_hip_test
nix develop -c ctest --preset gpu-full -R '^minimax_h3_dit_analytic$' \
  --no-tests=error --output-on-failure
```

Real-weight [block](../../../../src/models/minimax_h3/tests/fixtures/dit-block0-oracle-v1.json),
[denoiser](../../../../src/models/minimax_h3/tests/fixtures/denoiser-oracle-v1.json),
[video](../../../../src/models/minimax_h3/tests/fixtures/video-vae-oracle-v1.json) and
[audio](../../../../src/models/minimax_h3/tests/fixtures/audio-vae-oracle-v1.json) manifests
define the external payloads; [model tools](../../../../tools/README.md)
verify their hashes before comparison. Never loosen a ceiling for an optimization.

The exact route follows Diffusers' 50-point/49-forward schedule and decoder
context. Implementation attribution remains in
[third-party notices](../../../../THIRD_PARTY_NOTICES.md); model weights retain
their separate terms in the [model guide](../../../models/minimax-h3.md#files).

## ROCm 10.1 migration

Focused cross-compiler checks, matched controls and remaining limits are in
[ROCM.md](ROCM.md). The original reference fixtures and tolerances above are
unchanged; migration measurements use separately recorded controls.
