# Qwen-Image-2.1 benchmarks

Measured on Strix Halo (`gfx1151`, Ryzen AI Max+ 395), 128 GiB of unified memory
with 96 GiB of Variable Graphics Memory, Windows 11, BF16 checkpoint,
2026-12-30, with the Windows release build of main `1738cc78d` plus the kernel
and loading changes recorded with this run in [EXPERIMENTS.md](EXPERIMENTS.md),
over HTTP, C1, seed 42. The tables under [Gorgon Halo](#gorgon-halo) are an
older run of an older version on Linux. The [comparison with the previous
version](#windows) used the machine of this run.

Tables report wall time per complete image plus prompt, denoising and VAE time
from the server log. Requests are warm, so model loading is excluded.

- **Generation at 512×512, 1024×1024, 1344×1344, 1664×928 and 928×1664, memory
  and loading** come from `tools/bench/model-bench.py`
  (see [benchmark methodology](../../benchmarks.md#model-benchmark-driver)):
  one warm-up, then one timed request per size for the base model and the
  median of three for Turbo. The prompt is "A watercolor owl perched on a mossy
  branch at dawn, soft light through a pine forest". These requests repeat it,
  so they reuse the previous request's conditioning and their prompt time is
  near zero. With another prompt in between, a 1024×1024 Turbo image takes
  13.27 s instead of 13.14 s.
- **Edits, 1920×1088 and the two-step control** are medians of three requests
  after one warm-up, each preceded by a request with another prompt, so they
  reuse no conditioning. The edits use the
  [original](artifacts/turbo-editing-input.png) and, for the second one, the
  [mask](artifacts/turbo-editing-mask.png) as another reference image.

## Qwen-Image-2.1

<!-- bench:single-request-base -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 512 | 512 | 40 | 0.006 | 14.546 | 0.137 | 14.71 |
| Generation | 1,024 | 1,024 | 40 | 0.009 | 63.563 | 0.488 | 64.10 |
| Generation | 1,344 | 1,344 | 40 | 0.008 | 120.773 | 0.921 | 121.75 |
| Generation | 1,664 | 928 | 40 | 0.006 | 99.810 | 0.765 | 100.63 |
| Generation | 928 | 1,664 | 40 | 0.008 | 99.834 | 0.769 | 100.66 |
| Edit, one reference | 1,024 | 1,024 | 40 | 0.820 | 73.897 | 0.494 | 75.25 |
<!-- /bench -->

## Qwen-Image-2.1-Turbo

Separate Turbo weights with eight steps. The run also wrote the
[image samples](samples/samples.json).

<!-- bench:single-request-turbo -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 512 | 512 | 8 | 0.006 | 2.778 | 0.128 | 2.92 |
| Generation | 1,024 | 1,024 | 8 | 0.007 | 12.598 | 0.491 | 13.14 |
| Generation | 1,344 | 1,344 | 8 | 0.009 | 24.055 | 0.920 | 25.03 |
| Generation | 1,664 | 928 | 8 | 0.008 | 19.908 | 0.762 | 20.73 |
| Generation | 928 | 1,664 | 8 | 0.009 | 19.914 | 0.773 | 20.74 |
| Edit, one reference | 1,024 | 1,024 | 8 | 0.821 | 16.026 | 0.490 | 17.37 |
| Edit, original plus mask | 1,024 | 1,024 | 8 | 1.562 | 19.803 | 0.491 | 21.90 |
| Generation | 1,920 | 1,088 | 8 | 0.083 | 28.752 | 1.024 | 29.91 |
<!-- /bench -->

At 1024×1024 Turbo generates 4.9× and edits with one reference 4.3× faster
than the base model.

### Inpainting

A mask adds the start image's VAE encoding (prompt column) and one blend per
step. Inconclusive timing control, 2026-12-15, `cmake --preset release`
binary, HTTP, 1024×1024, eight steps, seed 42: the host was thermally limited
(GPU at 99-102 °C during requests, about twice the usual times even after
cooling to 75 °C before each request), so only the paired comparison is
meaningful. Medians of four warm runs in alternating order:

| Mode | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| Generation | 0.092 | 34.87 | 1.33 | 36.29 |
| Masked edit, start image only | 0.367 | 36.06 | 1.52 | 37.97 |
| Edit, one reference | 2.88 | 57.25 | 1.47 | 61.65 |
| Masked edit, start image plus the same image as reference | 3.13 | 54.84 | 1.51 | 59.46 |

Denoising differences (+3.4% and -4.2%) stay inside the run-to-run spread of
the same mode (33.0-38.4 s masked, 34.1-35.9 s generation), so a masked edit
is within noise of its unmasked counterpart; repeat on a cool host before
quoting absolute times.

Concurrent requests are isolated and queued; concurrent GPU batching is not
implemented.

## Two-step control

For kernel iteration only; do not report it as model quality or normal
generation performance. Quality is measured in [QUALITY.md](QUALITY.md).

<!-- bench:two-step-control -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 1,024 | 1,024 | 2 | 0.085 | 3.165 | 0.490 | 3.78 |
<!-- /bench -->

PNG uses low compression with adaptive filters and preserves every RGBA pixel.
All CPU cores share the work: on Windows, the PNG of a 1024×1024 image takes
7-8 ms instead of 31-42 ms, and is 0.1% larger.
The control's response PNG was approximately 1.00 MB with the libpng encoder;
the Rust encoder that replaced it wrote 3-16% smaller files on test images.
Compression trades response size for lower CPU latency.

## Loading time

HTTP readiness with the model's files dropped from the page cache; components
load on the first request, and vision and VAE-encoder weights only for editing:

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| Qwen-Image-2.1 | 0.80 |
| Qwen-Image-2.1-Turbo | 0.80 |
<!-- /bench -->

## Memory by output size

Peak of the server's private working set plus the dedicated and shared GPU
memory in use over its value before the server started, sampled every 100 ms
during the timed requests. Mapped weight files are left out, and host memory the
device also maps may be counted twice. Base model:

<!-- bench:memory-base -->
| Width (px) | Height (px) | Peak memory (GiB) |
| ---: | ---: | ---: |
| 512 | 512 | 29.71 |
| 928 | 1,664 | 37.45 |
| 1,024 | 1,024 | 33.06 |
| 1,344 | 1,344 | 37.38 |
| 1,664 | 928 | 37.47 |
<!-- /bench -->

Turbo:

<!-- bench:memory-turbo -->
| Width (px) | Height (px) | Peak memory (GiB) |
| ---: | ---: | ---: |
| 512 | 512 | 30.23 |
| 928 | 1,664 | 41.05 |
| 1,024 | 1,024 | 34.77 |
| 1,344 | 1,344 | 41.01 |
| 1,664 | 928 | 41.04 |
<!-- /bench -->

## Gorgon Halo

Ryzen AI Max+ PRO 495, Radeon 8065S, about 187 GiB of unified memory, Linux,
`performance` power profile, 2026-12-24, with the Nix build of main `722812fb`,
which is older than the version measured above. The method is the same, except
that memory counts the server's anonymous and shared resident memory. The GPU
edge stayed at or below 85 °C.

Qwen-Image-2.1:

<!-- bench:single-request-base@gorgon-halo -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 512 | 512 | 40 | 0.007 | 14.809 | 0.152 | 15.00 |
| Generation | 1,024 | 1,024 | 40 | 0.011 | 65.559 | 0.530 | 66.18 |
| Generation | 1,344 | 1,344 | 40 | 0.016 | 125.825 | 1.028 | 126.97 |
| Generation | 1,664 | 928 | 40 | 0.016 | 104.217 | 0.841 | 105.17 |
| Generation | 928 | 1,664 | 40 | 0.015 | 104.337 | 0.850 | 105.30 |
| Edit, one reference | 1,024 | 1,024 | 40 | 0.782 | 77.118 | 0.532 | 78.50 |
<!-- /bench -->

Qwen-Image-2.1-Turbo:

<!-- bench:single-request-turbo@gorgon-halo -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 512 | 512 | 8 | 0.008 | 2.918 | 0.151 | 3.11 |
| Generation | 1,024 | 1,024 | 8 | 0.011 | 13.077 | 0.529 | 13.69 |
| Generation | 1,344 | 1,344 | 8 | 0.017 | 25.094 | 1.026 | 26.24 |
| Generation | 1,664 | 928 | 8 | 0.016 | 20.778 | 0.840 | 21.73 |
| Generation | 928 | 1,664 | 8 | 0.015 | 20.796 | 0.851 | 21.75 |
| Edit, one reference | 1,024 | 1,024 | 8 | 0.824 | 16.701 | 0.531 | 18.13 |
| Edit, original plus mask | 1,024 | 1,024 | 8 | 1.577 | 20.779 | 0.531 | 22.99 |
| Generation | 1,920 | 1,088 | 8 | 0.083 | 30.322 | 1.108 | 31.63 |
<!-- /bench -->

Two-step control:

<!-- bench:two-step-control@gorgon-halo -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 1,024 | 1,024 | 2 | 0.080 | 3.265 | 0.532 | 3.94 |
<!-- /bench -->

Loading time:

<!-- bench:loading@gorgon-halo -->
| Variant | Ready (s) |
| --- | ---: |
| Qwen-Image-2.1 | 0.26 |
| Qwen-Image-2.1-Turbo | 0.25 |
<!-- /bench -->

Memory by output size, base model:

<!-- bench:memory-base@gorgon-halo -->
| Width (px) | Height (px) | Peak memory (GiB) |
| ---: | ---: | ---: |
| 512 | 512 | 30.75 |
| 928 | 1,664 | 34.91 |
| 1,024 | 1,024 | 33.29 |
| 1,344 | 1,344 | 35.75 |
| 1,664 | 928 | 34.91 |
<!-- /bench -->

Memory by output size, Turbo:

<!-- bench:memory-turbo@gorgon-halo -->
| Width (px) | Height (px) | Peak memory (GiB) |
| ---: | ---: | ---: |
| 512 | 512 | 30.46 |
| 928 | 1,664 | 34.62 |
| 1,024 | 1,024 | 33.01 |
| 1,344 | 1,344 | 35.46 |
| 1,664 | 928 | 34.62 |
<!-- /bench -->

## Windows

Strix Halo (Ryzen AI Max+ 395, gfx1151), Windows 11 Pro 10.0.26300, 96 GB
Variable Graphics Memory; Gufo built with TheRock 10.1.0 clang-cl;
`gufo serve image`, C1, 2026-12-30. "Before" is main `1738cc78d`, without the
kernel changes, the streamed weights and the other changes recorded with them in
[EXPERIMENTS.md](EXPERIMENTS.md). Both builds served the same request sequence
in the order before, after, after, before, and returned the same pixels for
every request; the table has the median stage times of the server log.

| Model | Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) | Total before (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Turbo | Generation | 512 | 512 | 8 | 0.101 | 2.88 | 0.13 | 3.11 | 3.30 |
| Turbo | Generation | 1,024 | 1,024 | 8 | 0.124 | 12.53 | 0.56 | 13.21 | 13.71 |
| Turbo | Generation | 1,344 | 1,344 | 8 | 0.129 | 24.07 | 0.91 | 25.12 | 26.46 |
| Turbo | Generation | 1,920 | 1,088 | 8 | 0.114 | 28.60 | 1.02 | 29.75 | 31.50 |
| Turbo | Generation, guidance 4 | 1,024 | 1,024 | 8 | 0.195 | 25.40 | 0.49 | 26.09 | 27.16 |
| Turbo | Edit, one reference | 1,024 | 1,024 | 8 | 1.24 | 16.00 | 0.49 | 17.74 | 18.59 |
| Turbo | Edit, same prompt and reference as the last request | 1,024 | 1,024 | 8 | 0.063 | 14.31 | 0.49 | 14.87 | 15.63 |
| Turbo | Edit, that reference and a second one | 1,024 | 1,024 | 8 | 1.27 | 19.76 | 0.49 | 21.53 | 22.71 |
| Turbo | Edit with a mask | 1,024 | 1,024 | 8 | 0.311 | 12.66 | 0.49 | 13.48 | 14.05 |
| Base | Generation | 1,024 | 1,024 | 40 | 0.120 | 63.36 | 0.56 | 64.04 | 66.82 |
| Base | Edit, one reference | 1,024 | 1,024 | 40 | 1.43 | 73.72 | 0.50 | 75.64 | 79.48 |

The first request after a start reads 27 GiB of weights from the SSD. The model
runs while its later weights still arrive, so the first 512×512 Turbo image
takes 8.5 s instead of 9.9 s. With the weight files in the page cache, the
server listens after 0.6 s instead of 0.4 s, as it loads the BLAS libraries
first. The server uses 0.7 s of CPU time for a 1024×1024 Turbo image.

The driver puts the GPU into a deep sleep 0.2-1 s after its last work, and a
request that arrives then used to wait up to 0.5 s for its first kernel. The
server now keeps the GPU awake for ten minutes after a request, so a 512×512
Turbo image takes 3.1 s after any pause in that time.

Dedicated GPU memory after a request is 0.9-1.4 GiB below the previous build,
as the token embedding stays in its file, and 7-13 GiB below it after a switch
of adapters. After an edit with two references, 44.3 GiB stay allocated. With
ten references the text encoder leaves before the image is made.

## LoRA adapters

Adapters are merged into the weights, so denoising runs the same kernels.
Switching the selected set rebuilds the affected weights during the first step of
the request; repeated requests with the same set pay nothing.

| 1024×1024, 40 steps, seed 7 | Denoising (s) | `lora_ms` |
| --- | ---: | ---: |
| No adapters | 93.1-93.3 | 0 |
| One adapter, unchanged set | 93.1-93.3 | 0 |

About 2.33 s per step either way.

Turbo requests of 1024×1024 and 8 steps on Windows, set up as
[above](#windows), with adapters of rank 16 and 32 over all 32 blocks:

| Switch | Request (s) | Request before (s) |
| --- | ---: | ---: |
| None, the same set as the last request | 13.10 | 13.71 |
| Rank 16 → rank 32 | 14.64 | 16.99 |
| Adapter → none | 14.53 | 16.71 |
| None → rank 16 | 14.48 | 16.87 |
| First request after a start, rank 16 | 17.78 | 20.29 |

## First-Block Cache

Measured on Strix Halo (`gfx1151`, Ryzen AI Max+ 395, Radeon 8060S, 128 GiB
LPDDR5X-8000 UMA, Linux `7.0.0-56-generic`, ROCm 10.1.0, `gufo serve image`,
warm weights, 2027-01-01) on the base `qwen-image-2.1` checkpoint with opt-in
`--cache-threshold` (default `0`, disabled):

| Task | Size | Steps | Baseline (s) | `t=0.05` (s / ×) | `t=0.08` (s / ×) | `t=0.12` (s / ×) | `t=0.16` (s / ×) | Peak GPU (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation (owl) | 1024² | 40 | 72.06 | 50.29 (1.43×) | 35.90 (2.01×) | 25.52 (2.82×) | 20.29 (3.55×) | 32.50 |
| Generation (portrait) | 1024² | 40 | 73.12 | — | 34.83 (2.10×) | — | — | 32.50 |
| Generation (typography) | 1024² | 40 | 73.44 | 54.55 (1.35×) | 34.94 (2.10×) | 26.22 (2.80×) | 20.91 (3.51×) | 32.51 |
| Generation (wide) | 1664×928 | 40 | 115.89 | — | 54.95 (2.11×) | — | — | 34.12 |
| Generation (CFG 3.0) | 1024² | 40 | 147.52 | 105.21 (1.40×) | 65.97 (2.24×) | 51.77 (2.85×) | 41.23 (3.58×) | 34.13 |
| Edit, 1 reference | 1024² | 40 | 88.93 | 61.93 (1.44×) | 41.69 (2.13×) | 31.60 (2.81×) | 27.63 (3.22×) | 36.33 |
| Masked inpainting | 1024² | 40 | 74.15 | — | 33.45 (2.22×) | — | — | 36.54 |
| Generation (20-step) | 1024² | 20 | 37.44 | — | 30.27 (1.24×) | — | — | 34.08 |

With bounded consecutive skips (`--cache-threshold=0.10 --cache-max-skips=2`),
40-step times are 30.90 s (2.33×, owl), 31.54 s (2.33×, typography), 64.33 s
(2.29×, CFG 3.0) and 39.70 s (2.24×, 1-ref edit). Peak GPU memory is unchanged
(`0.00 GiB` delta across all tested modes); cache buffers (64 MiB per branch at
1024²) are released before VAE decoding. Quality metrics are in
[QUALITY.md](QUALITY.md#first-block-cache).
