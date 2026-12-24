# Qwen-Image-2.1 benchmarks

Measured on Gorgon Halo (`gfx1151`, Ryzen AI Max+ PRO 495, Radeon 8065S), about
187 GiB of unified memory, Linux, `performance` power profile, BF16 checkpoint,
2026-12-24, with the Nix build of main `722812fb`, over HTTP, C1, seed 42.

**The Strix Halo rows are the Gorgon Halo values, copied.** A Strix Halo run
gave matching numbers but was not recorded. The next recorded Strix Halo run
replaces them. The tables under [Gorgon Halo](#gorgon-halo) are the original
readings; the [Strix Halo results on Windows](#windows) are a separate
measurement.

Tables report wall time per complete image plus prompt, denoising and VAE time
from the server log. Requests are warm, so model loading is excluded. The GPU
edge stayed at or below 85 °C.

- **Generation at 512×512, 1024×1024, 1344×1344, 1664×928 and 928×1664, memory
  and loading** come from
  `nix develop -c tools/bench/bench-model.py qwen-image-2.1`
  (see [benchmark methodology](../../benchmarks.md#model-benchmark-driver)):
  one warm-up, then one timed request per size for the base model and the
  median of three for Turbo. The prompt is "A watercolor owl perched on a mossy
  branch at dawn, soft light through a pine forest". These requests repeat it,
  so they reuse the previous request's conditioning and their prompt time is
  near zero. With another prompt in between, a 1024×1024 Turbo image takes
  13.91 s instead of 13.69 s.
- **Edits, 1920×1088 and the two-step control** are medians of three requests
  after one warm-up, each preceded by a request with another prompt, so they
  reuse no conditioning. The edits use the
  [original](artifacts/turbo-editing-input.png) and, for the second one, the
  [mask](artifacts/turbo-editing-mask.png) as another reference image.

## Qwen-Image-2.1

<!-- bench:single-request-base -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 512 | 512 | 40 | 0.007 | 14.809 | 0.152 | 15.00 |
| Generation | 1,024 | 1,024 | 40 | 0.011 | 65.559 | 0.530 | 66.18 |
| Generation | 1,344 | 1,344 | 40 | 0.016 | 125.825 | 1.028 | 126.97 |
| Generation | 1,664 | 928 | 40 | 0.016 | 104.217 | 0.841 | 105.17 |
| Generation | 928 | 1,664 | 40 | 0.015 | 104.337 | 0.850 | 105.30 |
| Edit, one reference | 1,024 | 1,024 | 40 | 0.782 | 77.118 | 0.532 | 78.50 |
<!-- /bench -->

## Qwen-Image-2.1-Turbo

Separate Turbo weights with eight steps. The run also wrote the
[image samples](samples/samples.json).

<!-- bench:single-request-turbo -->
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

At 1024×1024 Turbo generates 4.8× and edits with one reference 4.3× faster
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
| Generation | 1,024 | 1,024 | 2 | 0.080 | 3.265 | 0.532 | 3.94 |
<!-- /bench -->

PNG uses low compression with adaptive filters and preserves every RGBA pixel.
The control's response PNG was approximately 1.00 MB with the libpng encoder;
the Rust encoder that replaced it wrote 3-16% smaller files on test images.
Compression trades response size for lower CPU latency.

## Loading time

HTTP readiness with the model's files dropped from the page cache; components
load on the first request, and vision and VAE-encoder weights only for editing:

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| Qwen-Image-2.1 | 0.26 |
| Qwen-Image-2.1-Turbo | 0.25 |
<!-- /bench -->

## Memory by output size

Peak of the server's anonymous and shared resident memory plus the
device-global memory in use over its value before the server started, sampled
every 100 ms during the timed requests. Mapped weight files are left out, and
host memory the device also maps may be counted twice. Base model:

<!-- bench:memory-base -->
| Width (px) | Height (px) | Peak memory (GiB) |
| ---: | ---: | ---: |
| 512 | 512 | 30.75 |
| 928 | 1,664 | 34.91 |
| 1,024 | 1,024 | 33.29 |
| 1,344 | 1,344 | 35.75 |
| 1,664 | 928 | 34.91 |
<!-- /bench -->

Turbo:

<!-- bench:memory-turbo -->
| Width (px) | Height (px) | Peak memory (GiB) |
| ---: | ---: | ---: |
| 512 | 512 | 30.46 |
| 928 | 1,664 | 34.62 |
| 1,024 | 1,024 | 33.01 |
| 1,344 | 1,344 | 35.46 |
| 1,664 | 928 | 34.62 |
<!-- /bench -->

## Gorgon Halo

The measured readings that the Strix Halo tables above copy.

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
`gufo serve image`, C1, 2026-12-23. "Before" is main `ae2856c35`, without the
packed attention, the reuse of conditioning and the other changes recorded with
them in [EXPERIMENTS.md](EXPERIMENTS.md). Both builds served the same request
sequence in the order before, after, after, before; the table has the median
stage times of the server log. The base-model rows compare one request each
with the median of two before.

| Model | Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) | Total before (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Turbo | Generation | 512 | 512 | 8 | 0.101 | 3.05 | 0.16 | 3.31 | 3.79 |
| Turbo | Generation | 1,024 | 1,024 | 8 | 0.095 | 13.40 | 0.62 | 14.12 | 19.55 |
| Turbo | Generation, same prompt as the last request | 1,344 | 1,344 | 8 | 0.009 | 25.64 | 1.06 | 26.71 | 41.33 |
| Turbo | Generation | 1,920 | 1,088 | 8 | 0.099 | 30.85 | 1.14 | 32.09 | 51.09 |
| Turbo | Generation, guidance 4 | 1,024 | 1,024 | 8 | 0.129 | 26.74 | 0.55 | 27.42 | 38.29 |
| Turbo | Edit, one reference | 1,024 | 1,024 | 8 | 1.30 | 17.05 | 0.55 | 18.91 | 31.15 |
| Turbo | Edit, same prompt and reference as the last request | 1,024 | 1,024 | 8 | 0.018 | 15.32 | 0.55 | 15.89 | 30.41 |
| Turbo | Edit, that reference and a second one | 1,024 | 1,024 | 8 | 1.34 | 21.26 | 0.55 | 23.16 | 41.22 |
| Base | Generation | 1,024 | 1,024 | 40 | 0.091 | 66.15 | 0.62 | 66.87 | 94.50 |
| Base | Edit, one reference | 1,024 | 1,024 | 40 | 1.27 | 78.32 | 0.55 | 80.15 | 129.87 |

The first request after a start, which reads 28 GiB of weights from the SSD,
takes 9.98 s instead of 11.80 s for a 512×512 Turbo image. The server uses 0.7 s
of CPU time for a 1024×1024 Turbo image instead of 19 s, because it no longer
spins while the GPU works.

Dedicated GPU memory after a generation is 1-2% above the previous build, and
3-4% below it after an edit with one reference. An edit with two references now
keeps the text encoder: its peak rises from 38.6 to 42.4 GiB, and 42.4 instead of
28.5 GiB stay allocated for the next request. With ten references the encoder
still leaves, and Windows keeps 17.3 GiB of free commit at the lowest point
instead of 16.0 GiB.

## LoRA adapters

Adapters are merged into the weights, so denoising runs the same kernels.
Switching the selected set rebuilds the affected weights before the request
(`lora_ms` in the request log, also counted in Total); repeated requests with
the same set pay nothing.

| 1024×1024, 40 steps, seed 7 | Denoising (s) | `lora_ms` |
| --- | ---: | ---: |
| No adapters | 93.1-93.3 | 0 |
| One adapter, unchanged set | 93.1-93.3 | 0 |

About 2.33 s per step either way.

| Switch | `lora_ms` |
| --- | ---: |
| First selection after startup | ≈1795 |
| One adapter → another | ≈1790 |
| Adapter → none | 931 |

Measured on gfx1151 with the final merge implementation (host-widened factors,
pooled scratch). Stacked-adapter and DoRA switches were not re-measured.
