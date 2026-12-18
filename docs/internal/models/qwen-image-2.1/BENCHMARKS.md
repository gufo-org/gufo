# Qwen-Image-2.1 benchmarks

AMD Strix Halo gfx1151, BF16 checkpoint, production `nix build` binary.
Report wall time per complete image plus prompt, denoising and VAE time.
Warm runs exclude model loading. HTTP timings use no profiler or correctness
observer; GPU times come from a separate request-only profile.

Cold-file-cache control, 2026-09-21: metadata readiness **0.27 s**;
first 256×256/two-step generation **8.83 s**, subsequent identical request
**0.42 s**. First-request time includes loading active components.
Vision and VAE-encoder weights load only for editing. These short controls
measure loading and replay, not normal 40-step generation quality.

<!-- bench:single-request -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 1,024 | 1,024 | 40 | 0.086 | 89.03 | 0.77 | 89.89 |
| Edit, one reference | 1,024 | 1,024 | 40 | 3.11 | 126.30 | 0.81 | 130.23 |
<!-- /bench -->

Median of three warm C1 runs, ROCm 10.1, seed 42, 2026-11-01.

## Qwen-Image-2.1-Turbo

Same host, build and method; separate Turbo weights with eight steps.

<!-- bench:single-request-turbo -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 1,024 | 1,024 | 8 | 0.088 | 17.78 | 0.76 | 18.63 |
| Edit, one reference | 1,024 | 1,024 | 8 | 2.99 | 27.16 | 0.77 | 30.93 |
| Edit, original plus mask | 1,024 | 1,024 | 8 | 5.01 | 35.37 | 0.77 | 41.16 |
| Generation | 1,920 | 1,088 | 8 | 0.091 | 47.97 | 2.57 | 50.63 |
<!-- /bench -->

At 1024×1024 Turbo generates 4.8× and edits with one reference 4.2× faster
than the base model. Resident weights match the base model (28.5 GiB; 29.8 GiB with the editing
vision encoder).

### Inpainting

A mask adds the start image's VAE encoding (prompt column) and one blend per
step. Inconclusive timing control, 2026-12-15, `cmake --preset release`
binary, HTTP, 1024×1024, eight steps, seed 42: the host was thermally limited
(GPU at 99-102 °C during requests, about twice the times above even after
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
implemented. Do not report a two-step execution smoke check as model quality
or normal generation performance.

Short development control, warm C1, 1024×1024, two steps, seed 42:

<!-- bench:two-step-control -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 1,024 | 1,024 | 2 | 0.089 | 4.865 | 0.826 | 5.838 |
<!-- /bench -->

A separate profile records **5.76 s of GPU work**: native projections 1.72 s,
fused feed-forward 1.41 s, fused attention 1.49 s and native convolution 0.55 s.
GPU idle time is 0.5% of the request span. The 5 s target has not been reached.
This control is for kernel iteration; the default 40-step performance remains
TODO and quality is measured separately in [QUALITY.md](QUALITY.md).

PNG uses low compression with adaptive filters and preserves every RGBA pixel.
The control's response PNG was approximately 1.00 MB with the libpng encoder;
the Rust encoder that replaced it wrote 3-16% smaller files on test images.
Compression trades response size for lower CPU latency.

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
