# MiniMax H3 benchmarks and memory

Strix Halo (Ryzen AI Max+ 395, 128 GiB), Linux 7.3.9, ROCm 10.1, `performance` power
profile, BF16 checkpoint. Measured 2026-12-30 with the Nix release build of main
`f5b6dfb1c`, over HTTP. [Windows results](#windows) are separate.

## Five-second clips

<!-- bench:single-request -->
| Preset | Prompt (s) | Denoising (s) | Denoising step (s) | VAE (s) | Audio decode (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| exact, 512x512 | 10.44 | 575.79 | 11.75 | 58.17 | 0.39 | 646.83 |
| exact-1344x768 | 3.35 | 3,861.63 | 78.81 | 178.67 | 0.39 | 4,049.70 |
| fast | 10.55 | 52.76 | 5.28 | 24.37 | 0.39 | 89.63 |
<!-- /bench -->

Each row is one `POST /v1/videos` job of 124 frames with sound, seed 42, timed once,
from the request to the `completed` status. A one-second job with another prompt ran
first on the same server, so the weights are loaded and the prompt is new. The time
outside the listed stages, at most 5.7 s, is mostly muxing and denoiser setup.

The December 24 rows of main `40a9e7e06` were 92.91 s (`fast`), 669.92 s (`exact`) and
4,317.44 s (`exact-1344x768`). The new ones are 3.6%, 3.4% and 6.2% lower. The gain is in
the denoising steps (-6.2%, -3.8% and -6.4%), from the kernel changes of #2502. Peak
memory is within 1%.

- **Step** is one transformer pass. The `exact` presets run 49. `fast` runs 10 for its
  19 steps, with 45 of the 50 blocks at 384×384, and is approximate.
- The first job of a server, and a switch between `fast` and an `exact` preset, also
  loads the transformer: about 19 s more.
- A new prompt reads the text encoder from its files again. That is nearly all of the
  prompt time, which is why it varies between 3 and 10 s whatever the preset.
- The GPU edge stayed at or below 71 °C, and no other build, server or benchmark ran.
- The same request, sent twice to one server, returned the same bytes.

With a Turbo LoRA ([larryvrh v4, step 600 EMA](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora)),
the `turbo` preset makes the same length at 512×512 in 156 s as the first job of a server
and 124 s as the second, which had the same prompt. Its six steps take 11.4 s each.

After `DELETE` on a running `exact-1344x768` job, in the middle of a step, the next job
started 2.3 s later. The GPU counted as idle after 5.3 s.

One worker runs jobs, with one queued job, so a second request waits for the first.

## References

Stages of one Ref2VA request, measured on 2026-12-29 with the test binary
(`minimax_h3_references_real`) on the same machine. PyTorch runs the released
Diffusers code there, in FP32 for the VAEs and in BF16 for the rest.

| Stage | PyTorch | Gufo |
| --- | ---: | ---: |
| Vision tower, 3584×2048 image | not measured | 10.3 s |
| Vision tower, two frames at 1568×672 | not measured | 1.0 s |
| VisualVAE, 3584×2048 image | 15.6 s | 5.8 s |
| VisualVAE, 22 frames at 1568×672 | 60.6 s | 22.9 s |
| AudioVAE, 0.9 s of sound | not measured | 0.1 s |
| Text encoder, 8,257 tokens, GPU time | not measured | 17.2 s |
| Text refiner, 8,257 tokens | not measured | 0.9 s |
| Transformer step, 24,642 rows | 880 s | 38.8 s |

PyTorch attends to 1,024 queries at a time to bound its memory, and its 880 s
include reading the weights of each block, so that row is no fair comparison of
kernels. The rows a reference adds cost time in every step: 7,168 for the image,
7,203 for the clip.

One complete video was timed on 2026-12-30, over HTTP as the first job of a server:
five seconds at 512×512 with 25 steps, following a 1024×1024 image, a 2.1-second clip at
768×768 and 7.5 seconds of sound. It took 1,337.6 s: 46.2 s for the prompt and the
references, 48.6 s per step and 57.1 s for the VisualVAE.

Peak GPU memory is 5.0 GiB while the references are encoded, 4.3 GiB for the
prompt and 38.2 GiB for the transformer.

## Loading time

HTTP readiness with the model files dropped from the page cache, median of three. The
server only reads metadata here; the weights load with the first job.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| BF16 | 0.15 |
<!-- /bench -->

## Peak memory

Peak of the server's anonymous and shared resident memory plus the device-global
memory in use over its value before the server started, sampled every 100 ms during
the jobs above. Mapped weight files are left out, and host memory the device also maps
may be counted twice. It includes the weights the server keeps between jobs.

<!-- bench:memory -->
| Preset | Peak memory (GiB) |
| --- | ---: |
| exact, 512x512 | 49.20 |
| exact-1344x768 | 51.03 |
| fast | 45.05 |
<!-- /bench -->

## Windows

2026-12-23, `gufo serve video` on Windows 11, ROCm 10.1, 128 GiB of which 96 for
the GPU, one run per cell, before and after the [native kernels](QUALITY.md#native-projections-and-attention)
and the weights kept between jobs. Steps are one of the 49 evaluations:

| Request | Before | After |
| --- | ---: | ---: |
| `dev` 256×256, 1 s, first job | 57.2 s | 28.6 s |
| `dev` 256×256, 1 s, repeated | 56.4 s | 3.2 s |
| `exact` 512×512, 1 s, first job | 219.7 s | 124.8 s |
| `exact` 512×512, 1 s, new prompt on a warm server | 219.2 s | 115.1 s |
| `exact` 512×512, 1 s, step | 2.64 s | 1.85 s |
| `exact-1344x768`, 1 s, step | 11.3 s | 8.2 s |
| `exact-1344x768`, 5 s, step, estimated | 95 s | 81 s |

## Native DiT components — 2026-09-21

Historical: ROCm 7.2.3, before the kernels of 2026-12-23, which take 10.6, 36.7 and
1,650 ms of GPU time for a block of 528, 1,872 and 37,716 rows (Windows 11, ROCm 10.1).
BF16 inputs and output, 56 heads of width 128. The real-weight blocks use the optimized
diagnostic executable.

| Sequence rows | Native attention, GPU ms | Real-weight block, GPU ms | Block wall ms |
| --- | ---: | ---: | ---: |
| 528 | 0.63 | not measured | not measured |
| 1,872 | 6.02 | not measured | not measured |
| 4,096 | 27.33 | not measured | not measured |
| 4,097 | 14.20 | not measured | not measured |
| 7,136 | 39.50 | 312.85 | 326.31 |
| 37,716 | 1,087.53 | 1,761.13 | 1,823.90 |

Short attention averages ten timed launches after warm-up; long attention times one,
including value packing. Block controls use one process run per shape, without loading.

One denoiser evaluation at 1344×768×124, with six text rows and zero initial latents,
took 91.00 s with these kernels and kept at most 40.01 GiB. A step of the complete clip
above takes 78.81 s. See [quality evidence](QUALITY.md#full-resolution-kernel-qualification),
the [measurement record](artifacts/full-resolution-kernels.json), and the
[short-attention record](artifacts/native-attention.json).

The production Nix runtime closure is **3.82 GiB** with no Triton/AOTriton,
Composable Kernel or MIOpen dependencies.
This is package storage, not model RAM or GPU memory.

## Memory and phase ownership

| Component inventory | Tensor bytes | GiB |
| --- | ---: | ---: |
| Qwen prompt encoder | 66,714,780,128 | 62.13 |
| AdaLN/time precompute | 26,142,079,488 | 24.35 |
| DiT core and heads | 40,138,350,656 | 37.38 |
| VisualVAE | 10,415,484,128 | 9.70 |
| AudioVAE | 605,306,340 | 0.56 |

Each phase releases its streams, mappings, workspaces and activations on
completion, failure, or cancellation. The generation service keeps the core
blocks and heads, the AdaLN constants of one schedule, the VisualVAE decoder
and the last prompt's conditioning for the next job. `gufo video` exits after
one job. Before a phase allocates, retained weights leave, the VisualVAE first,
until it fits with 4 GiB to spare: free GPU memory, and on Windows also the
free commit limit, on Linux the available host memory. A failed job leaves
nothing; a cancelled one leaves what was complete. Component inventories and
phase peaks must not be added as though all were resident together.

All weights go through the shared parallel uploader: reads continue while
earlier tensors are packed or used, within a bounded staging buffer.

1. **Prompt encoding:** the private tokenizer uses NFC, byte BPE, and the
   checkpoint's added-token rules. It inserts no chat template or vision
   framing. The encoder captures the first 50 Qwen3-VL layers before the final
   norm. It releases the embedding after lookup and streams the layers,
   overlapping transfer with compute. A job with the prompt and keyframes of
   the last one skips this phase.
2. **Denoiser setup:** timestep arithmetic stays F32 through SiLU. Each large
   AdaLN projection is applied while the next one is read, then released; only
   the schedule's constants stay. Transformer blocks use native projections
   and attention at every row count and validate no BLAS plans.
3. **Denoising:** retained core blocks stay resident. One BF16 device buffer
   carries hidden states in place on one ordered stream; scratch reuses dead
   activations. Final normalization writes BF16-rounded values directly into
   F32 projection scratch.
   F32 sample and velocity buffers implement Diffusers' two-stage Euler
   operation order. Reuse retains the previous video/audio velocities.
   At most two blocks, or two batches of short blocks, are queued on the GPU.
   A cancellation, checked before each block, takes effect once they end.
4. **VisualVAE:** the weights load during denoising if they fit next to the
   transformer. Fixed 256-pixel spatial tiles and seven-latent/22-frame
   temporal chunks preserve decoder context. Selected-frame decoding skips
   unrelated chunks and readback while retaining required model work.
5. **AudioVAE and output:** the weights load during video decoding. F32 decoder
   convolution uses bounded im2col/GEMM; left/right channels remain
   independent. Unused audio-encoder weights are excluded. FFmpeg receives
   bounded RGB/PCM streams and produces H.264/AAC with 24-fps video and stereo
   32-kHz audio.

Telemetry separates inspection, tokenization, loading, AdaLN precompute,
fresh denoiser forwards, sampler time, VAE work, media composition, faults,
swap, and memory peaks. `first_preview_ms` measures availability of the
requested frame set, not a streamed first frame.

## Measure

Use the [CLI examples](../../../models/minimax-h3.md) and `--profile` to record inspection, prompt,
loading, AdaLN precompute, fresh forwards, sampler, VAE, mux, faults/swap and
memory peaks. Record model/engine, seed, geometry, schedule and input hashes.
`first_preview_ms` is the requested frame set, not streamed first-frame latency.

`tools/gufo/h3_profile.py` handles telemetry; full generation requires explicit
`--allow-full-generation`. Routine iteration uses one block/forward or selected
frames with independent [quality gates](QUALITY.md), not full videos.
