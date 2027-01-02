# Qwen-Image-2.1 quality

**Generation and editing pass the retained independent checks.** The reference
is the [official Diffusers pipeline](../../../../src/models/qwen_image_21/UPSTREAM.md),
with original BF16 safetensors, identical prompts/reference images and shared
initial noise. [Measured evidence](artifacts/qualification.json).

| Complete image, 40 steps | Final latent cosine | Decoded-image relative L2 | PNG PSNR |
| --- | ---: | ---: | ---: |
| Generate a red cube, 256×256 | 0.999912 | 0.008965 | 48.33 dB |
| Edit the cube to blue, 256×256 | 0.999933 | 0.002979 | 56.58 dB |
| Edit a teapot to blue and add a steaming cup, 1024×1024 | 0.999975 | 0.006881 | 51.85 dB |

Images were checked for the requested color/object and scene preservation.
Higher cosine/PSNR and lower relative L2 mean closer numerical agreement;
they are not prompt-adherence or aesthetic scores.

| Check | Result |
| --- | --- |
| 137 blocks with identical inputs | Worst relative L2 0.003054; all pass the 0.01 limit |
| Tokenizer and flow schedule | Exact |
| Native attention versus FP64 | Relative L2 below 0.0025 over 1–8230 keys, BF16 output included ([Packed attention](#packed-attention)) |
| Edit noise | Stable seed/pixel hashing; reference order, dimensions and alpha covered; generation seeds unchanged |
| Server | Generation/edit seed replay, independent `n=2`/concurrent seeds, size changes and disconnect recovery pass |
| Client compatibility | Two-reference multipart editing and generation pass through llama-swap, including aliases and non-square output |

References use the official 1024² conditioning area. **Limits:** these three
complete trajectories are not a broad typography/composition/perceptual corpus.
BF16 reduction order prevents bit-identical images across runtimes. Edit seeds
bind reference pixels to avoid reusing the noise that generated a source image;
cross-runtime comparisons must share actual noise, not just a numeric seed.
Latest full-resolution edit qualification: October 2, 2026.

## Reproduce

```sh
nix develop -c cmake --build --preset gpu-test \
  --target qwen_image_21_test qwen_image_21_kernel_test qwen_image_21_probe
nix develop -c ./build/gpu-test/qwen_image_21_kernel_test
nix develop -c ./build/gpu-test/qwen_image_21_probe "$MODEL_DIR" /tmp/native-image \
  'Change the cube to blue.' 256 2 /tmp/reference.png
nix develop -c env MIOPEN_FIND_MODE=2 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
  python3 tools/models/qwen_image_21/reference.py --model "$MODEL_DIR" \
  --native /tmp/native-image --output /tmp/official-image --teacher-force \
  --prompt 'Change the cube to blue.' --size 256 --steps 2 --image /tmp/reference.png
```

Teacher forcing checks conditioning inputs before replacing them and isolates
block arithmetic. For complete trajectories, use 40 steps and `--trajectory`
on the probe, then omit `--teacher-force`. `--skip-decode` gives a faster latent
comparison while investigating. Raw tensors/images stay outside Git.

## Qwen-Image-2.1-Turbo

Reference: Diffusers `aaf57d03a3edfbd9de457d2872417a92f149a91d`, which reads the
checkpoint's `sample_sigmas`, with shared initial noise at 256×256 and 8 steps.

| Check | Result |
| --- | --- |
| Schedule and tokenizer | Exact |
| Matched-input blocks | Generation: 297, worst relative L2 0.0073; editing: 346, worst 0.0048 (limit 0.01) |
| Generation trajectory | Final-latent cosine 0.99995; PNG 45.5 dB |
| Single-reference edit trajectory | Final-latent cosine 0.99991; PNG 50.2 dB |
| Original-plus-mask edit trajectory | Final-latent cosine 0.999829; PNG 40.6 dB |
| Masked inpainting trajectory | Final-latent cosine 0.999981; PNG 57.1 dB ([Inpainting](#inpainting)) |
| Server | Default and explicit 8 steps, seed/edit/mask replay, independent `n=2`/concurrent seeds, size changes, transparency, disconnect recovery and invalid-step rejection pass |

Use the commands above with 8 steps, `--model-revision`/`--diffusers-revision`
for the record, and `check_server.py --steps 8`. The pinned Diffusers revision
needs `huggingface_hub>=1.32`. Fixtures:
[original](artifacts/turbo-editing-input.png) and [mask](artifacts/turbo-editing-mask.png).
These checks compare against the Turbo reference, not the base model's quality.

## Inpainting

The pinned Diffusers revisions have no Qwen-Image-2.1 inpaint pipeline. The
reference is `QwenImage21Pipeline` at `aaf57d03a3edfbd9de457d2872417a92f149a91d`
with the `mask_latents` blend of its Qwen-Image `pipeline_qwenimage_inpaint.py`
applied in `callback_on_step_end`, and Diffusers' mask preprocessing (binarized
at 0.5, nearest token). Both runs share the initial noise; 256×256, seed 42,
the [original](artifacts/turbo-editing-input.png) and a 16-pixel-aligned
[mask](artifacts/inpaint-mask.png) (white repaints), prompt "A small blue
ceramic bowl on a white table against a plain white wall".
[Measured evidence](artifacts/qualification.json) (`inpaint*` trajectories),
2026-12-15, Torch 2.14.1, Transformers 5.17.0.

| Masked edit trajectory | Steps | Final latent cosine | PNG PSNR | Kept region PSNR |
| --- | ---: | ---: | ---: | ---: |
| Base, strength 1 | 40 | 0.999973 | 53.6 dB | 44.2 dB |
| Base, strength 0.75 | 30 of 40 | 0.999981 | 58.0 dB | 47.0 dB |
| Turbo, strength 1 | 8 | 0.999981 | 57.1 dB | 42.8 dB |
| Turbo, strength 0.75 | 6 of 8 | 0.999947 | 47.0 dB | 39.6 dB |

Token masks are identical; the start latent agrees with cosine 0.999981.
Kept region PSNR compares Gufo's image with the Lanczos-resized original
outside the mask (49.0-50.0 dB at least 16 pixels from it, where the VAE
decoder no longer mixes in repainted blocks); inside it, 8.0-11.8 dB. The
bowl is blue in every image, and the table and wall are unchanged
([Turbo output](artifacts/inpaint-turbo-output.png)). Server checks: the
`img2img` mask equals the OpenAI edit mask, inverted masks and seeded replay
give identical PNGs, and kept pixels stay at least 30 dB at 512×512
(35.95 dB measured).

```sh
nix develop -c ./build/gpu-test/qwen_image_21_probe "$MODEL_DIR" /tmp/native-mask \
  "$PROMPT" 256 8 - --trajectory --init "$ORIGINAL" --mask "$MASK" [--strength S]
python3 tools/models/qwen_image_21/reference.py --model "$MODEL_DIR" \
  --native /tmp/native-mask --output /tmp/official-mask --prompt "$PROMPT" \
  --size 256 --steps 8 --init-image "$ORIGINAL" --mask "$MASK" [--strength S]
```

Run the reference outside `nix develop` (with a Torch whose HIP runtime matches
its own ROCm libraries); the dev shell's ROCm 10.1 libraries crash a Torch
built for ROCm 7.2 at its first kernel launch.

## Packed attention

The attention kernel of the transformer and both prompt encoders rounds each
probability to FP16 before the value product, which then runs on the same matrix
instructions as the projections. Scores, the online softmax and all sums stay
FP32, and the BF16 output keeps 8 of FP16's 11 significant bits. The former
kernel multiplied FP32 probabilities, so seeded images change in detail, as they
do with any other rounding order.

Both kernels were compared with the same Turbo reference: Diffusers
`aaf57d03a3edfbd9de457d2872417a92f149a91d` on the CPU (Torch 2.16.0,
Transformers 5.17.0), shared initial noise, seed 42, 256×256 unless noted, eight
steps, Windows build of `ae2856c35` with and without the change, 2026-12-23.

| Complete trajectory | Final latent cosine | Former kernel | PNG PSNR | Former kernel |
| --- | ---: | ---: | ---: | ---: |
| Generation | 0.999980 | 0.999981 | 49.4 dB | 50.3 dB |
| Edit, one reference | 0.999896 | 0.999905 | 49.4 dB | 51.7 dB |
| Edit, original plus mask | 0.999951 | 0.999949 | 53.2 dB | 52.6 dB |
| Inpainting, strength 1 | 0.999889 | 0.999876 | 51.1 dB | 46.4 dB |
| Inpainting, strength 0.75 | 0.999895 | 0.999893 | 55.1 dB | 54.5 dB |
| Generation, 512×512 | 0.999926 | 0.999955 | 41.7 dB | 42.2 dB |

The trajectories amplify the last bit of every BF16 result, so neither kernel is
closer throughout. With identical inputs, where such differences cannot
accumulate, every block stays within the 0.01 limit:

| Matched-input blocks | Generation | Edit |
| --- | ---: | ---: |
| Vision encoder, 27 blocks | – | 0.0023 |
| Text encoder, 36 blocks | 0.0030 | 0.0054 |
| VAE encoder, 5 blocks | – | 0.0058 |
| Transformer, 32 blocks × 8 steps | 0.0020 | 0.0023 |
| VAE decoder, 5 blocks | 0.0061 | 0.0063 |

Values are the worst relative L2 error, measured on an earlier revision of this
change; the other comparisons in this section use the final one. The largest
attention value was 80 in the transformer, 47 in the text encoder and 12 in the
vision encoder; FP16 holds 65,504.

Seven 512×512 generations with other prompts and seeds were also compared with
exact attention (compensated FP32 scores, FP64 softmax and sums). Mean PNG PSNR
is 38.0 dB, and 37.1 dB for the former kernel. Exact attention with 1e-6 relative
noise ahead of its BF16 rounding reaches 36.4 dB, so that both kernels differ
from it by no more than last-bit noise does.

Forty steps amplify such noise further, up to a different layout. Three
1024×1024 generations with the base model and one prompt, against the image of
the former kernel:

| Seed | Packed attention | Former kernel with 1e-6 relative noise |
| ---: | ---: | ---: |
| 11 | 31.4 dB | 30.4 dB, and 30.2 dB for -1e-6 |
| 12 | 43.0 dB | 39.6 dB |
| 13 | 47.4 dB | 48.6 dB |

With seed 11, the former kernel drew one sign with unreadable text and a second
one with the requested text. The packed kernel and the former one with either
noise draw one sign with the requested text.

## ROCm 10.1 migration

Focused cross-compiler checks, matched controls and remaining limits are in
[ROCM.md](ROCM.md). The original reference fixtures and tolerances above are
unchanged; migration measurements use separately recorded controls.

## LoRA adapters

Base generation without adapters is the qualified path above and must stay
pixel-identical to a build without adapter support. With adapters, the merged
BF16 weights are compared with an independent FP64 numpy reference of the
[ComfyUI semantics](../../../../src/models/qwen_image_21/UPSTREAM.md#lora-adapters),
for every patched tensor of one published file per layout, at scale 0.8.

**Gates per tensor:** at most 1 BF16 ULP from the correctly rounded FP64
result, for at most 0.1% of the elements differing; relative L2 at most 0.01;
a non-zero update; unpatched tensors bit-identical to the checkpoint. Where
the update cancels the weight (`|W + ΔW|` far below `|W|`) or the rank-r product
cancels itself, any FP32 merge, including ComfyUI's, can be several BF16 ULPs of
the tiny result away; such elements must instead be within 2⁻⁸ BF16 ULP at the
scale of `|W|` plus the summed magnitudes of the `B·A` terms.
Their count is reported separately.

| Layout | File (revision) | Max ULP / cancellations | Mismatch | Relative L2 |
| --- | --- | ---: | ---: | ---: |
| PEFT, fused `gate_up`, F16 | `Danrisi/samsung_qwen2.1` (`299e8dbe`) | 11968 / 226 | 1.0e-5 | 1.6e-3 |
| DiffSynth `.default` | `prithivMLmods/Qwen-Image-2.1-Voxel-Style` (`b4ccfe93`) | 102 / 134 | 9.1e-6 | 1.6e-3 |
| PEFT `transformer.`, non-block targets | `Viggle/Qwen-Image-2.1-viggle-turbo` (`009a44a8`) | 56 / 27 | 8.6e-6 | 1.6e-3 |
| PEFT, metadata alpha | `PrunaAI/P-Q-Image-2.1` (`b479282e`) | 11462 / 30 | 8.1e-6 | 1.4e-3 |
| PEFT `diffusion_model.transformer.` | `xingewh/...-r256_comfy` (`53d988bf`) | 54 / 11 † | 2.5e-5 | 1.7e-3 |
| `base_model.model.` `.default`, F32 | `orwelian84/UltraTex-Qwen-Image-2.1` (`3afb07ac`) | 272 / 162 † | 1.9e-5 | 1.7e-3 |
| Bare `.lora_A` | `Haverbex/Qwen-Image-2.1-UltraFast` (`a99bedb7`) | 4 / 4 | 4.2e-6 | 6.7e-4 |
| Bare `.lora_down`, full weights stripped | `alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs` (`f7545234`) | 11341 / 106 | 3.4e-5 | 1.6e-3 |
| Diffusers `.lora.down.weight`, F32 | `lightx2v/Qwen-Image-2.1-Lightning` (`6b0a1176`) | 11902 / 327 | 1.4e-5 | 1.7e-3 |
| `.lora_down.weight` + `.alpha` | `t8star/Qwen-Image-2.1-viggle-turbo-4step-r64-comfy` (`a425c6ee`) | 54 / 10 † | 2.5e-5 | 1.7e-3 |
| Kohya + `.alpha` | `liueeeeaa/qwen-image-21-...-comfy-fused` (`80d38cd8`) | 12328 / 248 † | 2.4e-5 | 1.7e-3 |
| `.diff` with variable ranks | `nynxz/Qwen-Image-2.1` (`011b97bb`) | 11400 / 32 | 1.0e-5 | 1.6e-3 |
| DoRA, fused `gate_up` | `e-n-v-y/Qwen-Image-2.1-Fix` (`5b2c7be6`) | 12114 / 479 | 1.3e-5 | 1.7e-3 |
| PEFT + `.alpha` | `e-n-v-y/Qwen-Image-2.1-Fix-v2.0` (`045f6828`) | 23882 / 162 | 1.5e-5 | 1.7e-3 |

All gates pass on gfx1151 for every compared tensor. † Files over 600 MB: blocks 0, 15
and 31 plus every non-block tensor, with the unpatched ones bit-identical. This scale is never
below the earlier `max(|W|, |ΔW|)`, under which every file passed (worst 2⁻⁸,
Samsung, where one rank-16 product cancels and a sequential FP32 merge gives the
same value). Re-checked under it, Samsung, Lightning, `.diff` and DoRA stay
below 3e-5 BF16 ULP. Samsung at scale -0.5 and DoRA at scale 1.0 also pass.

| Check | Result |
| --- | --- |
| No adapters: probe trajectory, 1024² generation and edit versus main | Byte-identical: all 59 probe outputs (trajectories, tokens, PNGs); HTTP denoising 93.43-93.52 s versus 93.41-93.57 s on main |
| Switching A → B → A → A+B → none: rebuilt weights bit-identical, only changed targets rebuilt | Pass for 3 pairs (low-rank, DoRA, `.diff` and non-block targets): 0 mismatches |
| Seeded replay with the same `loras`; base → adapter → base images | Identical PNGs for base → Voxel → base, Voxel → Samsung → Voxel and a repeated request |
| Matched-seed 1024² image with and without a style adapter | Genshin TCG: cel-shaded 2D art versus a painterly render; phone-photo: handheld snapshot look; Voxel edit: block geometry |
| Rejected at startup: Qwen-Image Edit-2509, training auxiliary, Fun-Acc | Exit 1; each message names the first offending key |

### Reproduce

```sh
nix develop -c cmake --build --preset gpu-test \
  --target qwen_image_21_lora_test qwen_image_21_kernel_test qwen_image_21_lora_dump
nix develop -c ./build/gpu-test/qwen_image_21_lora_dump "$MODEL_DIR" /tmp/lora-dump \
  --lora style="$LORA" --scale 0.8
nix shell --impure --expr 'with (builtins.getFlake "nixpkgs").legacyPackages.x86_64-linux;
  python3.withPackages (p: [p.numpy])' -c python3 tools/models/qwen_image_21/lora_reference.py \
  --model "$MODEL_DIR" --lora "$LORA" --scale 0.8 --dump /tmp/lora-dump > lora.json
nix develop -c ./build/gpu-test/qwen_image_21_lora_dump "$MODEL_DIR" \
  --switch-check a="$LORA_A" b="$LORA_B"
```

The dump writes every patched tensor as FP32 (several GB for large adapters);
`--tensor SUBSTRING` limits it to matching tensors, including unpatched ones,
which the reference requires to equal the checkpoint. `lora_reference.py
--derive-strip OUT` copies a file without its full replacement weights.

## First-Block Cache

Opt-in step caching (`--cache-threshold` > 0) trades exact multi-step
trajectory fidelity for throughput on the 40-step base checkpoint; it is
disabled by default (`0`). With the flag omitted, `1024×1024` 40-step output
is bit-for-bit identical to untouched `v0.46.0` (SHA-256 verified, infinite
PSNR, SSIM `1.0000`).

Compared against the untouched 40-step BF16 baseline on Strix Halo (`gfx1151`,
Linux `7.0.0-56-generic`, ROCm 10.1.0, 2027-01-01):

| Case (40 steps unless noted) | `t=0.05` PSNR / SSIM | `t=0.08` PSNR / SSIM | `t=0.12` PSNR / SSIM | `t=0.16` PSNR / SSIM |
| --- | ---: | ---: | ---: | ---: |
| Watercolor owl, 1024² | 36.50 dB / 0.9909 | 20.71 dB / 0.9158 | 18.69 dB / 0.8602 | 19.08 dB / 0.8468 |
| Watchmaker portrait, 1024² | — | 33.69 dB / 0.9760 | — | — |
| Tokyo neon typography, 1024² | 37.30 dB / 0.9893 | 23.25 dB / 0.8565 | 22.98 dB / 0.8429 | 21.36 dB / 0.8307 |
| Brutalist library, 1664×928 | — | 21.49 dB / 0.8259 | — | — |
| Steampunk isometric, 1024², CFG 3.0 | 25.82 dB / 0.9807 | 15.69 dB / 0.8082 | 14.75 dB / 0.7503 | 13.78 dB / 0.7041 |
| Edit, 1 reference (kintsugi bowl), 1024² | 51.75 dB / 0.9968 | 45.43 dB / 0.9925 | 38.90 dB / 0.9924 | 38.59 dB / 0.9917 |
| Masked inpainting, 1024², strength 1 | — | 36.05 dB / 0.9941 | — | — |
| Espresso machine, 1024², 20 steps | — | 44.30 dB / 0.9958 | — | — |

On visual review, `0.05` preserves fine line art, typography, portraits and
edits with negligible difference; `0.08` keeps portraits, edits, inpainting
and typography sharp at ~2.1× speedup with slight softening on dense high-frequency
CFG line art; `0.12` and `0.16` remain very usable for rapid iteration and
1-reference editing (`38.6–38.9 dB` / SSIM `0.992`), with softer neon glow and
ink linework on complex generation prompts. The full `[0, 1]` range stays open.
