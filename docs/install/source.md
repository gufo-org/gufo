# Build from source

Build Gufo from a checkout, with Nix for the pinned toolchain or with your
distribution's packages.

From a checkout, `nix build` gives `./result/bin/gufo` with the pinned
toolchain: GCC 16.2 and ROCm 10.1.0. Without Nix, install these first:

| Dependency | Used for |
| --- | --- |
| C++20 compiler, CMake 3.21+, Ninja, pkg-config | Building |
| ROCm HIP, hipBLAS, hipBLASLt, rocBLAS, hipCUB, rocPRIM, rocWMMA | GPU execution |
| XRT with the amdxdna plugin, libuuid headers | NPU execution |
| ICU, libwebp, OpenSSL (tests only) | Tokenization, images, test hash references |
| Rust 1.89 or newer, libopus | PNG encoding; PNG, JPEG, WAV and audio decoding |
| FFmpeg libraries | EmbeddingGemma 2 only |
| CMake 3.26+ (4.2+ on Windows), Python 3.12+, network access | Building the [Loom runtime](../models/loom.md#platforms) from its pinned release |
| `ffmpeg` and `ffprobe` | Video and audio output |

On Debian or Ubuntu, with
[AMD's ROCm repository](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)
set up:

```sh
sudo apt install build-essential cmake ninja-build pkg-config \
  libicu-dev libssl-dev libwebp-dev libopus-dev uuid-dev \
  libavformat-dev libavcodec-dev libavutil-dev libswscale-dev ffmpeg \
  libhipblas-dev libhipblaslt-dev librocblas-dev \
  libhipcub-dev librocprim-dev librocwmma-dev
cmake --preset release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build --preset release --parallel 4
cmake --install build/release --strip
```

- Add `-DGUFO_EXTENSIONS_FROM_LOCK=ON` to build only the official extensions,
  as releases do, or `-DGUFO_EXTENSIONS=<list>` to choose, as in
  [build fewer models](#build-fewer-models).
- The default targets Strix Halo. On Strix Point (`gfx1150`), add `-DCMAKE_HIP_ARCHITECTURES=gfx1150`, or `"gfx1150;gfx1151"` for a binary that runs on both, as the Nix package and the container do. ROCm's BLAS libraries must carry the same targets.
- XRT has no distribution package. Build it with its plugin from
  [xdna-driver](https://github.com/amd/xdna-driver), which installs to
  `/opt/xilinx/xrt`; for another prefix, set `XILINX_XRT` to it. The Nix
  build pins the pair in [`.devops/nix/xrt`](../../.devops/nix/xrt/default.nix).
  Only `lib/gufo/libgufo_npu_xrt.so`, which Gufo loads on first NPU use,
  links XRT: `gufo` starts without XRT and runs on the GPU, and libraries
  bundled in XRT's `lib` directory never replace the ones `gufo` links.
- If CMake can't find ROCm, pass `-DCMAKE_PREFIX_PATH=/opt/rocm`, and
  `-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++` if it picks a system Clang.
- The Nix build applies a [ROCm runtime patch](../../.devops/nix/patches/rocr-fixed-cwsr-rocm10.patch)
  that keeps GPU queues resident under memory pressure on Strix Halo. Apply it
  to your ROCm for the same behavior.

Different compilers or math libraries can change results slightly; Gufo's
published numbers use the Nix toolchain.

## Build fewer models

Each model family is an **extension** compiled into `gufo`. Releases include
every official one. To get a smaller binary and fewer build dependencies,
list only the extensions you run, separated by `;`. This text-generation
build keeps the Qwen models:

```sh
cmake --preset release -DCMAKE_INSTALL_PREFIX="$HOME/.local" \
  -DGUFO_EXTENSIONS="qwen;qwen38_flash_next;qwen4_35b_a3b"
cmake --build --preset release --parallel 4
cmake --install build/release --strip
```

Configure prints the choice as `gufo: extension mode=explicit;
included=[...]; excluded=[...]`, and fails on an unknown name. Change the
list by configuring again with a new value.

| Extension | Models | Needs beyond the core dependencies |
| --- | --- | --- |
| `qwen` | Qwen3.8 27B | Nothing |
| `qwen38_flash_next` | Qwen3.8 Flash-Next | Nothing |
| `qwen4_35b_a3b` | Qwen4 35B-A3B | Nothing |
| `deepseek41flash` | DeepSeek V4.1 Flash | Nothing |
| `inkling2` | Inkling 2 Mini | Nothing |
| `nemochonk_nano` | NemoChonk Nano 95B-A7B | Nothing |
| `loom` | [Loom packages](../models/loom.md) | The Loom runtime, `lib/gufo/libloom_text_embed.so`: built from its pinned release with CMake 3.26+, Python 3.12+ and network access, unless pkg-config finds `loom-text-embed` |
| `clef_2` | Clef-2 | Nothing |
| `embedding_gemma2` | EmbeddingGemma 2 | The FFmpeg libraries `libavformat`, `libavcodec`, `libavutil` and `libswscale`, for video input |
| `qwen3_reranker` | Qwen3-Reranker 0.6B | Nothing |
| `qwen3_asr` | Qwen3-ASR 1.7B | Nothing |
| `qwen3_tts` | Qwen3-TTS 12Hz 1.7B | Nothing |
| `qwen_image_21` | Qwen-Image-2.1 | Nothing |
| `minimax_h3` | MiniMax H3 FL2VA | Nothing |
| `yue2` | YuE2 3B | Nothing |

Every build needs the rest of the dependency table above. The FFmpeg
libraries are needed only by `embedding_gemma2`, and the Loom runtime's
tools only by `loom`; the `ffmpeg` and `ffprobe` programs serve the media
endpoints in every build.

The NPU designs that `--npu` runs (EmbeddingGemma 2, Qwen3-ASR and
Qwen3-TTS) compile when `GUFO_IRON_PYTHON` names a Python with mlir-aie, as
in `nix develop`. Without one, the build skips them; point
`GUFO_NPU_DESIGNS` at the designs of another build to use `--npu`.

`--strip` removes symbols and debug information from the installed `gufo`
and its libraries; the build tree keeps them. Install without it when you
debug or profile.

A model whose extension you left out doesn't load: `gufo serve --model` stops
before reading weights, with an error such as `No text provider found for
model architecture`.

As of December 2026, for `gfx1151` without NPU designs, the build above installs 42 MB with a 40 MB
`gufo`, against 94 MB and 64 MB for every official extension; its build tree
is 2.4 GB against 3.0 GB.
