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
cmake --install build/release
```

- Add `-DGUFO_EXTENSIONS_FROM_LOCK=ON` to build only the official extensions,
  as releases do, or `-DGUFO_EXTENSIONS=<list>` to choose; each extension
  needs only its own libraries.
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
