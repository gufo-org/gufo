# Building Gufo (Windows / RDNA 3.5)

Windows x86-64 is a supported native build target for development, sharing
the source tree of the Linux production build. Production packages are cut
from the Linux build. The device toolchain differs: `clang-cl` and the HIP
runtime come from a TheRock SDK, MSVC supplies the C++ standard library and
the linker, and vcpkg supplies the libraries.

## Downloaded Windows releases

Extract the entire release ZIP before running `gufo.exe`, keeping its DLLs and
kernel directories beside it. Bundles include an LLVM OpenMP runtime built
from upstream LLVM 18.1.8 source under Apache-2.0 with LLVM exceptions, using
`libomp140.x86_64.dll` as required by the SDK. The license is included under
`llvm-openmp-LICENSE.txt`, with source provenance in `llvm-openmp-version.txt`.
The NPU runtime uses XRT from AMD's NPU driver, which the bundle does not
ship; without the driver, `gufo diagnose` warns `No XDNA NPU found` and the
GPU paths work as before. The compiled NPU programs ship in `npu\` beside
`gufo.exe`, so `--npu` (EmbeddingGemma 2, Qwen3-ASR, Qwen3-TTS) needs only
the driver; keep that folder with the executable.

The v0.24.0 ZIP omitted this DLL ([#801](https://github.com/gufo-org/gufo/issues/801)).
If it exits silently, including for `--help`, with status `0xC0000135`, the
Windows loader could not find a DLL. Use a subsequent fixed Gufo release when
available. For a local development workaround, install Microsoft's Visual
Studio Build Tools with the C++ workload and run Gufo from its x64 Native
Tools command prompt. Microsoft documents the LLVM OpenMP DLL under
`VC\Redist\MSVC\<version>\debug_nonredist\x64\Microsoft.VC*.OpenMP.LLVM`;
if necessary, copy that installed x64 DLL beside `gufo.exe` for local use.
Do not obtain DLLs from third-party download sites or replace system DLLs.
The ordinary VC++ Redistributable does not supply this LLVM runtime.
Microsoft's DLL is [not redistributable](https://learn.microsoft.com/en-us/cpp/build/reference/openmp-enable-openmp-2-0-support?view=msvc-170);
release packaging builds the upstream runtime instead.

## Building for Strix Point and Gorgon Point (gfx1150)

The release ZIP targets gfx1151. For a Radeon 880M or 890M, build with the
[gfx1150 TheRock 10.1.0 SDK](https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1150-10.1.0.tar.gz)
and `-DCMAKE_HIP_ARCHITECTURES=gfx1150` instead. The SDK and the selected
architecture must match; use a fresh build directory when changing targets.

The local build and packaging script automates this setup on Windows with
Visual Studio 2022, Git, Python 3 and Rust installed. From the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File tools/windows/build-strix-point.ps1 -Work D:\gufo-build
```

Use dedicated, short build paths without spaces and outside `C:\Users`. The
script checks the SDK archives, builds Qwen4-35B-A3B by default and produces a
ZIP and SHA-256 file.
It does not include model weights. `-Extensions "*"` selects all model
extensions; that configuration is not covered by the downstream hardware run.
Without IRON (see below) the ZIP has no NPU designs, which `--npu` needs.
This is a local packaging option, not an additional official release artifact.

## 1. Prerequisites

- **Hardware/driver:** AMD Strix Halo (gfx1151) with a current AMD graphics
  driver. Hosted builds without a GPU need none.
- **Visual Studio 2022 or 18** with the "Desktop development with C++"
  workload (MSVC x64).
- **Git**, **CMake ≥ 3.29**, **Ninja** (Visual Studio bundles both;
  `vs-env.cmd` puts them on `PATH`) and **Python 3**. The
  [Loom runtime](docs/models/loom.md#platforms), which the build compiles
  from source, needs **CMake ≥ 4.2**, newer than Visual Studio's; put a
  standalone CMake first on `PATH`, or leave Loom out with
  `-DGUFO_EXTENSIONS=<list>`.
- **Rust 1.89 or newer** from [rustup](https://rustup.rs), with the
  `x86_64-pc-windows-msvc` target. Rustup reads the pinned version from
  `rust-toolchain.toml`; Cargo builds the Rust components.
- **vcpkg**, a full clone (the manifest baseline resolves through its
  history), with `VCPKG_ROOT` set to it:

  ```cmd
  git clone https://github.com/microsoft/vcpkg.git C:\vcpkg && C:\vcpkg\bootstrap-vcpkg.bat
  setx VCPKG_ROOT C:\vcpkg
  ```

- **TheRock 10.1.0 for gfx1151**, AMD's
  [`therock-dist-windows-gfx1151-10.1.0.tar.gz`](https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1151-10.1.0.tar.gz)
  (sha256 `42698635d66eee273fd0ef580b68494aa2363a4fa6cf733db7806438863a8136`),
  extracted anywhere, with `HIP_PATH` set to that directory:

  ```cmd
  mkdir C:\TheRock\build
  tar -xzf therock-dist-windows-gfx1151-10.1.0.tar.gz -C C:\TheRock\build
  setx HIP_PATH C:\TheRock\build
  ```

  It is the ROCm release the Linux build uses, and the only SDK that CI builds
  and validates on Windows. From clang 24 (ROCm 10.1), `clang-cl` no longer
  passes its optimisation level to the device compile, so HIP sources that set
  no level of their own would build device code at `-O0` and decode up to
  hundreds of times slower; the build adds `/clang:-O3` for both compiles.
  The `windows-base` preset chain-loads
  `cmake/toolchains/windows-therock.cmake`, which takes `clang-cl` and the
  runtime from `HIP_PATH`. `clang-cl` ignores GCC-style options such as
  `-ffast-math`, `-ffp-contract=off` or `-fno-slp-vectorize`, with only a
  `-Wunknown-argument` warning; CMake files spell them
  `${GUFO_CLANG_OPTION}-ffast-math`, which adds the `/clang:` prefix there.
- **XRT Windows SDK 2.21**, Xilinx's
  [`xrt_windows_sdk.zip`](https://github.com/Xilinx/XRT/releases/download/2.21.75/xrt_windows_sdk.zip)
  (sha256 `ccc244c2c423588972ade76142cdc01049477aaa39a35be97e782b97eb7c5295`),
  extracted to `C:\xrt`, where configure finds it:

  ```cmd
  mkdir C:\xrt
  tar -xf xrt_windows_sdk.zip -C C:\xrt
  ```

  The NPU runtime compiles against its headers and import library. At run
  time Gufo uses the `xrt_coreutil.dll` that AMD's NPU driver installs in
  System32 (the driver ships XRT 2.21 too); without the driver it runs on the
  GPU only. Elsewhere, pass `-DXRT_DIR=<dir>/xrt_sdk/xrt/share/cmake/XRT`. Do
  not set `XILINX_XRT`: the driver's XRT then looks for its device plugin
  there and finds no NPU.
- **IRON** (mlir-aie with the Peano AIE compiler) in a Python 3.12 venv at
  `C:\iron`, where configure finds it. It compiles the in-tree NPU designs
  (`src\core\npu\kernels`) into `npu\` beside `gufo.exe`, which `--npu`
  needs. [`tools\windows\iron-requirements.txt`](tools/windows/iron-requirements.txt)
  pins the wheels with their sha256, the same versions as the Nix build, and
  CI installs from it:

  ```cmd
  py -3.12 -m venv C:\iron
  C:\iron\Scripts\python -m pip install -r tools\windows\iron-requirements.txt
  ```

  The designs compile on any x86 machine, no NPU needed. Most take seconds to
  a minute; `qwen3pre`'s 1024-row program takes far longer, because its MLIR
  verification grows faster than linearly with the program. IRON caches
  compiled designs in `GUFO_NPU_CACHE_HOME` (default `build\...\npu\.cache`),
  keyed on their sources, so a rebuild only recompiles a changed design; CI
  keeps that cache and the venv between runs. Configure takes Peano from the
  venv and `xclbinutil` from the XRT SDK, so neither goes on `PATH`.
  Elsewhere, pass `-DGUFO_IRON_PYTHON=<venv>\Scripts\python.exe`.
  Without IRON the build skips the designs and `--npu` fails with `NPU design
  ... not found`; `-DGUFO_NPU_DESIGNS_REQUIRED=ON` makes that a configure
  error instead (CI sets it).

## 2. Patch the SDK's HIP headers (once, and after every SDK reinstall)

MSVC 14.40+ conflicts with Clang's HIP math headers. The repository ships an
idempotent fixer, and configure stops with a pointer to it while the SDK is
unpatched:

```cmd
python tools\windows\patch_sdk_math.py %HIP_PATH%
```

## 3. Configure and build

```cmd
tools\windows\vs-env.cmd cmake --preset windows-release
tools\windows\vs-env.cmd cmake --build --preset windows-release
```

`vs-env.cmd` finds Visual Studio with `vswhere`, loads the x64 environment and
runs its arguments. From another `.bat` file, invoke it with `call`, or the
calling script stops after it. The first configure builds the dependencies
through vcpkg (ICU and OpenSSL take several minutes). The build produces
`build\windows-release\gufo.exe` and `gufo-server.exe`, with the TheRock
runtime DLLs and the `rocblas\` and `hipblaslt\` kernel libraries staged
beside them, and the NPU designs in `build\windows-release\npu\` (found from
the build tree; `cmake --install` puts them in `bin\npu\`).

For the host test suite, which needs no GPU:

```cmd
tools\windows\vs-env.cmd cmake --preset windows-cpu-test
tools\windows\vs-env.cmd cmake --build --preset windows-cpu-test
tools\windows\vs-env.cmd ctest --preset windows-cpu-ci
```

Some host suites stay Linux-only (they simulate `RLIMIT_FSIZE`, fork
themselves or fault libc symbols); their targets are off on Windows and the
Linux CI runs them.

**Faster rebuilds:** with `ccache` on `PATH`, CMake compiles C, C++ and HIP
through it. Configure with embedded debug information, because ccache cannot
cache objects that share a `/Zi` PDB:

```cmd
tools\windows\vs-env.cmd cmake --preset windows-release -DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded
```

## 4. Verify

```cmd
build\windows-release\gufo.exe diagnose
```

On a Strix Halo it reports `x86_64-windows`, the gfx1151 GPU and ROCm 10.1.0.
Then run a real model (a GGUF from Hugging Face, for example an unsloth
UD-Q4_K_XL build):

```cmd
build\windows-release\gufo.exe bench -p 2048 -n 128 <path\to\model.gguf>
build\windows-release\gufo.exe serve --port 8080 llm --model <path\to\model.gguf> --context 4096
```

Then `curl http://127.0.0.1:8080/ready` and POST to `/v1/chat/completions`.

## CI

[`.github/workflows/windows-build.yml`](.github/workflows/windows-build.yml) builds this
recipe on a hosted `windows-latest` runner, with the SDK archive, the vcpkg
packages and the compiler cache restored from the Actions cache. Its CPU checks
job builds `windows-cpu-test` and runs every CPU test and `cargo test`; its
bundle job builds `windows-release`. The bundle job installs IRON from `tools\windows\iron-requirements.txt` and
compiles the NPU designs into the bundle's `npu\` folder (failing if they are
missing). It also builds the upstream OpenMP runtime, extracts the packaged
bundle, checks every EXE/DLL's normal and delay imports against the bundle and
an explicit Windows system DLL list, and runs `--help`, `--version` and platform
diagnosis with a restricted `PATH`. The import check does not use the builder's
installed DLLs, so developer tools cannot conceal an omitted dependency.
On pull requests and manual dispatches, the
[Windows validation workflow](.github/workflows/devlab-windows.yml) downloads
the resulting bundle on Windows Strix Halo and runs `gufo diagnose`, requiring
the NPU check to pass, weight-free GPU tests, and one small model per family
through
[`tests/functional/family_smoke.py`](tests/functional/family_smoke.py):
EmbeddingGemma 2, Qwen3-ASR, Qwen3-TTS and Qwen3.8-27B.

## Gotchas

- If linking fails with `failed to write output 'gufo.exe': permission
  denied`, a `gufo serve` process is still running: stop it and rebuild.
- Keep `gufo.exe` with its folder. The staged runtime DLLs resolve relative
  to the executable, ahead of the older `amdhip64` the AMD driver installs in
  System32; copy the whole folder (`gufo.exe`, the DLLs, `rocblas\` and
  `hipblaslt\`).
- If configure fails with `Could not find a package configuration file
  provided by "XRT"`, extract the XRT SDK to `C:\xrt` (step 1) or pass
  `-DXRT_DIR`.
- If `gufo diagnose` warns `No XDNA NPU found` on a machine with the NPU
  driver, unset `XILINX_XRT` and remove any `xrt_coreutil.dll` beside
  `gufo.exe`.
- If `--npu` fails with `NPU design <name> not found`, the build had no IRON:
  install it (step 1) and reconfigure, or set `GUFO_NPU_DESIGNS` to a folder
  holding `<name>\`. If aiecc stops with `tool 'xclbinutil' not found`,
  configure could not find the XRT SDK's `xclbinutil.exe`.
- After reinstalling or upgrading the SDK, rerun the patch in step 2 and
  rebuild into a fresh build directory so the runtime stages again.
- TheRock's Windows `rocblas.dll` carries none of rocBLAS's own GPU kernels,
  only the Tensile libraries in `rocblas\`. From ROCm 10.1, rocBLAS runs an
  in-place GEMM (C == D) with one output row or column through its GEMV
  kernel on gfx11, which then fails with `hipErrorInvalidKernelFile`
  (status 6) and leaves the HIP context unusable. Beta-zero GEMMs pass
  `BetaZeroGemmC` (`include/gufo/ext/experimental/rocblas_gemm.hpp`) as C,
  which keeps them on Tensile with the bits TheRock 10.0 produced. hipBLAS
  runs every GEMM in place, so a call that can have one output row or column
  uses rocBLAS directly.

## NPU device test (developers)

With IRON installed (step 1), build and run the on-device design checks:

```cmd
tools\windows\vs-env.cmd cmake --preset windows-release -B build\npu-test -DBUILD_TESTING=ON
tools\windows\vs-env.cmd cmake --build build\npu-test --target npu_device_test npu_bfp_device_test npu_qwen3dec_device_test
build\npu-test\npu_device_test.exe build\npu-test\npu\q8gemm
```

It prints each product's error relative to a double reference (about 3e-5).

## External source extensions

Use the [extension distribution recipe](docs/internal/extension-distribution.md#native-windows-and-zip-recipe)
for vcpkg dependency preflight, external source selection, CMake installation,
license/data staging and fresh-ZIP runtime checks. Declared metadata dependencies
do not install additional vcpkg ports automatically.
