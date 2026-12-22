# Binary, Nix closure, archive, Windows bundle & OCI size

On-demand reference for [SKILL.md](../SKILL.md). Covers every Gufo artifact surface, proven size levers with their mandatory build-time guards, and structural traps/floors.

---

## 1. Artifact surfaces & measurement commands

Measure every affected surface before and after a change (never optimize one surface while silently bloating another):

| Surface | Measurement Command | What to Check |
| --- | --- | --- |
| **Build tree (`build/release`)** | `du -sh build/release build/release/gufo` | Static archive size, Cargo target size, unstripped vs stripped binary. |
| **GPU fatbin & device debug** | `python3 tools/ci/check-device-code.py <binary>` & `readelf -SW <binary> \| grep hip_fatbin` | Every offload bundle compressed (`--offload-compress`); zero `.debug_info` in shipped device code objects; non-zero device code present. |
| **Nix NAR & runtime closure** | `nix path-info -sh ./result` (NAR), `nix path-info -Sh ./result` (closure), `nix-store -qR ./result \| wc -l` | Package size, total runtime closure size, store-path count. |
| **Closure dependency attribution** | `nix why-depends ./result <store-path>` | Exact path chain keeping a build-only or unexpected dependency alive. |
| **Runtime library closure** | `python3 tools/ci/check-runtime-libraries.py` | Undeclared `dlopen`/`LoadLibrary`/`/DELAYLOAD` loads, stale declarations, duplicate libraries. |
| **Portable Linux archive** | `python3 tools/ci/linux_artifact.py pack ... && verify ...` + `bwrap` with `/nix` hidden | Compressed archive size, `runtime/` directory count, zero host `/nix` leaks: `bwrap --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /lib64 /lib64 --tmpfs /nix ... ./gufo diagnose`. |
| **Windows bundle & ZIP** | `python3 tools/windows/stage_bundle.py ... && python3 tools/windows/check_bundle.py ...` | `gufo.exe` size, extracted bundle size, ZIP size, vendor binary tripwire. |
| **Kernel template/spill growth** | `python3 tools/ci/check-kernel-resources.py --compare <base-gufo> <cand-gufo>` | Net kernel instantiation growth, VGPR count, scratch spills (keep template instantiations tight when adding specialized kernels). |

### Dual-target `gfx1150;gfx1151` baseline accounting

Nix production packages build both RDNA 3.5 targets (`gfx1150;gfx1151`). Expected overhead over single-target `gfx1151` is roughly:
- `gufo` binary: ~+10 MiB (compressed dual-target `.hip_fatbin`)
- Nix runtime closure: ~+44 MiB (`gfx1150` rocBLAS/hipBLASLt kernels)
- Compressed OCI image: ~+29 MiB

Always confirm packaging scripts preserve **all** targeted architectures (never filter out non-`gfx1151` Tensile/hipBLASLt libraries).

---

## 2. Proven size levers & mandatory build-time guards

Every cut below must keep its automated guard green — **never eyeball removals**:

| Lever | Mechanism | Typical Savings | Mandatory Guard |
| --- | --- | --- | --- |
| **1. Computed runtime library closure** | Compute transitive PE normal+delay imports (Windows) and ELF `DT_NEEDED` via loader (Linux), unioned with declared dynamic loads in `src/platform/os/runtime_libraries.json` and `tools/ci/vendor-runtime-loads.json`. Drops unused ROCm libraries (MIOpen, rocSPARSE, hipTensor, rocRAND, rocFFT, OpenBLAS, hipRTC, hipDNN, etc.) and build-only Linux store paths (`libclang`, `python3`, `boost`, unpatched ROCr). | Windows ZIP **−56%** (extracted **−66%**); Linux archive **−20%**. | `tools/ci/check-runtime-libraries.py` + packaging **tripwire** (fails if a shipped vendor binary names an SDK/closure lib neither bundled nor explicitly declared unused) + duplicate-lib check + `verify`/`check_bundle.py`. |
| **2. Offload compression, device `-g0`, host zlib DWARF & linker GC** | Enable `--offload-compress` everywhere; `GUFO_DEVICE_DEBUG_INFO=OFF` (`-Xarch_device -g0`) on shipped presets/Nix (kept `ON` in `gpu-test`/`.#checked`); zlib host DWARF; thin archives; `-ffunction-sections`/`-fdata-sections` + `--gc-sections` + `--icf=safe` (`/OPT:REF /OPT:SAFEICF`); Rust `debug = 1` in release (`checked` keeps `debug = 2`). | `build/release` **−50%**; unstripped Linux `gufo` **−65%**; `.hip_fatbin` **−69% to −72%**; Windows `gufo.exe` **−82%**. Zero load-time regression. | `tools/ci/check-device-code.py` in Nix `installCheck` & Windows bundle check. Verify host `gdb`/`rocgdb`/`addr2line`/`eu-addr2line` and `gpu-test` `rocprofv3`/`isa_mix.py` remain intact. |
| **3. Strip `install(FILES)` prebuilt `.so`s** | `cmake --install --strip` skips `install(FILES)` targets like `libloom_text_embed.so`. Run `strip --strip-all` explicitly on the installed copy (keep build-tree copy unstripped). | Installed `libloom_text_embed.so` **−3.84 MB** across Nix, archive, OCI, `.deb` while keeping all `.dynsym` exports. | `COMMAND_ERROR_IS_FATAL ANY` if `strip` fails + `readelf --dyn-syms` export check. |
| **4. Scoped ICU data repackaging (`.devops/nix/icu`)** | Repackage only the declared ICU items (`keep.txt`) via `icupkg` + `genccode` and rewrite Gufo's RUNPATH — without rebuilding nixpkgs ICU, Boost, or XRT. | `libicudata.so`: `33.1 → 4.25 MB` (**−87%**); loaded ICU libs **−68%**. | `disallowedReferences` against nixpkgs ICU; build fails on `keep.txt` drift or missing deps; `icu_data_test` exercises every ICU service (verify via `strace -e openat -E ICU_DATA=...` + negative-control removal). |
| **5. Trimmed FFmpeg (`.devops/nix/ffmpeg.nix`)** | Drop encoder-only libs (x265, SVT-AV1, LAME, Xvid), shadowed decoders, unused protocols/devices/hwaccels/subtitles, and PulseAudio in production (devshell keeps full `ffmpeg-headless`). | FFmpeg closure **−69%** (`116 → 18` paths); Nix `.#default` closure / OCI **−166.4 MiB**. | `cmake/check_ffmpeg.cmake` runs as Nix `installCheck` AND `ffmpeg_capabilities_test` CTest (asserts exact lists + encode→probe→RGBA decode round-trip). |
| **6. Reproducible compressed static NPU streams** | Compress unrolled NPU instruction streams with reproducible `gzip -9` (`mtime=0`, no filename) and inflate at load via pure-Rust `gufo-gzip` (reusing already-linked `flate2`). | `qwen3pre` streams **16×** smaller (`16.3 → 1.0 MB`); `share/gufo/npu` **−78%**; Nix NAR **−15.3 MB** (~15 ms one-time inflate). | `npu_prefill_stream_test` checks uncompressed SHA-256 against IRON's recorded hash; `npu_instruction_file_test` tests corruption/truncation cases. |
| **7. Strip build-only Nix references** | Pass Cargo `--remap-path-prefix=<vendor>=/cargo-vendor` (drops ~152 MB `cargo-vendor-dir` panic-path refs) and `postFixup` `remove-references-to` for unstripped build-time libraries (`GUFO_LOOM_BUILD_LIBRARY`, ~28 MB). | Nix `.#default`/`.#release` runtime closure & OCI **−180 MB**. | `disallowedRequisites = [ cargoVendorDir ]` on all outputs; `installCheck` fails if `$out` references build-only `loom-runtime`. |
| **8. Scope extension deps & drop heavy C libs** | Require `packages[].pkg_config` only for *selected* extensions; replace heavy C/C++ runtime deps (`libsndfile`, `libsoxr`, `libjpeg-turbo`, `libpng`, `libcurl`) with compact pure-Rust equivalents where practical. | Shrinks Linux/Windows closures, eliminates `vcpkg` ports, and avoids Windows Defender DLL false positives. | `tools/ci/check-dependencies.py` + `check-runtime-libraries.py` + functional parity tests. |

---

## 3. Hard traps & structural closure floors

1. **Never use zstd for host DWARF debug compression:** On Nix, host `addr2line`, `objdump`, and `readelf` (binutils) lack zstd support. Switching from zlib to zstd saves only ~1% while breaking host symbolization. Always use **zlib**.
2. **Never override ICU, Boost, or `torchWithRocm` globally in Nix:** Global overrides cascade into rebuilding XRT, NPU designs, or 30+ ROCm/PyTorch derivations (110+ GiB RAM OOM). Always scope trims to Gufo's own package or RUNPATH.
3. **Preserve ELF loader library resolution order in `linux_artifact.py`:** Never sort runtime library paths alphabetically. Alphabetical order placed base `xrt-2.26/lib` before merged `xrt-amdxdna/lib`, breaking NPU discovery across Devlab.
4. **Watch the `install(FILES)` strip blind spot:** `cmake --install --strip` only strips `install(TARGETS)`, not `install(FILES)` prebuilt shared libraries.
5. **Respect the structural ROCm Nix closure floor:** Before attempting to eliminate `gcc-prefix` (~65 MB), `rocm-toolchain` (~89 MB), or `clr` (~640 MB) from Nix closures, run `nix why-depends ./result <store-path>`. Upstream ROCm libraries (`librocblas`, `libhipblaslt`, `librocroller`, `librocsolver`, `libhipblas`, `comgr`, `rocprofiler-register`) embed RUNPATH/string references to them, so removing Gufo's own references saves **0 MB** until upstream ROCm Nix packages are split.
6. **Keep distro packaging out of the engine repo:** `.deb`, AUR, and OCI packaging scaffolding lives in `gufo-org/toolboxes`, not in `gufo` (note: Debian `apt` ROCm packages also lack Gufo's `rocr-fixed-cwsr.patch` and pull compiler toolchains without `--no-install-recommends`).
