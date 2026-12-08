# NPU dispatch libraries named .dll on Windows

On Windows, `gufo_npu_design` (`cmake/GufoNpuDesigns.cmake`) now declares and
installs each program's dispatch library as `<program>_dispatch.dll`, the
suffix IRON gives it; other platforms keep `<program>_dispatch.so`.
`Q8Gemm::Open`, `BfpGemm::Open` and `Qwen3Decoder::Open` load the library with
the platform's suffix.

Compatibility: Windows only. A design script built with `gufo_npu_design` and
default outputs must write `<program>_dispatch.dll` on Windows, for example
`<program>_dispatch` plus the suffix of IRON's `get_dispatch_lib_path()`.
`DispatchLibrary::Open` is unchanged and loads whatever path it is given.
