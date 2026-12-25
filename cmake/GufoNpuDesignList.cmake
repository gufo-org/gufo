# The in-tree NPU designs (<name>/ under a GUFO_NPU_KERNELS directory), for gufo_npu_design
# (GufoNpuDesigns.cmake). Included by the main build and by the standalone
# designs-only project (cmake/npu-designs), which Nix builds as a derivation of
# its own so CI reuses it until a design changes.
gufo_npu_design(q8gemm)
gufo_npu_design(qwen3dec EXTRA_OUTPUTS qwen3dec_layout.txt)
set(prefill_rows 128 256 384 512 640 768 1024)
list(TRANSFORM prefill_rows REPLACE "(.+)"
  "qwen3pre_\\1.xclbin;qwen3pre_\\1.bin.gz;qwen3pre_\\1.bin.sha256;qwen3pre_\\1_plan.txt"
  OUTPUT_VARIABLE prefill_outputs)
gufo_npu_design(qwen3pre VARIANTS ${prefill_rows} OUTPUTS ${prefill_outputs})
set(encoder_rows 128 256 384 512 768 1024)
list(TRANSFORM encoder_rows REPLACE "(.+)"
  "qwen3aud_\\1.bin.gz;qwen3aud_\\1.bin.sha256;qwen3aud_\\1_plan.txt"
  OUTPUT_VARIABLE encoder_outputs)
gufo_npu_design(qwen3aud VARIANTS ${encoder_rows}
  OUTPUTS qwen3aud_256.xclbin qwen3aud_1024.xclbin ${encoder_outputs})
gufo_npu_design(bfpgemm PROGRAMS bfpgemm bfpgemm_s)

if(GUFO_NPU_DESIGNS_AVAILABLE)
  get_property(artifacts GLOBAL PROPERTY GUFO_NPU_ARTIFACTS)
  list(JOIN artifacts "\n" manifest)
  file(WRITE "${CMAKE_BINARY_DIR}/npu-artifacts.txt" "${manifest}\n")
  if(WIN32)
    set(destination "bin/npu")
  else()
    set(destination "share/gufo/npu")
  endif()
  # Per-design Nix outputs are combined before the application installs the
  # complete manifest. A selected standalone build has only a partial list.
  if(NOT GUFO_NPU_DESIGN)
    install(FILES "${CMAKE_BINARY_DIR}/npu-artifacts.txt" DESTINATION "${destination}")
  endif()
endif()
