# BF16 eager-parity Qwen3 operators shared by the safetensors models. Compiled
# only with the HIP backend.
add_library(gufo_qwen_eager STATIC
  eager_attention.hip
  blas.cpp
  causal_attention.hip
  decode_program.hip
  eager_ops.hip
  packed_rows.hip
  program_run.cpp
  prompt_program.hip
  tiled_gemm.hip)
set_source_files_properties(eager_attention.hip blas.cpp causal_attention.hip decode_program.hip eager_ops.hip packed_rows.hip prompt_program.hip tiled_gemm.hip PROPERTIES LANGUAGE HIP)
target_include_directories(gufo_qwen_eager PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_definitions(gufo_qwen_eager PUBLIC ENGINE_ENABLE_HIP=1)
target_link_libraries(gufo_qwen_eager PUBLIC gufo_qwen_hip_common hip::host roc::hipblaslt)
# The fused attention keeps the options it was tuned with in Qwen-Image-2.1.
set_source_files_properties(eager_attention.hip
  TARGET_DIRECTORY gufo_qwen_eager
  PROPERTIES COMPILE_OPTIONS
  "${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffp-contract=off;-gline-tables-only;-Xarch_device;-mllvm=-amdgpu-sched-strategy=iterative-ilp")
