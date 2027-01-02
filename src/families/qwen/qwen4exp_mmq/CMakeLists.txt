# Vendored llama.cpp quantized GEMM/GEMV tier shared by the qwen4exp models
# (Qwen3.8-Flash-Next, Qwen4-35B-A3B). See VENDOR.md. HIP builds only.
set(QWEN4EXP_MMQ_SOURCES
  qwen4exp_ggml_stubs.hip.cpp
  qwen4exp_mmq.hip.cpp
  mmid.hip.cpp
  head_screen.hip.cpp
  head_sketch_estimate.hip.cpp
  mtp_shortlist.hip.cpp
  q6k_head_screen.hip.cpp
  bf16_head_screen.hip.cpp
  mmvq.hip.cpp
  dense_fused.hip.cpp
  moe_fused.hip.cpp
  moe_wave32.hip.cpp
  quantize.hip.cpp)

add_library(gufo_qwen_qwen4exp_mmq STATIC ${QWEN4EXP_MMQ_SOURCES})
set_source_files_properties(${QWEN4EXP_MMQ_SOURCES} PROPERTIES LANGUAGE HIP)
set_target_properties(gufo_qwen_qwen4exp_mmq PROPERTIES
  HIP_STANDARD 17
  HIP_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(gufo_qwen_qwen4exp_mmq PRIVATE
  GGML_HIP_NO_VMM ENGINE_ENABLE_HIP=1)
target_compile_options(gufo_qwen_qwen4exp_mmq PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)
target_include_directories(gufo_qwen_qwen4exp_mmq SYSTEM PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_mmq PUBLIC hip::host roc::hipblas)
