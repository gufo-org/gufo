# Qwen3 dense-stack runtimes on the NPU: one fused decode token per dispatch
# (Qwen3Decoder) and whole-prompt prefill (Qwen3Prefill), over the generic NPU
# runtime in src/platform/npu. Their IRON designs are kernels/qwen3dec and
# kernels/qwen3pre, compiled by cmake/GufoNpuDesigns.cmake like the generic ones.
add_library(gufo_qwen_npu STATIC qwen3_decoder.cpp qwen3_weights.cpp
  qwen3_prefill.cpp dense_weights.cpp instruction_file.cpp cpu_team.cpp
  qwen3_cpu_draft.cpp)
# AVX2 and FMA, as in host_ops.cpp.
if(MSVC)
  set_source_files_properties(qwen3_weights.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  set_source_files_properties(qwen3_weights.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-O3")
endif()
# AVX-512, checked at run time; x86-64 Linux only (a stub elsewhere).
if(NOT WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  set_source_files_properties(qwen3_cpu_draft.cpp PROPERTIES COMPILE_OPTIONS
    "-mavx2;-mfma;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vbmi;-mavx512vnni;-mavx512bf16;-mgfni;-O3")
endif()
target_include_directories(gufo_qwen_npu PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(gufo_qwen_npu PUBLIC cxx_std_20)
target_link_libraries(gufo_qwen_npu PUBLIC gufo_npu PRIVATE gufo_gzip)
