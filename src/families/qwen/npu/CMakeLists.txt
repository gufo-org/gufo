# Qwen3 dense-stack runtimes on the NPU: one fused decode token per dispatch
# (Qwen3Decoder) and whole-prompt prefill (Qwen3Prefill), over the generic NPU
# runtime in src/platform/npu. Their IRON designs are kernels/qwen3dec and
# kernels/qwen3pre, compiled by cmake/GufoNpuDesigns.cmake like the generic ones.
add_library(gufo_qwen_npu STATIC qwen3_decoder.cpp qwen3_prefill.cpp
  instruction_file.cpp)
target_include_directories(gufo_qwen_npu PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(gufo_qwen_npu PUBLIC cxx_std_20)
target_link_libraries(gufo_qwen_npu PUBLIC gufo_npu PRIVATE gufo_gzip)
