# The shared qwen4exp engine. Built only when a model extension links it.

# HIP-free parts: continuation layout and disk-cache identity, bench YaRN,
# the TP=2 weight partition, RDMA GID selection and exchange order, and the
# image prompt context a TP=2 peer receives.
add_library(gufo_qwen_qwen4exp_engine_host STATIC EXCLUDE_FROM_ALL
  bench_yarn.cpp
  continuation_identity.cpp
  continuation_layout.cpp
  distributed/rdma_gid.cpp
  distributed/tp_exchange_protocol.cpp
  distributed/tp_partition.cpp
  image_context.cpp
  weight_source.cpp)
set_target_properties(gufo_qwen_qwen4exp_engine_host PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
target_include_directories(gufo_qwen_qwen4exp_engine_host PUBLIC
  ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_engine_host PUBLIC
  gufo_core
  gufo_platform
  gufo_qwen_qwen4exp_model
  gufo_qwen_text
  gufo_qwen_vision)

if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

set(QWEN4EXP_ENGINE_HIP_SOURCES
  distributed/tp_exchange_kernels.hip.cpp
  rocm/dflash2.hip
  rocm/draft_head.hip.cpp
  rocm/kernels.hip.cpp
  rocm/kernels_attention.hip.cpp
  rocm/kernels_gdn.hip.cpp
  rocm/kernels_gemm.hip.cpp
  rocm/kernels_small_gemm.hip.cpp
  rocm/kernels_moe.hip.cpp
  rocm/w8a8_wave64.hip)
add_library(gufo_qwen_qwen4exp_engine STATIC EXCLUDE_FROM_ALL
  continuation_adapter.cpp
  dflash2.cpp
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/distributed/rdma_communicator.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/distributed/rdma_communicator_windows.cpp>"
  distributed/tp_all_reduce.cpp
  distributed/usb4_stream_communicator.cpp
  drivers.cpp
  engine.cpp
  engine_batch.cpp
  engine_lora.cpp
  engine_plan.cpp
  rocm/batch.cpp
  rocm/blaslt.cpp
  rocm/device_model.cpp
  rocm/executor.cpp
  rocm/executor_layers.cpp
  rocm/executor_passes.cpp
  rocm/stages.cpp
  runner.cpp
  ${QWEN4EXP_ENGINE_HIP_SOURCES})
set_source_files_properties(${QWEN4EXP_ENGINE_HIP_SOURCES}
  TARGET_DIRECTORY gufo_qwen_qwen4exp_engine
  PROPERTIES LANGUAGE HIP)
set_source_files_properties(rocm/w8a8_wave64.hip
  TARGET_DIRECTORY gufo_qwen_qwen4exp_engine
  PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
# The draft head quantizer keeps ggml's IEEE single-precision rounding.
set_source_files_properties(rocm/draft_head.hip.cpp
  TARGET_DIRECTORY gufo_qwen_qwen4exp_engine
  PROPERTIES COMPILE_OPTIONS
  "${GUFO_CLANG_OPTION}-fno-fast-math;${GUFO_CLANG_OPTION}-ffp-contract=off")
set_target_properties(gufo_qwen_qwen4exp_engine PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
target_compile_options(gufo_qwen_qwen4exp_engine PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O2>
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
target_include_directories(gufo_qwen_qwen4exp_engine SYSTEM PUBLIC
  ${HIPCUB_INCLUDE_DIR}
  ${ROCPRIM_INCLUDE_DIR}
  ${ROCWMMA_INCLUDE_DIR})
target_include_directories(gufo_qwen_qwen4exp_engine PUBLIC
  ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_engine PUBLIC
  gufo_platform
  gufo_qwen_qwen4exp_engine_host
  gufo_qwen_qwen4exp_kernels
  gufo_qwen_qwen4exp_mmq
  gufo_qwen_qwen4exp_model
  gufo_qwen_kernels
  gufo_qwen_vision
  gufo_qwen_text
  gufo_qwen_draft_vocab
  gufo_qwen_hip_common
  gufo_cache_hip
  gufo_compare
  hip::host
  roc::hipblas
  roc::hipblaslt)
