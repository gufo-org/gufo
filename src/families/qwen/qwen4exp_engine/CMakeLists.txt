# The shared qwen4exp engine. Built only when a model extension links it.

# HIP-free parts: continuation layout and disk-cache identity, bench YaRN,
# DFlash2 metadata, the TP=2 weight partition and the image prompt context
# a TP=2 peer receives. The RDMA transport is src/runtime/distributed.
add_library(gufo_qwen_qwen4exp_engine_host STATIC EXCLUDE_FROM_ALL
  bench_yarn.cpp
  continuation_identity.cpp
  continuation_layout.cpp
  dflash2_metadata.cpp
  distributed/tp_partition.cpp
  image_context.cpp
  mask_builder.cpp
  screened_row.cpp
  weight_source.cpp)
set_target_properties(gufo_qwen_qwen4exp_engine_host PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
target_include_directories(gufo_qwen_qwen4exp_engine_host PUBLIC
  ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_engine_host PUBLIC
  gufo_core
  gufo_distributed_host
  gufo_platform
  gufo_qwen_qwen4exp_model
  gufo_qwen_text
  gufo_qwen_vision)

if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

set(QWEN4EXP_ENGINE_HIP_SOURCES
  rocm/dflash2.hip
  rocm/draft_head.hip.cpp
  rocm/kernels.hip.cpp
  rocm/kernels_attention.hip.cpp
  rocm/kernels_c11.hip.cpp
  rocm/kernels_select.hip.cpp
  rocm/kernels_gdn.hip.cpp
  rocm/kernels_gemm.hip.cpp
  rocm/kernels_regw_gemm.hip.cpp
  rocm/kernels_routed_gemm.hip.cpp
  rocm/kernels_routed_int8.hip.cpp
  rocm/kernels_small_gemm.hip.cpp
  rocm/kernels_step_reader.hip.cpp
  rocm/kernels_moe.hip.cpp
  rocm/w8a8_wave64.hip)
add_library(gufo_qwen_qwen4exp_engine STATIC EXCLUDE_FROM_ALL
  continuation_adapter.cpp
  dflash2.cpp
  dflash2_attach.cpp
  drivers.cpp
  engine.cpp
  engine_batch.cpp
  engine_copy.cpp
  engine_draft_vocabulary.cpp
  engine_encode.cpp
  engine_lora.cpp
  engine_plan.cpp
  engine_screen.cpp
  engine_snapshot.cpp
  engine_text.cpp
  rocm/batch.cpp
  rocm/blaslt.cpp
  rocm/c11_weights.cpp
  rocm/device_model.cpp
  rocm/executor.cpp
  rocm/executor_layers.cpp
  rocm/executor_pack.cpp
  rocm/executor_pair.cpp
  rocm/executor_passes.cpp
  rocm/executor_prefetch.cpp
  rocm/executor_read.cpp
  rocm/executor_screen.cpp
  rocm/executor_shared_expert.cpp
  rocm/stages.cpp
  rocm/step_reader.cpp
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
# Test builds trap when a kernel leaves its LDS arrays.
if (BUILD_TESTING)
  set_source_files_properties(rocm/kernels_attention.hip.cpp
    TARGET_DIRECTORY gufo_qwen_qwen4exp_engine
    PROPERTIES COMPILE_DEFINITIONS GUFO_CHECK_KERNEL_BOUNDS)
endif()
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
  gufo_logging
  gufo_platform
  gufo_distributed_hip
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
