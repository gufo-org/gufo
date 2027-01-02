# DeepSeek V4.1 Flash external model extension.

# Host side: artifact probe, chat template, tool syntax and registration.
gufo_extension_target(
  NAME gufo_deepseek41flash
  SOURCES
    chat_template.cpp
    extension.cpp
    probe.cpp
    text_contract.cpp
    tool_calls.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
)

if(TARGET gufo_deepseek41flash)
  target_include_directories(gufo_deepseek41flash PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
  # Registration leaves the provider to gufo_deepseek41flash_text in HIP builds.
  if(ENGINE_ENABLE_HIP)
    set_property(SOURCE "${GUFO_EXTENSION_BUILD_ROOT}/extension.cpp"
      APPEND PROPERTY COMPILE_DEFINITIONS ENGINE_ENABLE_HIP=1)
  endif()
endif()

if(ENGINE_ENABLE_HIP)
  set(DEEPSEEK41FLASH_RUNTIME_DIR "${GUFO_EXTENSION_BUILD_ROOT}/runtime")
  set(DEEPSEEK41FLASH_ROCM_DIR "${GUFO_EXTENSION_BUILD_ROOT}/kernels/rocm")
  set(DEEPSEEK41FLASH_MMQ_DIR "${DEEPSEEK41FLASH_ROCM_DIR}/mmq")

  # Vendored llama.cpp quantized matrix-vector tier: its own C++17 dialect and
  # GGML feature macros, so it stays a separate target. See
  # kernels/rocm/mmq/VENDOR.md.
  set(DEEPSEEK41FLASH_MMQ_SOURCES
    ${DEEPSEEK41FLASH_MMQ_DIR}/ds41_ggml_stubs.hip.cpp
    ${DEEPSEEK41FLASH_MMQ_DIR}/ds41_mmq.hip.cpp
    ${DEEPSEEK41FLASH_MMQ_DIR}/mmvq.hip.cpp
    ${DEEPSEEK41FLASH_MMQ_DIR}/quantize.hip.cpp)
  add_library(gufo_deepseek41flash_mmq STATIC ${DEEPSEEK41FLASH_MMQ_SOURCES})
  set_source_files_properties(${DEEPSEEK41FLASH_MMQ_SOURCES}
    PROPERTIES LANGUAGE HIP)
  set_target_properties(gufo_deepseek41flash_mmq PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(gufo_deepseek41flash_mmq PRIVATE
    GGML_USE_HIP
    GGML_HIP_NO_VMM
    DS41_ROCM_WMMA_MMQ_Y=64)
  target_compile_options(gufo_deepseek41flash_mmq PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_deepseek41flash_mmq
    SYSTEM PUBLIC ${DEEPSEEK41FLASH_MMQ_DIR})
  target_link_libraries(gufo_deepseek41flash_mmq PUBLIC hip::host roc::hipblas)
endif()

# Device side: engine, decoder, DSpark, expert store, kernels, vision encoder
# and continuation adapter. The whole package keeps -ffast-math: moving code
# between these flags changes rounding, and outputs must stay bit-identical.
gufo_extension_target(
  NAME gufo_deepseek41flash_hip
  SOURCES
    continuation_adapter.cpp
    engine.cpp
    runtime/expert_load.cpp
    runtime/expert_store.cpp
    runtime/model_data.cpp
    runtime/sampling.cpp
    runtime/tokenizer.cpp
    runtime/v41_decode.cpp
    runtime/v41_dspark.cpp
    runtime/v41_session.cpp
    vision/prompt.cpp
  LINK_LIBRARIES
    gufo_deepseek41flash
    gufo_deepseek41flash_mmq
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_cache
    gufo_ext_hip
    roc::hipblas
    roc::hipblaslt
    ICU::uc
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

if(TARGET gufo_deepseek41flash_hip)
  gufo_extension_hip_sources(gufo_deepseek41flash_hip
    SOURCES
      kernels/rocm/backend.hip.cpp
      kernels/rocm/ds41_draft_head.hip.cpp
      kernels/rocm/ds41_expert_gemv.hip.cpp
      kernels/rocm/ds41_expert_load.hip.cpp
      kernels/rocm/ds41_gemv.hip.cpp
      kernels/rocm/ds41_head_screen.hip.cpp
      kernels/rocm/ds41_router_screen.hip.cpp
      kernels/rocm/ds41_v41.hip.cpp
      vision/encoder.hip
      vision/lt_gemm.hip
  )
  gufo_extension_hip_sources(gufo_deepseek41flash_hip
    SOURCES
      kernels/rocm/ds41_dense_f16.hip.cpp
      kernels/rocm/ds41_routed_f16.hip.cpp
  )
  target_compile_definitions(gufo_deepseek41flash_hip PRIVATE
    _GNU_SOURCE
    DS41_ROCM_BUILD=1)
  target_compile_options(gufo_deepseek41flash_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only>
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_deepseek41flash_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
  target_include_directories(gufo_deepseek41flash_hip SYSTEM PUBLIC
    "$<BUILD_INTERFACE:${DEEPSEEK41FLASH_RUNTIME_DIR}>"
    "$<BUILD_INTERFACE:${DEEPSEEK41FLASH_ROCM_DIR}>"
    ${ROCWMMA_INCLUDE_DIR})
  # ds41_v41_read_on looks into its HSA queue, which HIP on Windows has not.
  if(NOT WIN32)
    target_compile_definitions(gufo_deepseek41flash_hip PRIVATE DS41_AQL_QUEUES)
    if(TARGET hsa-runtime64::hsa-runtime64)
      target_include_directories(gufo_deepseek41flash_hip SYSTEM PRIVATE
        $<TARGET_PROPERTY:hsa-runtime64::hsa-runtime64,INTERFACE_INCLUDE_DIRECTORIES>)
    endif()
  endif()
endif()

# Serving runner, prompt/chat/bench drivers and the provider registration.
gufo_extension_target(
  NAME gufo_deepseek41flash_text
  SOURCES
    drivers.cpp
    provider.cpp
    runner.cpp
  LINK_LIBRARIES
    gufo_deepseek41flash_hip
    gufo_deepseek41flash
    gufo_ext_runtime
    gufo_ext_hip
)
if(TARGET gufo_deepseek41flash_text)
  target_compile_options(gufo_deepseek41flash_text PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
endif()

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE.ds4"
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE.deepseek41flash"
  DESTINATION share/licenses/gufo/third-party)

# Tests. Host contracts and kernel checks need no model. `deepseek41flash_tests`
# builds every test binary, so ctest never runs a stale one.
if(BUILD_TESTING AND NOT TARGET deepseek41flash_tests)
  add_custom_target(deepseek41flash_tests)
endif()

function(_deepseek41flash_test name labels)
  cmake_parse_arguments(ARG "" "" "LINK_LIBRARIES" ${ARGN})
  set(target deepseek41flash_${name}_test)
  gufo_extension_target(
    NAME ${target}
    SOURCES tests/${name}_test.cpp
    LINK_LIBRARIES ${ARG_LINK_LIBRARIES} gufo_ext_runtime
  )
  if(NOT TARGET ${target})
    return()
  endif()
  set(fixtures "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  target_compile_definitions(${target} PRIVATE
    GUFO_DS41_CHAT_GOLDENS_1017="${fixtures}/encoding-1017.json"
    GUFO_DS41_CHAT_GOLDENS_1214="${fixtures}/encoding-1214.json"
    GUFO_DS41_CONTROL_IDS="${fixtures}/encoding-1017-control-ids.json"
    GUFO_DS41_CONTROL_IDS_1214="${fixtures}/encoding-1214-control-ids.json"
    GUFO_DS41_GGUF_TEMPLATE_1017="${fixtures}/gguf-template-1017.jinja"
    GUFO_DS41_GGUF_TEMPLATE_1214="${fixtures}/gguf-template-1214.jinja"
    GUFO_DS41_OFFICIAL_TEMPLATE_1017="${fixtures}/deepseek-template-1017.jinja"
    GUFO_DS41_OFFICIAL_TEMPLATE_1214="${fixtures}/deepseek-template-1214.jinja"
    GUFO_DS41_FIXTURES="${fixtures}"
    GUFO_DS41_MODELS_LOCK="${GUFO_EXTENSION_BUILD_ROOT}/models.lock.json")
  add_test(NAME deepseek41flash.${name} COMMAND ${target})
  set_tests_properties(deepseek41flash.${name} PROPERTIES
    LABELS "deepseek41flash;${labels}" SKIP_RETURN_CODE 77)
  add_dependencies(deepseek41flash_tests ${target})
endfunction()

_deepseek41flash_test(chat_template "cpu;tokenization"
  LINK_LIBRARIES gufo_deepseek41flash gufo_test_source_path)
_deepseek41flash_test(text_contract "cpu;tools"
  LINK_LIBRARIES gufo_deepseek41flash)
_deepseek41flash_test(tp_plan "cpu;tp"
  LINK_LIBRARIES gufo_deepseek41flash)
_deepseek41flash_test(prefill_plan "cpu"
  LINK_LIBRARIES gufo_deepseek41flash)
_deepseek41flash_test(prompt_lookup "cpu"
  LINK_LIBRARIES gufo_deepseek41flash)
_deepseek41flash_test(tp_dspark "cpu;tp"
  LINK_LIBRARIES gufo_deepseek41flash)
_deepseek41flash_test(tp_load "cpu;tp"
  LINK_LIBRARIES gufo_deepseek41flash)
_deepseek41flash_test(engram_pool "cpu"
  LINK_LIBRARIES gufo_deepseek41flash)

# The GPU tests and probes need HIP, and the ones whose fixtures use POSIX file
# calls need Linux: extension.json declares both, so these calls build nothing
# where a condition fails.
_deepseek41flash_test(vision_prompt "hip;vision"
  LINK_LIBRARIES gufo_deepseek41flash_hip gufo_deepseek41flash)
_deepseek41flash_test(gguf_loader "hip;gguf"
  LINK_LIBRARIES gufo_deepseek41flash_hip gufo_deepseek41flash gufo_ext_hip)
_deepseek41flash_test(weights_layout "hip;gguf"
  LINK_LIBRARIES gufo_deepseek41flash_hip gufo_deepseek41flash gufo_ext_hip
    gufo_test_source_path)
_deepseek41flash_test(tokenizer "hip;tokenization"
  LINK_LIBRARIES gufo_deepseek41flash_hip gufo_deepseek41flash gufo_ext_hip
                 gufo_test_source_path)
_deepseek41flash_test(checkpoint_size "hip;cache"
  LINK_LIBRARIES gufo_deepseek41flash_hip gufo_deepseek41flash gufo_ext_hip)
foreach(name IN ITEMS attention candidate_mask draft_sampling expert_store
                      fused_rows hc_state_pass head_screen mmq_typed q8_levels
                      read_on)
  _deepseek41flash_test(${name} "hip;gpu;rdna35;quality;deepseek41flash-gpu"
    LINK_LIBRARIES gufo_deepseek41flash_hip gufo_deepseek41flash gufo_ext_hip)
endforeach()
if(TARGET deepseek41flash_read_on_test)
  # One queue: the launch shares it with the null stream.
  set_tests_properties(deepseek41flash.read_on PROPERTIES
    ENVIRONMENT "GPU_MAX_HW_QUEUES=1")
endif()
# Needs a model: GUFO_DS41_MODEL, or the first argument.
_deepseek41flash_test(text_lora "hip;gpu;rdna35;external-model;deepseek41flash-gpu-slow"
  LINK_LIBRARIES gufo_deepseek41flash_hip gufo_deepseek41flash gufo_ext_hip)
if(TEST deepseek41flash.text_lora)
  set_tests_properties(deepseek41flash.text_lora PROPERTIES RUN_SERIAL TRUE)
endif()
if(TARGET deepseek41flash_mmq_typed_test)
  target_link_libraries(deepseek41flash_mmq_typed_test PRIVATE
    gufo_deepseek41flash_mmq)
endif()

# Probes and kernel benchmarks: quality gates and measurements against a
# model (docs/internal/models/deepseek-v4.1-flash/QUALITY.md). Built by
# `deepseek41flash_probes`, not by the default or test targets.
if(BUILD_TESTING AND ENGINE_ENABLE_HIP AND NOT TARGET deepseek41flash_probes)
  add_custom_target(deepseek41flash_probes)
endif()
foreach(name IN ITEMS load_probe f16_bench gemv_bench vision_probe)
  gufo_extension_target(
    NAME deepseek41flash_${name}
    SOURCES tools/probe/${name}.cpp
    LINK_LIBRARIES gufo_deepseek41flash_hip gufo_deepseek41flash
                   gufo_deepseek41flash_mmq gufo_ext_hip gufo_ext_runtime
  )
  if(TARGET deepseek41flash_${name})
    set_target_properties(deepseek41flash_${name} PROPERTIES
      EXCLUDE_FROM_ALL TRUE OUTPUT_NAME ds41_${name})
    add_dependencies(deepseek41flash_probes deepseek41flash_${name})
  endif()
endforeach()

if(BUILD_TESTING)
  # Every load-time buffer is counted by the announced memory need.
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME deepseek41flash.uncounted_allocations
    COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py
      ${CMAKE_CURRENT_LIST_DIR}/tests/uncounted_allocations.json)
  set_tests_properties(deepseek41flash.uncounted_allocations PROPERTIES
    LABELS "cpu;repository;deepseek41flash" TIMEOUT 30)
endif()
