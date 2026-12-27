# Qwen3-Reranker-0.6B model extension.

# Host-only: configuration, probe, prompt template and tokenization. No HIP, so
# diagnostics, probes and the prompt tests work on machines without a GPU.
gufo_extension_target(
  NAME gufo_qwen3_reranker
  SOURCES
    config.cpp
    probe.cpp
    prompt.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo::qwen_family
)
if(TARGET gufo_qwen3_reranker)
  target_include_directories(gufo_qwen3_reranker PUBLIC ${PROJECT_SOURCE_DIR})
endif()

# The engine, runner and provider registration.
gufo_extension_target(
  NAME gufo_qwen3_reranker_hip
  SOURCES
    engine.cpp
    runner.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_reranker
    gufo_core
    gufo_ext_hip
    hip::host
)
if(TARGET gufo_qwen3_reranker_hip)
  gufo_extension_hip_sources(gufo_qwen3_reranker_hip SOURCES hip/kernels.hip)
endif()

gufo_extension_target(
  NAME qwen3_reranker_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker
)
gufo_extension_target(
  NAME qwen3_reranker_prompt_test
  SOURCES tests/prompt_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker gufo_test_source_path
)

# GPU test of the accuracy and exactness guarantees (CTest with the model in
# GUFO_QWEN3_RERANKER_MODEL), and the margin dumper behind the byte gate and the
# timings.
gufo_extension_target(
  NAME qwen3_reranker_engine_test
  SOURCES tests/engine_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_hip gufo_test_source_path
)
# The BF16 GEMMs against an fp64 reference; needs a GPU but no model.
gufo_extension_target(
  NAME qwen3_reranker_gemm_ops_test
  SOURCES tests/gemm_ops_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_hip hip::host
)
gufo_extension_target(
  NAME qwen3_reranker_bench
  SOURCES tests/bench/bench.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_hip
)

foreach(test IN ITEMS qwen3_reranker_prompt_test qwen3_reranker_engine_test)
  if(TARGET ${test})
    target_compile_definitions(${test} PRIVATE
      QWEN3_RERANKER_GOLDENS_DIR="${GUFO_EXTENSION_BUILD_ROOT}/tests/goldens")
  endif()
endforeach()

if(TARGET qwen3_reranker_probe_test)
  add_test(NAME qwen3_reranker.probe COMMAND qwen3_reranker_probe_test)
  set_tests_properties(qwen3_reranker.probe PROPERTIES LABELS "cpu;qwen3-reranker")
endif()
if(TARGET qwen3_reranker_prompt_test)
  # Render checks without a model; with GUFO_QWEN3_RERANKER_MODEL (Devlab's
  # qwen3-reranker-gpu run) also every golden pair's token ids.
  add_test(NAME qwen3_reranker.prompt COMMAND qwen3_reranker_prompt_test)
  set_tests_properties(qwen3_reranker.prompt PROPERTIES
    LABELS "cpu;qwen3-reranker;qwen3-reranker-gpu")
endif()
if(TARGET qwen3_reranker_gemm_ops_test)
  add_test(NAME qwen3_reranker.gemm_ops COMMAND qwen3_reranker_gemm_ops_test)
  set_tests_properties(qwen3_reranker.gemm_ops PROPERTIES
    LABELS "gpu;hip;rdna35;qwen3-reranker-gpu"
    SKIP_RETURN_CODE 77)
endif()
if(TARGET qwen3_reranker_engine_test)
  add_test(NAME qwen3_reranker.engine COMMAND qwen3_reranker_engine_test --full)
  set_tests_properties(qwen3_reranker.engine PROPERTIES
    LABELS "gpu;hip;rdna35;qwen3-reranker-gpu;quality;external-model"
    RESOURCE_LOCK qwen3_reranker_model
    SKIP_RETURN_CODE 77)
endif()

if(BUILD_TESTING)
  # Every load-time buffer is counted by the announced memory need.
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME qwen3_reranker.uncounted_allocations
    COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py
      ${CMAKE_CURRENT_LIST_DIR}/tests/uncounted_allocations.json)
  set_tests_properties(qwen3_reranker.uncounted_allocations PROPERTIES
    LABELS "cpu;repository;qwen3-reranker" TIMEOUT 30)
endif()
