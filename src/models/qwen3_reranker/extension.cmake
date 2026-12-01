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
    gufo_ext_core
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
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
)
if(TARGET gufo_qwen3_reranker_hip)
  gufo_extension_hip_sources(gufo_qwen3_reranker_hip SOURCES hip/kernels.hip)
endif()

gufo_extension_target(
  NAME qwen3_reranker_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker gufo_ext_runtime gufo_ext_core
)
gufo_extension_target(
  NAME qwen3_reranker_prompt_test
  SOURCES tests/prompt_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker gufo_ext_runtime gufo_ext_core gufo::qwen_family
)

# GPU tools, run by hand with the model: accuracy and exactness guarantees, and
# the margin dumper behind the byte gate and the timings.
gufo_extension_target(
  NAME qwen3_reranker_engine_test
  SOURCES tests/engine_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_hip gufo_qwen3_reranker gufo_ext_runtime gufo_ext_core gufo_ext_hip
)
gufo_extension_target(
  NAME qwen3_reranker_bench
  SOURCES tests/bench/bench.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_hip gufo_qwen3_reranker gufo_ext_runtime gufo_ext_core gufo_ext_hip
)

foreach(test IN ITEMS qwen3_reranker_prompt_test qwen3_reranker_engine_test)
  if(TARGET ${test})
    target_compile_definitions(${test} PRIVATE
      QWEN3_RERANKER_GOLDENS_DIR="${GUFO_EXTENSION_BUILD_ROOT}/tests/goldens")
  endif()
endforeach()

if(TARGET qwen3_reranker_probe_test)
  add_test(NAME qwen3_reranker.probe COMMAND qwen3_reranker_probe_test)
  set_tests_properties(qwen3_reranker.probe PROPERTIES LABELS qwen3-reranker)
endif()
if(TARGET qwen3_reranker_prompt_test)
  add_test(NAME qwen3_reranker.prompt COMMAND qwen3_reranker_prompt_test)
  set_tests_properties(qwen3_reranker.prompt PROPERTIES LABELS qwen3-reranker)
endif()
