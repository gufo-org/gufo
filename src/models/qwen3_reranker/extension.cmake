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

# Host-only test for the Q8_0-packed weight path (no GPU, no model files):
# the packed-format helpers and the host quantizer against gufo's CPU
# dequant oracle. Links the model host tier (like the probe test), which
# carries gufo_core for the oracle implementation.
gufo_extension_target(
  NAME qwen3_reranker_q8_test
  SOURCES tests/q8_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker
)

# CPU test for the Q8 model id's install set (no GPU, no model files): the
# manifest and lock resolve the qwen3-reranker-0.6b-q8_0 id to the pinned
# GGUF plus its serving files with no model.safetensors, and a directory
# holding exactly that set is claimed and resolves. Links the model host
# tier for the probe; the source directory is compiled in like the test
# goldens are.
gufo_extension_target(
  NAME qwen3_reranker_install_set_test
  SOURCES tests/install_set_test.cpp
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

if(TARGET qwen3_reranker_install_set_test)
  target_compile_definitions(qwen3_reranker_install_set_test PRIVATE
    QWEN3_RERANKER_SOURCE_DIR="${GUFO_EXTENSION_BUILD_ROOT}")
endif()

if(TARGET qwen3_reranker_probe_test)
  add_test(NAME qwen3_reranker.probe COMMAND qwen3_reranker_probe_test)
  set_tests_properties(qwen3_reranker.probe PROPERTIES LABELS qwen3-reranker)
endif()
if(TARGET qwen3_reranker_prompt_test)
  # Render checks without a model; with GUFO_QWEN3_RERANKER_MODEL (Devlab's
  # qwen3-reranker-gpu run) also every golden pair's token ids.
  add_test(NAME qwen3_reranker.prompt COMMAND qwen3_reranker_prompt_test)
  set_tests_properties(qwen3_reranker.prompt PROPERTIES
    LABELS "qwen3-reranker;qwen3-reranker-gpu")
endif()
if(TARGET qwen3_reranker_q8_test)
  add_test(NAME qwen3_reranker.q8 COMMAND qwen3_reranker_q8_test)
  set_tests_properties(qwen3_reranker.q8 PROPERTIES LABELS "qwen3-reranker")
endif()
if(TARGET qwen3_reranker_install_set_test)
  add_test(NAME qwen3_reranker.install_set
    COMMAND qwen3_reranker_install_set_test)
  set_tests_properties(qwen3_reranker.install_set PROPERTIES
    LABELS "qwen3-reranker"
    SKIP_RETURN_CODE 77)
endif()
if(TARGET qwen3_reranker_engine_test)
  add_test(NAME qwen3_reranker.engine COMMAND qwen3_reranker_engine_test --full)
  set_tests_properties(qwen3_reranker.engine PROPERTIES
    LABELS "gpu;hip;rdna35;qwen3-reranker-gpu;quality;external-model"
    RESOURCE_LOCK qwen3_reranker_model
    SKIP_RETURN_CODE 77)
endif()
