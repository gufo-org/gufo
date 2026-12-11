# Qwen3-Embedding-0.6B model extension.

# Host-only: configuration and probe. No HIP, so diagnostics and probes work on
# machines without a GPU.
gufo_extension_target(
  NAME gufo_qwen3_embedding
  SOURCES
    config.cpp
    probe.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo::qwen_family
)
if(TARGET gufo_qwen3_embedding)
  target_include_directories(gufo_qwen3_embedding PUBLIC ${PROJECT_SOURCE_DIR})
endif()

# The engine, runner and provider registration (HIP-gated; the forward
# follows the Qwen3-Reranker backbone with last-token pooling and L2
# normalisation).
gufo_extension_target(
  NAME gufo_qwen3_embedding_hip
  SOURCES
    engine.cpp
    runner.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_embedding
    gufo_core
    gufo_ext_hip
    hip::host
)
if(TARGET gufo_qwen3_embedding_hip)
  gufo_extension_hip_sources(gufo_qwen3_embedding_hip SOURCES hip/kernels.hip)
endif()

gufo_extension_target(
  NAME qwen3_embedding_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES gufo_qwen3_embedding
)

gufo_extension_target(
  NAME qwen3_embedding_q8_test
  SOURCES tests/q8_test.cpp
  LINK_LIBRARIES gufo_qwen3_embedding gufo::qwen_family
)

# CPU test for the Q8 model id's install set (no GPU, no model files): the
# manifest and lock resolve the qwen3-embedding-0.6b-q8_0 id to the pinned
# GGUF with no model.safetensors, and a directory holding exactly that set
# is claimed and resolves. Links the model host tier for the probe; the
# source directory is compiled in like the test goldens are.
gufo_extension_target(
  NAME qwen3_embedding_install_set_test
  SOURCES tests/install_set_test.cpp
  LINK_LIBRARIES gufo_qwen3_embedding gufo_test_source_path
)

gufo_extension_target(
  NAME qwen3_embedding_embedding_golden_test
  SOURCES tests/embedding_golden_test.cpp
  LINK_LIBRARIES gufo_qwen3_embedding_hip gufo::qwen_family
)

if(TARGET qwen3_embedding_embedding_golden_test)
  target_compile_definitions(qwen3_embedding_embedding_golden_test PRIVATE
    GUFO_QWEN3_EMBEDDING_GOLDEN="${PROJECT_SOURCE_DIR}/tests/fixtures/qwen3_embedding/embedding_golden.json")
endif()

if(TARGET qwen3_embedding_install_set_test)
  target_compile_definitions(qwen3_embedding_install_set_test PRIVATE
    QWEN3_EMBEDDING_SOURCE_DIR="${GUFO_EXTENSION_BUILD_ROOT}")
endif()

if(TARGET qwen3_embedding_probe_test)
  add_test(NAME qwen3_embedding.probe COMMAND qwen3_embedding_probe_test)
  set_tests_properties(qwen3_embedding.probe PROPERTIES LABELS qwen3-embedding)
endif()
if(TARGET qwen3_embedding_q8_test)
  add_test(NAME qwen3_embedding.q8 COMMAND qwen3_embedding_q8_test)
  set_tests_properties(qwen3_embedding.q8 PROPERTIES LABELS "cpu;qwen3-embedding")
endif()
if(TARGET qwen3_embedding_install_set_test)
  add_test(NAME qwen3_embedding.install_set
    COMMAND qwen3_embedding_install_set_test)
  set_tests_properties(qwen3_embedding.install_set PROPERTIES
    LABELS "qwen3-embedding"
    SKIP_RETURN_CODE 77)
endif()
if(TARGET qwen3_embedding_embedding_golden_test)
  add_test(NAME qwen3_embedding.embedding_golden COMMAND qwen3_embedding_embedding_golden_test)
  set_tests_properties(qwen3_embedding.embedding_golden PROPERTIES
    LABELS "gpu;hip;gfx1151;qwen3-embedding-gpu;quality;external-model"
    RESOURCE_LOCK qwen3_embedding_model
    SKIP_RETURN_CODE 77)
endif()
