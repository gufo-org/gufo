# Clef-2 decision model: the Qwen4-35B-A3B engine and a joint schema head.

# Host-only: probe, prompt encoding and answers. No HIP, so diagnostics, probes
# and the request tests work on machines without a GPU.
gufo_extension_target(
  NAME gufo_clef_2
  SOURCES
    probe.cpp
    request.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
)
if(TARGET gufo_clef_2)
  target_include_directories(gufo_clef_2 PUBLIC ${PROJECT_SOURCE_DIR})
endif()

# The engine binding, the head and the provider registration.
gufo_extension_target(
  NAME gufo_clef_2_hip
  SOURCES
    hip/head.cpp
    runner.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_clef_2
    gufo_core
    gufo_ext_hip
    gufo::qwen4_35b_a3b
    gufo::qwen4_35b_a3b_hip
    hip::host
)
if(TARGET gufo_clef_2_hip)
  gufo_extension_hip_sources(gufo_clef_2_hip SOURCES hip/kernels.hip)
endif()

gufo_extension_target(
  NAME clef_2_request_test
  SOURCES tests/request_test.cpp
  LINK_LIBRARIES gufo_clef_2 gufo_test_source_path
)
if(TARGET clef_2_request_test)
  target_compile_definitions(clef_2_request_test PRIVATE
    CLEF_2_GOLDENS_DIR="${GUFO_EXTENSION_BUILD_ROOT}/tests/goldens")
  add_test(NAME clef_2.request COMMAND clef_2_request_test)
  set_tests_properties(clef_2.request PROPERTIES LABELS "cpu;clef-2")
endif()

# The head on given hidden states against the official head. Needs a GPU and
# the Q8_0 GGUF in GUFO_CLEF_2_MODEL.
gufo_extension_target(
  NAME clef_2_head_test
  SOURCES tests/head_test.cpp
  LINK_LIBRARIES gufo_clef_2_hip gufo_test_source_path hip::host
)
if(TARGET clef_2_head_test)
  target_compile_definitions(clef_2_head_test PRIVATE
    CLEF_2_GOLDENS_DIR="${GUFO_EXTENSION_BUILD_ROOT}/tests/goldens")
  add_test(NAME clef_2.head COMMAND clef_2_head_test)
  set_tests_properties(clef_2.head PROPERTIES
    LABELS "gpu;hip;rdna35;clef-2-gpu;quality;external-model"
    RESOURCE_LOCK clef_2_model
    SKIP_RETURN_CODE 77)
endif()

# The head's matrix product on synthetic weights. Needs a GPU, no model.
gufo_extension_target(
  NAME clef_2_multiply_test
  SOURCES tests/multiply_test.cpp
  LINK_LIBRARIES gufo_clef_2_hip hip::host
)
if(TARGET clef_2_multiply_test)
  add_test(NAME clef_2.multiply COMMAND clef_2_multiply_test)
  set_tests_properties(clef_2.multiply PROPERTIES
    LABELS "gpu;hip;rdna35;clef-2-gpu"
    SKIP_RETURN_CODE 77)
endif()

# Developer tool: the backbone's hidden states, to compare with the official
# implementation's.
gufo_extension_target(
  NAME clef_2_hidden_dump
  SOURCES tests/hidden_dump.cpp
  LINK_LIBRARIES gufo_clef_2_hip hip::host
)
if(TARGET clef_2_hidden_dump)
  target_compile_definitions(clef_2_hidden_dump PRIVATE ENGINE_ENABLE_HIP=1)
endif()

# Prompts in a shared pass against each prompt alone.
gufo_extension_target(
  NAME clef_2_pack_test
  SOURCES tests/pack_test.cpp
  LINK_LIBRARIES gufo_clef_2_hip hip::host
)
if(TARGET clef_2_pack_test)
  target_compile_definitions(clef_2_pack_test PRIVATE ENGINE_ENABLE_HIP=1)
  add_test(NAME clef_2.pack COMMAND clef_2_pack_test)
  set_tests_properties(clef_2.pack PROPERTIES
    LABELS "gpu;hip;rdna35;clef-2-gpu;quality;external-model"
    RESOURCE_LOCK clef_2_model
    SKIP_RETURN_CODE 77)
endif()

# Whole requests against the official implementation.
gufo_extension_target(
  NAME clef_2_decide_test
  SOURCES tests/decide_test.cpp
  LINK_LIBRARIES gufo_clef_2_hip gufo_test_source_path hip::host
)
if(TARGET clef_2_decide_test)
  target_compile_definitions(clef_2_decide_test PRIVATE
    CLEF_2_GOLDENS_DIR="${GUFO_EXTENSION_BUILD_ROOT}/tests/goldens")
  add_test(NAME clef_2.decide COMMAND clef_2_decide_test)
  set_tests_properties(clef_2.decide PROPERTIES
    LABELS "gpu;hip;rdna35;clef-2-gpu;quality;external-model"
    RESOURCE_LOCK clef_2_model
    SKIP_RETURN_CODE 77)
endif()

# Every device allocation is in the announced memory need.
if(BUILD_TESTING AND Python3_EXECUTABLE)
  add_test(NAME clef_2.uncounted_allocations
    COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py
      ${CMAKE_CURRENT_LIST_DIR}/tests/uncounted_allocations.json)
  set_tests_properties(clef_2.uncounted_allocations PROPERTIES
    LABELS "cpu;repository")
endif()
