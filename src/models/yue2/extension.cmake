# YuE2 music generation extension.

gufo_extension_target(
  NAME gufo_yue2
  SOURCES
    config.cpp
    noise.cpp
    protocol.cpp
    safetensors.cpp
    sampler.cpp
    tokenizer.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    ICU::uc
)

if(TARGET gufo_yue2)
  target_include_directories(gufo_yue2 PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_yue2_hip
  SOURCES
    hip/backbone.cpp
    hip/vae.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_yue2
    gufo_qwen_kernels
    gufo_qwen_eager
    hip::host
    roc::hipblas
    roc::hipblaslt
)

if(TARGET gufo_yue2_hip)
  gufo_extension_hip_sources(gufo_yue2_hip
    SOURCES
      hip/kernels.hip
  )
  target_compile_definitions(gufo_yue2_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_yue2_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

if(BUILD_TESTING)
  # Every load-time buffer is counted by the announced memory need.
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME yue2.uncounted_allocations
    COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py
      ${CMAKE_CURRENT_LIST_DIR}/tests/uncounted_allocations.json)
  set_tests_properties(yue2.uncounted_allocations PROPERTIES
    LABELS "cpu;repository;yue2" TIMEOUT 30)
endif()
