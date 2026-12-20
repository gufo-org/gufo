# Qwen3.8-Flash-Next model extension: the shared qwen4exp engine
# (src/families/qwen/qwen4exp_engine) bound to this model's ModelTraits
# (traits.cpp) and operator table (kernels/rocm/model_ops.hip.cpp).

# The built-in DFlash2 machine costs (machine-costs.json), embedded as data.
include("${PROJECT_SOURCE_DIR}/cmake/GufoEmbedText.cmake")
gufo_embed_text("${CMAKE_BINARY_DIR}/generated/qwen38_flash_next/qwen38_flash_next_machine_costs.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/machine-costs.json"
  gufo::models::qwen38_flash_next MachineCostsJson)

gufo_extension_target(
  NAME gufo_qwen38_flash_next
  SOURCES
    probe.cpp
    traits.cpp
    ${CMAKE_BINARY_DIR}/generated/qwen38_flash_next/qwen38_flash_next_machine_costs.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_qwen_qwen4exp_model
    gufo_qwen_qwen4exp_engine_host
    Threads::Threads
)

if(TARGET gufo_qwen38_flash_next)
  target_include_directories(gufo_qwen38_flash_next PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()
# Extensions that list qwen38_flash_next in `depends` link these: the host
# library (probes, traits) and, in HIP builds, the runtime.
# Dependents should include only the experimental public headers under
# include/gufo/ext/families/qwen/ (SURFACE, from gufo_ext_runtime).
# TODO: export a narrower include set than ${PROJECT_SOURCE_DIR}. An export
# is an ALIAS of the implementation target, whose PUBLIC root the in-tree tests
# rely on, so narrowing needs a separate interface target; until then
# dependents also see private Gufo headers through these exports.
gufo_extension_export(TARGET gufo_qwen38_flash_next NAME qwen38_flash_next)

gufo_extension_target(
  NAME gufo_qwen38_flash_next_hip
  SOURCES
    runner.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_qwen38_flash_next
    gufo_qwen_qwen4exp_engine
    gufo_qwen_qwen4exp_kernels
    hip::host
)

if(TARGET gufo_qwen38_flash_next_hip)
  gufo_extension_hip_sources(gufo_qwen38_flash_next_hip
    SOURCES
      kernels/rocm/model_ops.hip.cpp
  )
  # The family kernels instantiated in model_ops.hip.cpp compile with the
  # engine's options (src/families/qwen/qwen4exp_engine/CMakeLists.txt).
  target_compile_options(gufo_qwen38_flash_next_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_qwen38_flash_next_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()
gufo_extension_export(TARGET gufo_qwen38_flash_next_hip NAME qwen38_flash_next_hip)
