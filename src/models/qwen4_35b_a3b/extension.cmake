# Qwen4-35B-A3B model extension: the shared qwen4exp engine
# (src/families/qwen/qwen4exp_engine) bound to this model's ModelTraits
# (traits.cpp) and operator table (kernels/rocm/model_ops.hip.cpp).

# The built-in DFlash2 machine costs (machine-costs.json), embedded as data.
include("${PROJECT_SOURCE_DIR}/cmake/GufoEmbedText.cmake")
gufo_embed_text("${CMAKE_BINARY_DIR}/generated/qwen4_35b_a3b/qwen4_35b_a3b_machine_costs.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/machine-costs.json"
  gufo::models::qwen4_35b_a3b MachineCostsJson)

gufo_extension_target(
  NAME gufo_qwen4_35b_a3b
  SOURCES
    probe.cpp
    traits.cpp
    ${CMAKE_BINARY_DIR}/generated/qwen4_35b_a3b/qwen4_35b_a3b_machine_costs.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_qwen_qwen4exp_model
    gufo_qwen_qwen4exp_engine_host
    Threads::Threads
)

if(TARGET gufo_qwen4_35b_a3b)
  target_include_directories(gufo_qwen4_35b_a3b PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()
# Extensions that list qwen4_35b_a3b in `depends` link these: the host
# library (probes, traits) and, in HIP builds, the runtime.
# Dependents should include only the experimental public headers under
# include/gufo/ext/families/qwen/ (SURFACE, from gufo_ext_runtime).
# TODO: export a narrower include set than ${PROJECT_SOURCE_DIR}. An export
# is an ALIAS of the implementation target, whose PUBLIC root the in-tree tests
# rely on, so narrowing needs a separate interface target; until then
# dependents also see private Gufo headers through these exports.
gufo_extension_export(TARGET gufo_qwen4_35b_a3b NAME qwen4_35b_a3b)

gufo_extension_target(
  NAME gufo_qwen4_35b_a3b_hip
  SOURCES
    provider.cpp
  LINK_LIBRARIES
    gufo_qwen4_35b_a3b
    gufo_qwen_qwen4exp_engine
    gufo_qwen_qwen4exp_kernels
    hip::host
)

if(TARGET gufo_qwen4_35b_a3b_hip)
  gufo_extension_hip_sources(gufo_qwen4_35b_a3b_hip
    SOURCES
      kernels/rocm/model_ops.hip.cpp
  )
  # The family kernels instantiated in model_ops.hip.cpp compile with the
  # engine's options (src/families/qwen/qwen4exp_engine/CMakeLists.txt).
  target_compile_options(gufo_qwen4_35b_a3b_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_qwen4_35b_a3b_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()
gufo_extension_export(TARGET gufo_qwen4_35b_a3b_hip NAME qwen4_35b_a3b_hip)

gufo_extension_target(
  NAME qwen4_35b_a3b_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES gufo_qwen4_35b_a3b
)
if(TARGET qwen4_35b_a3b_probe_test)
  add_test(NAME qwen4_35b_a3b.probe COMMAND qwen4_35b_a3b_probe_test)
  set_tests_properties(qwen4_35b_a3b.probe PROPERTIES
    LABELS "cpu;qwen4_35b_a3b")
endif()
