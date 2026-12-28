gufo_add_test(gpu_queues_test
  SOURCES gpu_queues_test.cpp
  LIBS gufo_diagnostics gufo_platform
  LABELS cpu diagnostics serving)

gufo_add_test(host_pin_test
  SOURCES host_pin_test.cpp
  LIBS gufo_diagnostics gufo_platform
  LABELS cpu diagnostics)

gufo_add_test(kfd_refusal_test
  SOURCES kfd_refusal_test.cpp
  LIBS gufo_diagnostics gufo_platform
  LABELS cpu diagnostics
  DISCOVER)

gufo_add_test(machine_inventory_test
  SOURCES machine_inventory_test.cpp
  LIBS gufo_diagnostics gufo_platform
  LABELS cpu diagnostics)
target_compile_definitions(machine_inventory_test PRIVATE
  GUFO_TEST_EXPECTED_REVISION="${GUFO_REVISION}"
  GUFO_TEST_EXPECTED_CXX_COMPILER="${GUFO_CXX_COMPILER}")

# The reports and the CPU paths are tested with their crate,
# src/runtime/diagnostics/diagnostic_artifacts/.
if(ENGINE_ENABLE_HIP)
  gufo_add_test(bandwidth_test
    SOURCES bandwidth_test.cpp
    LIBS gufo_diagnostics
    LABELS hip gpu rdna35 diagnostics bandwidth)
  gufo_add_test(allocation_benchmark_test
    SOURCES allocation_benchmark_test.cpp
    LIBS gufo_diagnostics
    LABELS hip gpu rdna35 diagnostics allocation opt-c091)
endif()
