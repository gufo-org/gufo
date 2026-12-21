gufo_add_test(gpu_queues_test
  SOURCES gpu_queues_test.cpp
  LIBS gufo_diagnostics gufo_platform
  LABELS cpu diagnostics serving)

# The test describes its GPUs through a fake sysfs. Hide the host's GPUs
# from HIP builds, which would otherwise merge in HIP device 0.
gufo_add_test(linux_sysfs_test
  SOURCES linux_sysfs_test.cpp
  LIBS gufo_diagnostics gufo_platform
  LABELS cpu diagnostics
  PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")

gufo_add_test(bandwidth_test
  SOURCES bandwidth_test.cpp
  LIBS gufo_diagnostics
  LABELS cpu diagnostics bandwidth bandwidth-schema bandwidth-correctness)
target_compile_definitions(bandwidth_test PRIVATE TEST_FIXTURES_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures/diagnostics"
  GUFO_TEST_EXPECTED_REVISION="${GUFO_REVISION}"
  GUFO_TEST_EXPECTED_CXX_COMPILER="${GUFO_CXX_COMPILER}")

# Built with and without HIP; only a HIP build has a device to measure.
if(ENGINE_ENABLE_HIP)
  set(allocation_benchmark_labels hip gpu rdna35)
else()
  set(allocation_benchmark_labels cpu)
endif()
gufo_add_test(allocation_benchmark_test
  SOURCES allocation_benchmark_test.cpp
  LIBS gufo_diagnostics
  LABELS ${allocation_benchmark_labels} diagnostics allocation opt-c091)
target_compile_definitions(allocation_benchmark_test PRIVATE
  TEST_FIXTURES_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures/diagnostics")
