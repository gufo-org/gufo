add_library(npu_dispatch_fixture SHARED npu_dispatch_fixture.cpp)
set_target_properties(npu_dispatch_fixture PROPERTIES
  WINDOWS_EXPORT_ALL_SYMBOLS ON
  LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/tests/platform/npu"
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/tests/platform/npu")
gufo_add_test(npu_test
  SOURCES npu_test.cpp
  LIBS gufo_npu
  LABELS cpu npu
  ARGS "$<TARGET_FILE:npu_dispatch_fixture>" "${PROJECT_BINARY_DIR}/tests/platform/npu/npu-sysfs")
add_dependencies(npu_test npu_dispatch_fixture)
gufo_add_test(npu_host_ops_test
  SOURCES npu_host_ops_test.cpp
  LIBS gufo_npu
  LABELS cpu npu)

# On-device NPU checks of the in-tree designs (compiled with IRON when
# available, see gufo_npu_design in cmake/GufoNpuDesignList.cmake) against
# double references; skipped without an NPU.
if(GUFO_NPU_DESIGNS_AVAILABLE)
  gufo_add_test(npu_device_test
    SOURCES npu_device_test.cpp
    LIBS gufo_npu
    LABELS cpu npu
    ARGS "${q8gemm_NPU_DIR}"
    SKIP_RETURN_CODE 77)
  add_dependencies(npu_device_test npu_design_q8gemm)
  gufo_add_test(npu_bfp_device_test
    SOURCES npu_bfp_device_test.cpp
    LIBS gufo_npu
    LABELS cpu npu
    ARGS "${bfpgemm_NPU_DIR}"
    SKIP_RETURN_CODE 77)
  add_dependencies(npu_bfp_device_test npu_design_bfpgemm)
endif()
