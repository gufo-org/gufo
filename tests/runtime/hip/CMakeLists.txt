gufo_add_test(heap_placement_test
  SOURCES heap_placement_test.cpp
  LIBS gufo_core
  LABELS cpu hip core)

gufo_add_test(admission_memory_test
  SOURCES admission_memory_test.cpp
  LIBS gufo_core
  LABELS cpu hip core)

gufo_add_test(arch_product_test
  SOURCES arch_product_test.cpp
  LIBS gufo_core
  LABELS cpu hip core)

gufo_add_test(hipblaslt_plan_cache_test
  SOURCES hipblaslt_plan_cache_test.cpp
  LIBS gufo_core
  LABELS cpu hipblaslt cache)

if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

add_executable(hip_memory_visibility_test hip_memory_visibility_test.hip)
target_include_directories(hip_memory_visibility_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(hip_memory_visibility_test PRIVATE gufo_core hip::host)
add_test(NAME hip_memory_visibility_test COMMAND hip_memory_visibility_test
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
add_test(NAME hip_memory_visibility_restricted_test
  COMMAND hip_memory_visibility_test --deny-long-term-pins
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
add_test(NAME hip_memory_visibility_driver_test COMMAND hip_memory_visibility_test
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(hip_memory_visibility_test hip_memory_visibility_restricted_test PROPERTIES
  LABELS "gpu;hip;rdna35"
  ENVIRONMENT "HSA_USERPTR_FOR_PAGED_MEM=1")
set_tests_properties(hip_memory_visibility_driver_test PROPERTIES
  LABELS "gpu;hip;rdna35"
  ENVIRONMENT "HSA_USERPTR_FOR_PAGED_MEM=0")

gufo_add_test(hip_weight_upload_test
  SOURCES hip_weight_upload_test.cpp
  LIBS gufo_core
  LABELS hip gpu rdna35)

gufo_add_test(expert_stream_test
  SOURCES expert_stream_test.cpp
  LIBS gufo_expert_stream_hip
  LABELS hip gpu rdna35
  SKIP_RETURN_CODE 77)

gufo_add_test(hipblaslt_runtime_cache_test
  SOURCES hipblaslt_runtime_cache_test.cpp
  LIBS gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host
  LABELS hip gpu hipblaslt cache)

gufo_add_test(hipblaslt_dispatch_guard_test
  SOURCES hipblaslt_dispatch_guard_test.cpp
  LIBS gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host
  LABELS hip gpu hipblaslt guard
  TIMEOUT 120)

gufo_add_test(hipblas_gemm_null_operand_test
  SOURCES hipblas_gemm_null_operand_test.cpp
  LIBS gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host
  LABELS hip gpu hipblas route
  TIMEOUT 120)

gufo_add_test(hipblaslt_plan_cache_concurrency_test
  SOURCES hipblaslt_plan_cache_concurrency_test.cpp
  LIBS gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host
    Threads::Threads
  LABELS hip gpu hipblaslt cache concurrency
  TIMEOUT 120)

gufo_add_test(hipblaslt_entry_stress_test
  SOURCES hipblaslt_entry_stress_test.cpp
  LIBS gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host
    Threads::Threads
  LABELS hip gpu hipblaslt concurrency
  TIMEOUT 120)

gufo_add_test(rdna35_acceptance_test
  SOURCES rdna35_acceptance_test.cpp
  LIBS gufo_core hip::host roc::hipblas roc::rocblas
  LABELS hip gpu benchmarks)
