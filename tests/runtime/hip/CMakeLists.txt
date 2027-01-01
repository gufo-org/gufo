gufo_add_test(heap_placement_test
  SOURCES heap_placement_test.cpp
  LIBS gufo_core
  LABELS cpu core)

gufo_add_test(managed_alloc_test
  SOURCES managed_alloc_test.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/hip/device_memory.cpp
  LIBS gufo_ext_runtime gufo_mem
  LABELS cpu core)
target_compile_definitions(managed_alloc_test PRIVATE ENGINE_ENABLE_HIP=1)
target_include_directories(managed_alloc_test BEFORE PRIVATE
  ${PROJECT_SOURCE_DIR}/tests/runtime/cache/fake_hip)

gufo_add_test(buffer_sink_test
  SOURCES buffer_sink_test.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/hip/buffer_sink.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/hip/device_memory.cpp
  LIBS gufo_ext_runtime gufo_mem
  LABELS cpu core)
target_compile_definitions(buffer_sink_test PRIVATE ENGINE_ENABLE_HIP=1)
target_include_directories(buffer_sink_test BEFORE PRIVATE
  ${PROJECT_SOURCE_DIR}/tests/runtime/cache/fake_hip)

gufo_add_test(admission_memory_test
  SOURCES admission_memory_test.cpp
  LIBS gufo_core
  LABELS cpu core)

gufo_add_test(expert_residency_test
  SOURCES expert_residency_test.cpp
  LIBS gufo_ext_runtime
  LABELS cpu core)

gufo_add_test(arch_product_test
  SOURCES arch_product_test.cpp
  LIBS gufo_core
  LABELS cpu core)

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
  LABELS "gpu;hip;rdna35;core-gpu"
  ENVIRONMENT "HSA_USERPTR_FOR_PAGED_MEM=1")
set_tests_properties(hip_memory_visibility_driver_test PROPERTIES
  LABELS "gpu;hip;rdna35;core-gpu"
  ENVIRONMENT "HSA_USERPTR_FOR_PAGED_MEM=0")

# Two hardware queues, as "serve llm" sets, and more streams than that.
add_executable(transfer_pool_queue_test transfer_pool_queue_test.hip)
target_include_directories(transfer_pool_queue_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(transfer_pool_queue_test PRIVATE gufo_cache_hip hip::host)
add_test(NAME transfer_pool_queue_test COMMAND transfer_pool_queue_test
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(transfer_pool_queue_test PROPERTIES
  LABELS "gpu;hip;rdna35;core-gpu" TIMEOUT 60
  ENVIRONMENT "GPU_MAX_HW_QUEUES=2")

gufo_add_test(hip_weight_upload_test
  SOURCES hip_weight_upload_test.cpp
  LIBS gufo_core
  LABELS hip gpu rdna35 core-gpu)

gufo_add_test(expert_stream_test
  SOURCES expert_stream_test.cpp
  LIBS gufo_expert_stream_hip
  LABELS hip gpu rdna35 core-gpu
  SKIP_RETURN_CODE 77)

gufo_add_test(hipblaslt_runtime_cache_test
  SOURCES hipblaslt_runtime_cache_test.cpp
  LIBS gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host
  LABELS hip gpu hipblaslt cache core-gpu)

gufo_add_test(hipblaslt_dispatch_guard_test
  SOURCES hipblaslt_dispatch_guard_test.cpp
  LIBS gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host
  LABELS hip gpu hipblaslt guard core-gpu
  TIMEOUT 120)

gufo_add_test(hipblas_gemm_null_operand_test
  SOURCES hipblas_gemm_null_operand_test.cpp
  LIBS gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host
  LABELS hip gpu hipblas route core-gpu
  TIMEOUT 120)

gufo_add_test(hipblaslt_plan_cache_concurrency_test
  SOURCES hipblaslt_plan_cache_concurrency_test.cpp
  LIBS gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host
    Threads::Threads
  LABELS hip gpu hipblaslt cache concurrency core-gpu
  TIMEOUT 120)

gufo_add_test(hipblaslt_entry_stress_test
  SOURCES hipblaslt_entry_stress_test.cpp
  LIBS gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host
    Threads::Threads
  LABELS hip gpu hipblaslt concurrency core-gpu
  TIMEOUT 120)

gufo_add_test(rdna35_acceptance_test
  SOURCES rdna35_acceptance_test.cpp
  LIBS gufo_core hip::host roc::hipblas roc::rocblas
  LABELS hip gpu benchmarks core-gpu)

# Every load-time buffer is counted by the announced memory need.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME dflash2_uncounted_allocations_test
  COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py
    ${CMAKE_CURRENT_LIST_DIR}/dflash2_uncounted_allocations.json)
set_tests_properties(dflash2_uncounted_allocations_test PROPERTIES
  LABELS "cpu;repository" TIMEOUT 30)
