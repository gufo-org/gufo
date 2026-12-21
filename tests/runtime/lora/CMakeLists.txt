gufo_add_test(text_lora_test
  SOURCES text_lora_test.cpp
  LIBS gufo_core
  LABELS cpu core gguf)

gufo_add_test(steering_test
  SOURCES steering_test.cpp
  LIBS gufo_core
  LABELS cpu core gguf)

if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

add_executable(low_rank_test low_rank_test.cpp)
target_link_libraries(low_rank_test PRIVATE gufo_core)
add_test(NAME low_rank_test COMMAND low_rank_test)
set_tests_properties(low_rank_test PROPERTIES LABELS "hip;gpu;rdna35;core-gpu")

add_executable(steering_kernel_test steering_kernel_test.cpp)
target_link_libraries(steering_kernel_test PRIVATE gufo_core)
add_test(NAME steering_kernel_test COMMAND steering_kernel_test)
set_tests_properties(steering_kernel_test PROPERTIES LABELS "hip;gpu;rdna35;core-gpu")

# Weight-orthogonalizing rank-1 LoRA for steering parity checks.
add_executable(orthogonal_lora orthogonal_lora.cpp)
target_link_libraries(orthogonal_lora PRIVATE gufo_core)
