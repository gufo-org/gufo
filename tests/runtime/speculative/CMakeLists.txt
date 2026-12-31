gufo_add_test(prompt_views_test
  SOURCES prompt_views_test.cpp
  LIBS gufo_core
  LABELS cpu speculative)

if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

gufo_add_test(speculative_verification_test
  SOURCES test_speculative_verification.cpp
  LIBS gufo_core hip::host roc::hipblas roc::rocblas
  LABELS hip gpu speculative core-gpu)

# The DFlash2 drafter's kernels (src/runtime/speculative/dflash2/), no model.
add_executable(dflash2_kernels_test dflash2_kernels_test.cpp)
target_link_libraries(dflash2_kernels_test PRIVATE gufo_core)
add_test(NAME dflash2_kernels_test COMMAND dflash2_kernels_test)
set_tests_properties(dflash2_kernels_test PROPERTIES LABELS "hip;gpu;rdna35;core-gpu")

add_executable(dflash2_sign_head_test dflash2_sign_head_test.cpp)
target_link_libraries(dflash2_sign_head_test PRIVATE gufo_core)
add_test(NAME dflash2_sign_head_test COMMAND dflash2_sign_head_test)
set_tests_properties(dflash2_sign_head_test PROPERTIES LABELS "hip;gpu;rdna35;core-gpu")
