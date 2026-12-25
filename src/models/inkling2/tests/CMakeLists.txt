# Inkling 2's tests that link host libraries: the root CMakeLists adds
# this directory. The extension's own tests are registered in ../extension.cmake.

add_executable(inkling2_text_lora_test text_lora_test.cpp)
target_link_libraries(inkling2_text_lora_test PRIVATE gufo_inkling2_hip gufo_core hip::host)
add_test(NAME inkling2.text_lora COMMAND inkling2_text_lora_test)
set_tests_properties(inkling2.text_lora PROPERTIES
  LABELS "hip;gpu;inkling2;external-model;inkling2-gpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

add_executable(inkling2_dflash2_lora_test dflash2_lora_test.cpp)
target_link_libraries(inkling2_dflash2_lora_test PRIVATE gufo_inkling2_hip gufo_core hip::host)
add_test(NAME inkling2.dflash2_lora COMMAND inkling2_dflash2_lora_test)
set_tests_properties(inkling2.dflash2_lora PROPERTIES
  LABELS "hip;gpu;inkling2;external-model" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

# Prompts inside another prompt's pass (nested_prefill_groups) against lone
# runs.
add_executable(inkling2_nested_prefill_test nested_prefill_test.cpp)
target_link_libraries(inkling2_nested_prefill_test PRIVATE gufo_inkling2_hip gufo_test_support gufo_core hip::host)
add_test(NAME inkling2.nested_prefill COMMAND inkling2_nested_prefill_test)
set_tests_properties(inkling2.nested_prefill PROPERTIES
  LABELS "hip;gpu;inkling2;external-model;inkling2-gpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 1800)
