# Tests on gufo_test_support, which extension.cmake cannot link.

# Prompts inside another prompt's pass (nested_prefill_groups) against lone
# runs.
add_executable(nemochonk_nano_nested_prefill_test nested_prefill_test.cpp)
target_link_libraries(nemochonk_nano_nested_prefill_test PRIVATE gufo_nemochonk_nano_hip gufo_test_support gufo_core hip::host)
add_test(NAME nemochonk_nano.nested_prefill COMMAND nemochonk_nano_nested_prefill_test)
set_tests_properties(nemochonk_nano.nested_prefill PROPERTIES
  LABELS "hip;gpu;nemochonk-nano;external-model;nemochonk-nano-gpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 1800)
