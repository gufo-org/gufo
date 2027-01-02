# Inkling 2's tests that link host libraries or the shared doctest main: the
# root CMakeLists adds this directory. The extension's standalone tests are
# registered in ../extension.cmake.

gufo_add_test(inkling2_weights_shape_test DISCOVER
  SOURCES weights_shape_test.cpp
  LIBS gufo_inkling2
  LABELS cpu inkling2)

if(TARGET gufo_inkling2_hip)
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
endif()
