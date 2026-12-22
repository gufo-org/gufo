# YuE 2's tests. They link host libraries, so the root CMakeLists adds this
# directory when the extension is selected.
gufo_add_test(yue2_cpu_test
  SOURCES cpu_test.cpp
  LIBS gufo_yue2
  LABELS cpu models yue2 quality)
add_test(NAME yue2_tokenizer_test COMMAND yue2_cpu_test --external-model
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(yue2_tokenizer_test PROPERTIES
  LABELS "cpu;models;yue2;tokenizer;quality;external-model"
  SKIP_RETURN_CODE 77)

if(ENGINE_ENABLE_HIP AND TARGET gufo_yue2_hip)
  gufo_add_test(yue2_hip_oracle_test
    SOURCES hip_oracle_test.cpp
    LIBS gufo_yue2 gufo_yue2_hip hip::host
    LABELS hip gpu gfx1151 models yue2 quality external-model slow
    SKIP_RETURN_CODE 77
    PROPERTIES RUN_SERIAL TRUE)
endif()
