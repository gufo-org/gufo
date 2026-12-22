# Qwen-Image-2.1's tests. They link host libraries, so the root CMakeLists
# adds this directory when the extension is selected.
gufo_add_test(qwen_image_21_weights_test
  SOURCES weights_test.cpp
  LIBS gufo_qwen_image_21
  LABELS cpu models qwen-image)
gufo_add_test(qwen_image_21_test
  SOURCES model_test.cpp
  LIBS gufo_qwen_image_21 gufo_test_support
  LABELS cpu models qwen-image)
gufo_add_test(qwen_image_21_lora_test
  SOURCES lora_test.cpp
  LIBS gufo_qwen_image_21
  LABELS cpu models qwen-image)
if(ENGINE_ENABLE_HIP AND TARGET gufo_qwen_image_21_hip)
  gufo_add_test(qwen_image_21_weight_upload_test
    SOURCES weights_test.cpp
    LIBS gufo_qwen_image_21 gufo_qwen_image_21_hip hip::host
    LABELS hip gpu qwen-image qwen-image-gpu
    SKIP_RETURN_CODE 77)
  target_compile_definitions(qwen_image_21_weight_upload_test PRIVATE
    GUFO_TEST_WEIGHT_UPLOAD=1)
  gufo_add_test(qwen_image_21_kernel_test
    SOURCES kernel_test.hip
    LIBS gufo_qwen_image_21 gufo_qwen_image_21_hip hip::host roc::hipblas
    LABELS hip gpu qwen-image qwen-image-gpu
    SKIP_RETURN_CODE 77)
endif()
