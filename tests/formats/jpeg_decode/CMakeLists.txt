gufo_add_test(jpeg_decode_test
  SOURCES jpeg_decode_test.cpp
  LIBS gufo_core
  LABELS cpu image correctness)
target_compile_definitions(jpeg_decode_test PRIVATE
  GUFO_JPEG_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures/jpeg")
