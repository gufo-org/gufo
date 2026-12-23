gufo_add_test(webp_decode_test
  SOURCES webp_decode_test.cpp
  LIBS gufo_core
  LABELS cpu image correctness
  DISCOVER)
target_compile_definitions(webp_decode_test PRIVATE
  GUFO_WEBP_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures/webp")
