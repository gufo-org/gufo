gufo_add_test(audio_decode_test
  SOURCES audio_decode_test.cpp
  LIBS gufo_core
  LABELS cpu audio correctness)
target_compile_definitions(audio_decode_test PRIVATE
  GUFO_AUDIO_DECODE_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures/audio")
