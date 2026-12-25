gufo_add_test(audio_buffer_test
  SOURCES audio_buffer_test.cpp
  LIBS gufo_http
  LABELS cpu server audio asr
  TIMEOUT 15)
