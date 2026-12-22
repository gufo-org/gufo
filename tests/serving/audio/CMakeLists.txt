gufo_add_test(websocket_frame_test
  SOURCES websocket_frame_test.cpp
  LIBS gufo_core OpenSSL::Crypto
  LABELS cpu server correctness)

gufo_add_test(audio_buffer_test
  SOURCES audio_buffer_test.cpp
  LIBS gufo_http
  LABELS cpu server audio asr
  TIMEOUT 15)
