# Image provider startup options and request capabilities with fake
# providers; no sockets, so it runs on every host.
gufo_add_test(image_api_test
  SOURCES image_api_test.cpp
  LIBS gufo_test_text gufo_llm_cli
  LABELS cpu server api image)

# The A1111 (sdapi) image API with a recording runner; no sockets.
gufo_add_test(sdapi_test
  SOURCES sdapi_test.cpp
  LIBS gufo_test_text gufo_llm_cli
  LABELS cpu server api image)

# The Rust embedding request decoder with expected outcomes; no sockets or
# device.
gufo_add_test(embedding_request_test
  SOURCES embedding_request_test.cpp
  LIBS gufo_test_text
  LABELS cpu server api embedding correctness)

# The Rust image request decoder with expected outcomes; no sockets, device
# or model.
gufo_add_test(image_request_test
  SOURCES image_request_test.cpp
  LIBS gufo_test_text gufo_llm_cli
  LABELS cpu server api image correctness)

# The Rust speech request decoder with expected outcomes; no sockets,
# device or model.
gufo_add_test(speech_request_test
  SOURCES speech_request_test.cpp
  LIBS gufo_test_text
  LABELS cpu server api audio correctness)

gufo_add_test(media_api_test
  SOURCES media_api_test.cpp
  LIBS gufo_test_text
  LABELS cpu server http api correctness
  TIMEOUT 60)

gufo_add_test(rerank_api_test
  SOURCES rerank_api_test.cpp
  LIBS gufo_test_text
  LABELS cpu server http api correctness
  TIMEOUT 30)

gufo_add_test(text_request_test
  SOURCES text_request_test.cpp
  LIBS gufo_test_text
  LABELS cpu server text
  TIMEOUT 60)

gufo_add_test(transcription_request_test
  SOURCES transcription_request_test.cpp
  LIBS gufo_test_text
  LABELS cpu server audio asr
  TIMEOUT 30)

gufo_add_test(audio_asr_result_test
  SOURCES audio_asr_result_test.cpp
  LIBS gufo_test_text
  LABELS cpu server audio asr
  TIMEOUT 10)

gufo_add_test(http_text_replies_test
  SOURCES http_text_replies_test.cpp
  LIBS gufo_test_text
  LABELS cpu server http text correctness
  TIMEOUT 60)
target_compile_definitions(http_text_replies_test PRIVATE
  GUFO_HTTP_TEXT_REPLIES="${PROJECT_SOURCE_DIR}/tests/serving/api/http_text_replies.golden")

gufo_add_test(cache_events_replies_test
  SOURCES cache_events_replies_test.cpp
  LIBS gufo_test_text
  LABELS cpu server http cache correctness
  TIMEOUT 60)
target_compile_definitions(cache_events_replies_test PRIVATE
  GUFO_CACHE_EVENTS_REPLIES="${PROJECT_SOURCE_DIR}/tests/serving/api/cache_events_replies.golden")
