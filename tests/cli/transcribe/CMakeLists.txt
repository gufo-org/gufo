gufo_add_test(transcribe_cli_test
  SOURCES transcribe_test.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/transcribe/transcribe.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/provider_options.cpp
    ${PROJECT_SOURCE_DIR}/src/serving/audio/cpp/audio_buffer.cpp
  LIBS gufo_core gufo_ext_runtime
  LABELS cpu cli audio
  ARGS "${PROJECT_SOURCE_DIR}/tests/functional/fixtures/audio/clear-english-voice.wav")
