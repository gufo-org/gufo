gufo_add_test(transcribe_cli_test
  SOURCES transcribe_test.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/transcribe/transcribe.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/provider_options.cpp
    ${PROJECT_SOURCE_DIR}/src/serving/audio/cpp/audio_buffer.cpp
  LIBS gufo_core gufo_ext_runtime
  LABELS cpu cli audio
  ARGS "${PROJECT_SOURCE_DIR}/tests/functional/fixtures/audio/clear-english-voice.wav")

# `gufo transcribe` of the program itself. It builds the model of fixture/ as
# an extension module first.
if(Python3_EXECUTABLE)
  add_test(NAME transcribe_program_test
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/program_test.py
      $<TARGET_FILE:gufo>)
  set_tests_properties(transcribe_program_test PROPERTIES
    LABELS "cpu;cli;audio;extensions" PROCESSORS 2 TIMEOUT 300)
endif()
