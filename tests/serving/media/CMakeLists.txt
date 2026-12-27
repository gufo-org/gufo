gufo_add_test(media_video_test
  SOURCES media_video_test.cpp
  LIBS gufo_test_text
  LABELS cpu server correctness
  TIMEOUT 60
  SKIP_RETURN_CODE 77)

# The decoders, formats, filters and H.264 + AAC encode Gufo runs FFmpeg
# for; the Nix FFmpeg runs the same script as its install check.
find_program(GUFO_FFMPEG_CHECK_PROGRAM NAMES "${GUFO_FFMPEG_EXECUTABLE}")
find_program(GUFO_FFPROBE_CHECK_PROGRAM NAMES "${GUFO_FFPROBE_EXECUTABLE}")
if (GUFO_FFMPEG_CHECK_PROGRAM AND GUFO_FFPROBE_CHECK_PROGRAM)
  add_test(NAME ffmpeg_capabilities_test COMMAND "${CMAKE_COMMAND}"
    "-DFFMPEG=${GUFO_FFMPEG_CHECK_PROGRAM}"
    "-DFFPROBE=${GUFO_FFPROBE_CHECK_PROGRAM}"
    "-DWORK_DIR=${PROJECT_BINARY_DIR}/ffmpeg_capabilities_test"
    -P "${PROJECT_SOURCE_DIR}/cmake/check_ffmpeg.cmake"
    WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
  set_tests_properties(ffmpeg_capabilities_test PROPERTIES
    LABELS "cpu;ffmpeg;correctness" TIMEOUT 60)
endif()
