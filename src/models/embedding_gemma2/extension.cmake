# EmbeddingGemma 2 text, image and audio embeddings extension.

gufo_extension_target(
  NAME gufo_embedding_gemma2
  SOURCES
    audio_processor.cpp
    audio_decoder.cpp
    video_processor.cpp
    batch_scheduler.cpp
    image_processor.cpp
    config.cpp
    loader.cpp
    tensor.cpp
    tokenizer.cpp
    tokenizer_loader.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_platform
    gufo_rust
    Threads::Threads
)

if(TARGET gufo_embedding_gemma2)
  target_include_directories(gufo_embedding_gemma2 PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )

  # The features stay the same bits with every instruction set, and roots need
  # no errno to run side by side.
  set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/audio_processor.cpp
    TARGET_DIRECTORY gufo_embedding_gemma2
    PROPERTIES COMPILE_OPTIONS
      "${GUFO_CLANG_OPTION}-ffp-contract=off;${GUFO_CLANG_OPTION}-fno-math-errno")

  # Video libraries load on the first video request; the manifest's packages
  # provide their headers and locations.
  set(video_libraries "")
  foreach(component IN ITEMS avformat avcodec avutil swscale)
    string(TOUPPER "${component}" upper)
    target_include_directories(gufo_embedding_gemma2 PRIVATE
      ${lib${component}_INCLUDE_DIRS})
    target_compile_options(gufo_embedding_gemma2 PRIVATE
      ${lib${component}_CFLAGS_OTHER})
    if(WIN32)
      string(REGEX MATCH "^[0-9]+" major "${lib${component}_VERSION}")
      if(NOT major)
        message(FATAL_ERROR "Missing FFmpeg ${component} runtime version")
      endif()
      list(GET lib${component}_LIBRARY_DIRS 0 runtime_libdir)
      cmake_path(SET runtime NORMALIZE "${runtime_libdir}/../bin/${component}-${major}.dll")
      string(APPEND video_libraries "${component}-${major}.dll\n")
    else()
      find_library(GUFO_${upper}_LIBRARY NAMES ${component}
        HINTS ${lib${component}_LIBRARY_DIRS} REQUIRED)
      file(REAL_PATH "${GUFO_${upper}_LIBRARY}" runtime)
    endif()
    target_compile_definitions(gufo_embedding_gemma2 PRIVATE
      "GUFO_${upper}_LIBRARY=\"${runtime}\"")
  endforeach()
  if(WIN32)
    file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/gufo-video-libraries.txt"
      CONTENT "${video_libraries}")
  endif()

  # Float32 CPU oracle for the HIP runtime; tests link it explicitly.
  add_library(gufo_embedding_gemma2_reference STATIC EXCLUDE_FROM_ALL
    ${GUFO_EXTENSION_BUILD_ROOT}/reference/cpu_encoder.cpp
  )
  target_include_directories(gufo_embedding_gemma2_reference PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
  target_link_libraries(gufo_embedding_gemma2_reference PUBLIC
    gufo_embedding_gemma2
  )
endif()

gufo_extension_target(
  NAME gufo_embedding_gemma2_hip
  SOURCES
    hip/encoder_runtime.cpp
    npu/audio_npu.cpp
    npu/encoder_cpu.cpp
    npu/patch_attention.cpp
    npu/encoder_layers.cpp
    npu/encoder_npu.cpp
    npu/vision_npu.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_embedding_gemma2
    gufo_qwen_npu
    hip::host
    roc::hipblas
)

if(TARGET gufo_embedding_gemma2_hip)
  gufo_extension_hip_sources(gufo_embedding_gemma2_hip
    SOURCES
      hip/audio_runtime.hip
      hip/projections.hip
      hip/text_ops.hip
      hip/vision_ops.hip
  )
  target_include_directories(gufo_embedding_gemma2_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
    ${GUFO_EXTENSION_BUILD_ROOT}/hip
  )
  target_compile_definitions(gufo_embedding_gemma2_hip PUBLIC ENGINE_ENABLE_HIP=1)
  # AVX-512, checked at run time; x86-64 Linux only (a stub elsewhere).
  if(NOT WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set_source_files_properties(
      ${CMAKE_CURRENT_LIST_DIR}/npu/encoder_cpu.cpp
      ${CMAKE_CURRENT_LIST_DIR}/npu/patch_attention.cpp
      TARGET_DIRECTORY gufo_embedding_gemma2_hip
      PROPERTIES COMPILE_OPTIONS
        "-mavx2;-mfma;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512bf16;-O3")
  endif()
endif()

if(BUILD_TESTING)
  # Every load-time buffer is counted by the announced memory need.
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME embedding_gemma2.uncounted_allocations
    COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py
      ${CMAKE_CURRENT_LIST_DIR}/tests/uncounted_allocations.json)
  set_tests_properties(embedding_gemma2.uncounted_allocations PROPERTIES
    LABELS "cpu;repository;embedding-gemma2" TIMEOUT 30)
endif()
