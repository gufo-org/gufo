# Qwen3-ASR 1.7B extension.

gufo_extension_target(
  NAME gufo_qwen3_asr
  SOURCES
    audio.cpp
    bpe.cpp
    config.cpp
    live_text.cpp
    loader.cpp
    prompt.cpp
    tensor.cpp
    tokenizer.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    ICU::uc
    Threads::Threads
)

if(TARGET gufo_qwen3_asr)
  target_include_directories(gufo_qwen3_asr PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_qwen3_asr_hip
  SOURCES
    hip/transcription_runtime.cpp
    npu/audio_encoder.cpp
    npu/audio_front.cpp
    npu/drafts.cpp
    npu/runtime.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_asr
    gufo_qwen_eager
    gufo_qwen_npu
    hip::host
    roc::hipblas
    roc::hipblaslt
)

if(TARGET gufo_qwen3_asr_hip)
  gufo_extension_hip_sources(gufo_qwen3_asr_hip
    SOURCES
      hip/audio_encoder_runtime.cpp
      hip/audio_ops.hip
      hip/convolution.hip
      hip/blas.cpp
      hip/draft_decoder.hip
      hip/text_decoder_runtime.cpp
      hip/text_ops.hip
  )
  target_compile_definitions(gufo_qwen3_asr_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_qwen3_asr_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
    ${GUFO_EXTENSION_BUILD_ROOT}/hip
  )
  # The NPU runtime's CPU operators. AVX-512, checked at run time, on x86-64
  # Linux only; elsewhere AVX2 and FMA, as src/platform/npu/host_ops.
  if(NOT WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/npu/audio_front.cpp
      TARGET_DIRECTORY gufo_qwen3_asr_hip
      PROPERTIES COMPILE_OPTIONS
        "-mavx2;-mfma;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512bf16;-O3")
  else()
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/npu/audio_front.cpp
      TARGET_DIRECTORY gufo_qwen3_asr_hip
      PROPERTIES COMPILE_OPTIONS
        "$<IF:$<CXX_COMPILER_ID:MSVC>,/arch:AVX2,-mavx2;-mfma;-O3>")
  endif()
endif()

if(BUILD_TESTING)
  # Every load-time buffer is counted by the announced memory need.
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME qwen3_asr.uncounted_allocations
    COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py
      ${CMAKE_CURRENT_LIST_DIR}/tests/uncounted_allocations.json)
  set_tests_properties(qwen3_asr.uncounted_allocations PROPERTIES
    LABELS "cpu;repository;qwen3-asr" TIMEOUT 30)
endif()
