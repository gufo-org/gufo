# Qwen3-TTS 12Hz 1.7B extension.

gufo_extension_target(
  NAME gufo_qwen3_tts
  SOURCES
    audio.cpp
    config.cpp
    loader.cpp
    prompt.cpp
    speaker_features.cpp
    sampling.cpp
    tensor.cpp
    tokenizer.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_qwen_control_tokens
    ICU::uc
    Threads::Threads
)

if(TARGET gufo_qwen3_tts)
  target_include_directories(gufo_qwen3_tts PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_qwen3_tts_hip
  SOURCES
    hip/encoder_support.cpp
    hip/speaker_encoder_runtime.cpp
    hip/speech_encoder_runtime.cpp
    hip/speech_decoder_runtime.cpp
    hip/synthesis_runtime.cpp
    hip/talker_runtime.cpp
    npu/codec_cpu.cpp
    npu/encoders_cpu.cpp
    npu/predictor_cpu.cpp
    npu/speaker_encoder_npu.cpp
    npu/speech_decoder_npu.cpp
    npu/speech_encoder_npu.cpp
    npu/talker_npu.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_tts
    gufo_qwen_kernels
    gufo_qwen_eager
    gufo_qwen_npu
    hip::host
    roc::hipblas
    roc::rocblas
)

if(TARGET gufo_qwen3_tts_hip)
  gufo_extension_hip_sources(gufo_qwen3_tts_hip
    SOURCES
      hip/encoder_ops.hip
      hip/speech_decoder_ops.hip
      hip/predictor_program.hip
      hip/speech_decoder_stages.hip
  )
  target_compile_definitions(gufo_qwen3_tts_hip PUBLIC ENGINE_ENABLE_HIP=1)
  # The NPU runtimes' CPU operators: AVX2 + FMA, as src/platform/npu/host_ops.
  set_source_files_properties(
    ${CMAKE_CURRENT_LIST_DIR}/npu/speaker_encoder_npu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/npu/speech_decoder_npu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/npu/speech_encoder_npu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/npu/talker_npu.cpp
    TARGET_DIRECTORY gufo_qwen3_tts_hip
    PROPERTIES COMPILE_OPTIONS
      "$<IF:$<CXX_COMPILER_ID:MSVC>,/arch:AVX2,-mavx2;-mfma;-O3>")
  # AVX-512, checked at run time; x86-64 Linux only (stubs elsewhere).
  if(NOT WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/npu/predictor_cpu.cpp
      TARGET_DIRECTORY gufo_qwen3_tts_hip
      PROPERTIES COMPILE_OPTIONS
        "-mavx2;-mfma;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni;-O3")
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/npu/codec_cpu.cpp
      ${CMAKE_CURRENT_LIST_DIR}/npu/encoders_cpu.cpp
      TARGET_DIRECTORY gufo_qwen3_tts_hip
      PROPERTIES COMPILE_OPTIONS
        "-mavx2;-mfma;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512bf16;-O3")
  endif()
  target_include_directories(gufo_qwen3_tts_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
    ${GUFO_EXTENSION_BUILD_ROOT}/hip
  )
endif()

if(BUILD_TESTING)
  # Every load-time buffer is counted by the announced memory need.
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME qwen3_tts.uncounted_allocations
    COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py
      ${CMAKE_CURRENT_LIST_DIR}/tests/uncounted_allocations.json)
  set_tests_properties(qwen3_tts.uncounted_allocations PROPERTIES
    LABELS "cpu;repository;qwen3-tts" TIMEOUT 30)
endif()
