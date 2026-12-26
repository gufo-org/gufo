# Qwen3-TTS's tests. They link host libraries, so the root CMakeLists adds
# this directory when the extension is selected.
gufo_add_test(qwen3_tts_loader_test
  SOURCES loader_test.cpp
  LIBS gufo_qwen3_tts
  LABELS cpu models qwen3-tts loader safetensors
  SKIP_RETURN_CODE 77)

gufo_add_test(qwen3_tts_audio_api_test
  SOURCES audio_api_test.cpp
  LIBS gufo_qwen3_tts gufo_test_support
  LABELS cpu models qwen3-tts server api audio quality)

# Built everywhere; without the AVX-512 flags below the predictor is a stub whose
# Supported() is false, and the test skips.
gufo_add_test(qwen3_tts_predictor_cpu_test
  SOURCES predictor_cpu_test.cpp
    ${PROJECT_SOURCE_DIR}/src/models/qwen3_tts/npu/predictor_cpu.cpp
  INCLUDES ${PROJECT_SOURCE_DIR}/include
  LIBS gufo_platform gufo_qwen_npu Threads::Threads
  LABELS cpu models qwen3-tts npu
  SKIP_RETURN_CODE 77)
if(NOT WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  set_source_files_properties(${PROJECT_SOURCE_DIR}/src/models/qwen3_tts/npu/predictor_cpu.cpp
    PROPERTIES COMPILE_OPTIONS
    "-mavx2;-mfma;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni;-O3")
endif()

gufo_add_test(qwen3_tts_prefix_cache_test
  SOURCES prefix_cache_test.cpp
  LABELS cpu models qwen3-tts)

gufo_add_test(qwen3_tts_stream_chunks_test
  SOURCES stream_chunks_test.cpp
  LABELS cpu models qwen3-tts)

gufo_add_test(qwen3_tts_text_wait_test
  SOURCES text_wait_test.cpp
  LABELS cpu models qwen3-tts)

gufo_add_test(qwen3_tts_audio_test
  SOURCES audio_test.cpp
  LIBS gufo_qwen3_tts
  LABELS cpu models qwen3-tts audio quality resampling)

gufo_add_test(qwen3_tts_config_test
  SOURCES config_test.cpp
  LIBS gufo_qwen3_tts
  LABELS cpu models qwen3-tts config quality)

gufo_add_test(qwen3_tts_tokenizer_test
  SOURCES tokenizer_test.cpp
  LIBS gufo_qwen3_tts
  LABELS cpu models qwen3-tts tokenizer
  SKIP_RETURN_CODE 77)

gufo_add_test(qwen3_tts_prompt_test
  SOURCES prompt_test.cpp
  LIBS gufo_qwen3_tts
  LABELS cpu models qwen3-tts prompt quality exact)

add_test(NAME qwen3_tts_reference_artifacts_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/reference/verify_artifacts.py
    --contract
    ${CMAKE_CURRENT_SOURCE_DIR}/reference_contract.json
    --artifacts
    ${PROJECT_SOURCE_DIR}/artifacts/qwen3_tts
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(qwen3_tts_reference_artifacts_test PROPERTIES
  LABELS "cpu;models;qwen3-tts;reference;quality;exact"
  SKIP_RETURN_CODE 77)

if(NOT ENGINE_ENABLE_HIP OR NOT TARGET gufo_qwen3_tts_hip)
  return()
endif()

gufo_add_test(qwen3_tts_encoder_ops_hip_test
  SOURCES encoder_ops_hip_test.cpp
  LIBS gufo_qwen3_tts gufo_qwen3_tts_hip gufo_platform hip::host
  LABELS hip gpu models qwen3-tts quality qwen3-tts-gpu
  SKIP_RETURN_CODE 77)

gufo_add_test(qwen3_tts_predictor_program_hip_test
  SOURCES predictor_program_hip_test.cpp
  LIBS gufo_qwen3_tts gufo_qwen3_tts_hip hip::host
  LABELS hip gpu models qwen3-tts quality exact qwen3-tts-gpu
  SKIP_RETURN_CODE 77)

gufo_add_test(qwen3_tts_synthesis_hip_test
  SOURCES synthesis_hip_test.cpp
  LIBS gufo_qwen3_tts gufo_qwen3_tts_hip gufo_test_source_path
  LABELS hip gpu models qwen3-tts quality external-model slow qwen3-tts-gpu
  SKIP_RETURN_CODE 77)
target_compile_definitions(qwen3_tts_synthesis_hip_test PRIVATE
  GUFO_QWEN3_TTS_SPEECH_FIXTURES="${PROJECT_SOURCE_DIR}/tests/functional/fixtures/audio")

gufo_add_test(qwen3_tts_speech_decoder_hip_test
  SOURCES speech_decoder_hip_test.cpp
  LIBS gufo_qwen3_tts gufo_qwen3_tts_hip hip::host gufo_test_source_path
  LABELS hip gpu rdna35 models qwen3-tts speech-decoder audio quality
    external-model slow opt-qwen3-tts-device-copy qwen3-tts-gpu
  SKIP_RETURN_CODE 77)

gufo_add_test(qwen3_tts_talker_hip_prefill_test
  SOURCES talker_hip_prefill_test.cpp
  LIBS gufo_qwen3_tts gufo_qwen3_tts_hip hip::host
  LABELS hip gpu rdna35 models qwen3-tts talker prefill quality external-model slow
    qwen3-tts-custom-gpu
  SKIP_RETURN_CODE 77)

# One executable, two models: Devlab runs each variant in its model's own job.
gufo_add_test(qwen3_tts_variant_talker_hip_test
  SOURCES variant_talker_hip_test.cpp
  LIBS gufo_qwen3_tts gufo_qwen3_tts_hip hip::host gufo_test_source_path
  ARGS base
  LABELS hip gpu rdna35 models qwen3-tts talker base quality external-model slow
    qwen3-tts-gpu
  SKIP_RETURN_CODE 77)
add_test(NAME qwen3_tts_voice_design_talker_hip_test
  COMMAND qwen3_tts_variant_talker_hip_test voice_design
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(qwen3_tts_voice_design_talker_hip_test PROPERTIES
  LABELS "hip;gpu;rdna35;models;qwen3-tts;talker;voice-design;quality;external-model;slow;qwen3-tts-design-gpu"
  SKIP_RETURN_CODE 77)

# The NPU Base encoders against the GPU ones (needs both; label npu).
gufo_add_test(qwen3_tts_npu_encoders_hip_test
  SOURCES npu_encoders_test.cpp
  LIBS gufo_qwen3_tts gufo_qwen3_tts_hip hip::host
  ARGS ${PROJECT_SOURCE_DIR}/tests/functional/fixtures/audio/clear-english-voice.wav
  LABELS npu hip gpu models qwen3-tts base external-model
  SKIP_RETURN_CODE 77)
# Its encoders open the bfpgemm design; build it with the test.
if(TARGET npu_design_bfpgemm)
  add_dependencies(qwen3_tts_npu_encoders_hip_test npu_design_bfpgemm)
endif()

# The codec decoder of --npu against the GPU's.
gufo_add_test(qwen3_tts_npu_speech_decoder_hip_test
  SOURCES npu_speech_decoder_test.cpp
  LIBS gufo_qwen3_tts gufo_qwen3_tts_hip hip::host
  ARGS ${PROJECT_SOURCE_DIR}/tests/functional/fixtures/audio/clear-english-voice.wav
  LABELS npu hip gpu models qwen3-tts speech-decoder external-model
  SKIP_RETURN_CODE 77)

gufo_add_test(qwen3_tts_base_encoders_hip_test
  SOURCES base_encoders_hip_test.cpp
  LIBS gufo_qwen3_tts gufo_qwen3_tts_hip hip::host gufo_test_source_path
  LABELS hip gpu rdna35 models qwen3-tts base speech-encoder speaker-encoder
    quality external-model slow qwen3-tts-gpu
  SKIP_RETURN_CODE 77)

# Upstream's values, committed beside the tests (fixtures/reference/README.md).
foreach(test IN ITEMS speech_decoder base_encoders variant_talker)
  target_compile_definitions(qwen3_tts_${test}_hip_test PRIVATE
    GUFO_QWEN3_TTS_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/reference")
endforeach()
