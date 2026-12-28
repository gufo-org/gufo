# Family-library tests. They sit with the family they exercise rather than with
# a model, so a change to shared Qwen code has one obvious focused target.

add_executable(qwen_config_test qwen_config_test.cpp)
target_include_directories(qwen_config_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen_config_test PRIVATE gufo_core gufo_qwen_config)
add_test(NAME qwen_config_test COMMAND qwen_config_test)
set_tests_properties(qwen_config_test PROPERTIES
  LABELS "cpu;families;qwen;config;correctness")

add_executable(qwen_draft_vocab_test qwen_draft_vocab_test.cpp)
target_link_libraries(qwen_draft_vocab_test PRIVATE gufo_qwen_draft_vocab)
add_test(NAME qwen_draft_vocab_test COMMAND qwen_draft_vocab_test)
set_tests_properties(qwen_draft_vocab_test PROPERTIES
  LABELS "cpu;families;qwen;speculative;correctness")

# ScanQwenToolCall dialect contract plus the streaming native-tool scan
# workload behind the generation_parse facade; emits one measurement line.
add_executable(qwen_tool_call_scan_test qwen_tool_call_scan_test.cpp)
target_include_directories(qwen_tool_call_scan_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen_tool_call_scan_test PRIVATE gufo_core gufo_qwen_text)
add_test(NAME qwen_tool_call_scan_test COMMAND qwen_tool_call_scan_test)
set_tests_properties(qwen_tool_call_scan_test PROPERTIES
  LABELS "cpu;families;qwen;tokenization;performance" TIMEOUT 300)

# The Qwen3 NPU designs' transfer plans, checked without IRON
# or an NPU.
add_test(NAME npu_decoder_plan_test
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/npu_decoder_plan_test.py)
set_tests_properties(npu_decoder_plan_test PROPERTIES LABELS "cpu;npu" TIMEOUT 30)
add_test(NAME npu_prefill_plan_test
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/npu_prefill_plan_test.py)
set_tests_properties(npu_prefill_plan_test PROPERTIES LABELS "cpu;npu" TIMEOUT 30)

# The compressed qwen3pre instruction streams: the loader's errors, and with
# compiled designs each stream against the SHA-256 recorded from IRON's
# uncompressed output.
add_executable(npu_instruction_file_test npu_instruction_file_test.cpp)
target_include_directories(npu_instruction_file_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(npu_instruction_file_test PRIVATE gufo_core gufo_qwen_npu)
add_test(NAME npu_instruction_file_test COMMAND npu_instruction_file_test)
set_tests_properties(npu_instruction_file_test PROPERTIES LABELS "cpu;npu" TIMEOUT 30)
if(GUFO_NPU_DESIGNS_AVAILABLE)
  add_dependencies(npu_instruction_file_test npu_design_qwen3pre)
  add_test(NAME npu_prefill_stream_test
    COMMAND npu_instruction_file_test "${qwen3pre_NPU_DIR}")
  set_tests_properties(npu_prefill_stream_test PROPERTIES LABELS "cpu;npu" TIMEOUT 30)
endif()

# On-device checks of Qwen3Decoder and Qwen3Prefill against a plain reference
# (compiled designs only); skipped without an NPU.
if(GUFO_NPU_DESIGNS_AVAILABLE)
  add_executable(npu_qwen3dec_device_test npu_qwen3dec_device_test.cpp)
  target_include_directories(npu_qwen3dec_device_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(npu_qwen3dec_device_test PRIVATE gufo_qwen_npu)
  add_dependencies(npu_qwen3dec_device_test npu_design_qwen3dec)
  add_test(NAME npu_qwen3dec_device_test COMMAND npu_qwen3dec_device_test "${qwen3dec_NPU_DIR}")
  set_tests_properties(npu_qwen3dec_device_test PROPERTIES LABELS "cpu;npu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  add_executable(npu_qwen3pre_device_test npu_qwen3pre_device_test.cpp)
  target_include_directories(npu_qwen3pre_device_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(npu_qwen3pre_device_test PRIVATE gufo_qwen_npu)
  add_dependencies(npu_qwen3pre_device_test npu_design_qwen3pre)
  add_test(NAME npu_qwen3pre_device_test COMMAND npu_qwen3pre_device_test "${qwen3pre_NPU_DIR}")
  set_tests_properties(npu_qwen3pre_device_test PROPERTIES LABELS "cpu;npu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()

# Every order of steps of the protocol by which workgroups wait for each other.
add_executable(qwen_waiting_kernels_model_test waiting_kernels_model_test.cpp)
target_include_directories(qwen_waiting_kernels_model_test PRIVATE ${PROJECT_SOURCE_DIR})
add_test(NAME qwen_waiting_kernels_model_test COMMAND qwen_waiting_kernels_model_test)
set_tests_properties(qwen_waiting_kernels_model_test PROPERTIES
  LABELS "cpu;families;qwen" TIMEOUT 120)

# The BF16 kernels Qwen3-TTS, Qwen3-ASR and YuE2 share, against the arithmetic
# of the reference kernels.
if(TARGET gufo_qwen_eager)
  add_executable(qwen_eager_kernels_hip_test eager_kernels_hip_test.hip)
  target_include_directories(qwen_eager_kernels_hip_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(qwen_eager_kernels_hip_test PRIVATE gufo_qwen_eager)
  add_test(NAME qwen_eager_kernels_hip_test COMMAND qwen_eager_kernels_hip_test)
  set_tests_properties(qwen_eager_kernels_hip_test PROPERTIES
    LABELS "families;qwen;hip;gpu;rdna35;quality;exact"
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)

  # The programs whose workgroups wait for each other, stopped at every stage.
  add_executable(qwen_eager_program_hip_test eager_program_hip_test.cpp)
  target_link_libraries(qwen_eager_program_hip_test PRIVATE gufo_qwen_eager)
  add_test(NAME qwen_eager_program_hip_test COMMAND qwen_eager_program_hip_test)
  set_tests_properties(qwen_eager_program_hip_test PROPERTIES
    LABELS "families;qwen;hip;gpu;rdna35;quality;exact"
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)
endif()

# Every kernel of the shared vision encoder against plain FP64 loops.
if(ENGINE_ENABLE_HIP AND TARGET gufo_qwen_vision)
  add_executable(qwen_vision_kernels_hip_test vision_kernels_test.hip)
  target_include_directories(qwen_vision_kernels_hip_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(qwen_vision_kernels_hip_test PRIVATE gufo_qwen_vision)
  add_test(NAME qwen_vision_kernels_hip_test COMMAND qwen_vision_kernels_hip_test)
  set_tests_properties(qwen_vision_kernels_hip_test PROPERTIES
    LABELS "families;qwen;vision;hip;gpu;rdna35;quality"
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)
endif()

# What several engines share is in the memory need each of them announces.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME qwen_shared_uncounted_allocations_test
  COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py
    ${CMAKE_CURRENT_SOURCE_DIR}/vision_uncounted_allocations.json
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels_uncounted_allocations.json
    ${CMAKE_CURRENT_SOURCE_DIR}/eager_uncounted_allocations.json)
set_tests_properties(qwen_shared_uncounted_allocations_test PROPERTIES
  LABELS "cpu;repository;families;qwen" TIMEOUT 30)
if(ENGINE_ENABLE_HIP AND TARGET gufo_qwen_kernels)
  gufo_add_test(qwen_q8_narrow_index_hip_test DISCOVER
    SOURCES q8_narrow_index_hip_test.hip
    LIBS gufo_qwen_hip_common hip::host
    LABELS families qwen hip gpu rdna35 quality exact
    SKIP_RETURN_CODE 77 TIMEOUT 300 PROPERTIES RUN_SERIAL TRUE)
  target_compile_definitions(qwen_q8_narrow_index_hip_test PRIVATE ENGINE_ENABLE_HIP=1)
  target_compile_options(qwen_q8_narrow_index_hip_test PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-fno-slp-vectorize>)
endif()
