# Qwen4-35B-A3B's checks that link host libraries: the root CMakeLists adds
# this directory. The shared engine's tests are in tests/families/qwen/qwen4exp/;
# the probe test is registered in ../extension.cmake.
add_custom_target(qwen4_35b_a3b_tests)

# The MTP draft policy priced with this model's measured costs.
add_executable(qwen4_35b_a3b_mtp_sampling_test mtp_sampling_test.cpp)
target_link_libraries(qwen4_35b_a3b_mtp_sampling_test PRIVATE
  gufo_qwen4_35b_a3b gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4_35b_a3b.mtp_sampling COMMAND qwen4_35b_a3b_mtp_sampling_test)
set_tests_properties(qwen4_35b_a3b.mtp_sampling PROPERTIES
  LABELS "qwen4-35b-a3b;cpu")
add_dependencies(qwen4_35b_a3b_tests qwen4_35b_a3b_mtp_sampling_test)

# The setups in which the announced memory need has a measured error.
add_executable(qwen4_35b_a3b_memory_need_error_test memory_need_error_test.cpp)
target_link_libraries(qwen4_35b_a3b_memory_need_error_test PRIVATE
  gufo_qwen4_35b_a3b)
add_test(NAME qwen4_35b_a3b.memory_need_error
  COMMAND qwen4_35b_a3b_memory_need_error_test)
set_tests_properties(qwen4_35b_a3b.memory_need_error PROPERTIES
  LABELS "qwen4-35b-a3b;cpu")
add_dependencies(qwen4_35b_a3b_tests qwen4_35b_a3b_memory_need_error_test)

if(TARGET gufo_qwen4_35b_a3b_hip)
  # Use SC117 P3 rank-2 F16 with UD-Q4_K_XL and the external Q8_0 MTP
  # head. QWEN4_35B_A3B_MIXED_LORA must change the poem logits and let
  # the counting prompt reach the second predictor body.
  gufo_add_test(qwen4_35b_a3b_mixed_lora_test DISCOVER
    SOURCES mixed_lora_test.cpp
    LIBS gufo_qwen4_35b_a3b_hip gufo_qwen_qwen4exp_engine hip::host
    LABELS qwen4-35b-a3b hip gpu gfx1151 external-model
    SKIP_RETURN_CODE 77 TIMEOUT 600 PROPERTIES RUN_SERIAL TRUE)

  # A prompt prefilled in two passes, split at every row, against one pass
  # (#1843). QWEN4_35B_A3B_MODEL names the first GGUF shard, else the store's
  # qwen4-35b-a3b-q4 under GUFO_MODELS_DIR; without either the test is skipped.
  add_executable(qwen4_35b_a3b_split_prefill_test
    split_prefill_test.cpp)
  target_link_libraries(qwen4_35b_a3b_split_prefill_test PRIVATE
    gufo_qwen4_35b_a3b_hip gufo_qwen_qwen4exp_engine hip::host)
  add_test(NAME qwen4_35b_a3b.split_prefill
    COMMAND qwen4_35b_a3b_split_prefill_test)
  set_tests_properties(qwen4_35b_a3b.split_prefill PROPERTIES
    LABELS "qwen4-35b-a3b;hip;gpu;gfx1151;external-model;qwen4-35b-a3b-gpu"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    TIMEOUT 600)

  # Use the first UD-Q4_K_XL shard for both QWEN4_35B_A3B_MODEL and
  # QWEN4_35B_A3B_MTP_MODEL to exercise the built-in draft head; by default
  # both name the store's qwen4-35b-a3b-q4 under GUFO_MODELS_DIR.
  add_executable(qwen4_35b_a3b_mtp_frontier_test EXCLUDE_FROM_ALL
    mtp_frontier_test.cpp)
  target_link_libraries(qwen4_35b_a3b_mtp_frontier_test PRIVATE
    gufo_qwen4_35b_a3b_hip gufo_qwen_qwen4exp_engine hip::host)
  add_test(NAME qwen4_35b_a3b.mtp_frontier
    COMMAND qwen4_35b_a3b_mtp_frontier_test)
  set_tests_properties(qwen4_35b_a3b.mtp_frontier PROPERTIES
    LABELS "qwen4-35b-a3b;hip;gpu;gfx1151;external-model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    TIMEOUT 600)
endif()
