# Tests of the shared qwen4exp engine (src/families/qwen/qwen4exp_*), which
# Qwen3.8-Flash-Next and Qwen4-35B-A3B run. Small operator checks are the
# default and cover every known geometry where a kernel depends on it; the
# model probes are built explicitly, once per model, under the model's name.
# Tests that need a model's artifacts stay with the model
# (src/models/qwen38_flash_next/tests/). Targets are spelled out, not generated,
# so the ownership audit (check-extension-isolation.py) can attribute them.

add_custom_target(qwen4exp_tests)

# Every load-time buffer is counted by the announced memory need.
add_test(NAME qwen4exp_uncounted_allocations_test
  COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py
    ${CMAKE_CURRENT_SOURCE_DIR}/uncounted_allocations.json)
set_tests_properties(qwen4exp_uncounted_allocations_test PROPERTIES
  LABELS "cpu;repository;qwen4exp" TIMEOUT 30)

add_executable(qwen4exp_runner_options_test runner_options_test.cpp)
target_include_directories(qwen4exp_runner_options_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_runner_options_test PRIVATE
  gufo_qwen_qwen4exp_engine_host gufo_mem)
add_test(NAME qwen4exp.runner_options COMMAND qwen4exp_runner_options_test)
set_tests_properties(qwen4exp.runner_options PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_runner_options_test)

add_executable(qwen4exp_weight_source_test weight_source_test.cpp)
target_include_directories(qwen4exp_weight_source_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_weight_source_test PRIVATE gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4exp.weight_source COMMAND qwen4exp_weight_source_test)
set_tests_properties(qwen4exp.weight_source PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_weight_source_test)

add_executable(qwen4exp_mtp_format_reject_test mtp_format_reject_test.cpp)
target_include_directories(qwen4exp_mtp_format_reject_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_mtp_format_reject_test PRIVATE gufo_qwen_qwen4exp_model)
add_test(NAME qwen4exp.mtp_format_reject COMMAND qwen4exp_mtp_format_reject_test)
set_tests_properties(qwen4exp.mtp_format_reject PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_mtp_format_reject_test)

add_executable(qwen4exp_continuation_layout_test continuation_layout_test.cpp)
target_include_directories(qwen4exp_continuation_layout_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_continuation_layout_test PRIVATE gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4exp.continuation_layout COMMAND qwen4exp_continuation_layout_test)
set_tests_properties(qwen4exp.continuation_layout PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_continuation_layout_test)

add_executable(qwen4exp_image_context_test image_context_test.cpp)
target_include_directories(qwen4exp_image_context_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_image_context_test PRIVATE gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4exp.image_context COMMAND qwen4exp_image_context_test)
set_tests_properties(qwen4exp.image_context PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_image_context_test)

add_executable(qwen4exp_ngram_test ngram_test.cpp)
target_include_directories(qwen4exp_ngram_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_ngram_test PRIVATE gufo_qwen_qwen4exp_model)
add_test(NAME qwen4exp.ngram COMMAND qwen4exp_ngram_test)
set_tests_properties(qwen4exp.ngram PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_ngram_test)

add_executable(qwen4exp_script_extension_test script_extension_test.cpp)
target_include_directories(qwen4exp_script_extension_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_script_extension_test PRIVATE gufo_qwen_qwen4exp_model)
add_test(NAME qwen4exp.script_extension COMMAND qwen4exp_script_extension_test)
set_tests_properties(qwen4exp.script_extension PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_script_extension_test)

add_executable(qwen4exp_dflash2_metadata_test dflash2_metadata_test.cpp)
target_include_directories(qwen4exp_dflash2_metadata_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_dflash2_metadata_test PRIVATE gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4exp.dflash2_metadata COMMAND qwen4exp_dflash2_metadata_test)
set_tests_properties(qwen4exp.dflash2_metadata PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_dflash2_metadata_test)

gufo_add_test(qwen4exp_wide_sampling_test DISCOVER
  SOURCES wide_sampling_test.cpp
  LIBS gufo_qwen_qwen4exp_engine_host
  LABELS cpu families qwen qwen4exp)
add_dependencies(qwen4exp_tests qwen4exp_wide_sampling_test)

add_executable(qwen4exp_screened_row_test screened_row_test.cpp)
target_include_directories(qwen4exp_screened_row_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_screened_row_test PRIVATE gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4exp.screened_row COMMAND qwen4exp_screened_row_test)
set_tests_properties(qwen4exp.screened_row PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_screened_row_test)

add_executable(qwen4exp_dflash2_policy_test dflash2_policy_test.cpp)
target_include_directories(qwen4exp_dflash2_policy_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_dflash2_policy_test PRIVATE gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4exp.dflash2_policy COMMAND qwen4exp_dflash2_policy_test)
set_tests_properties(qwen4exp.dflash2_policy PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_dflash2_policy_test)

add_executable(qwen4exp_rope_scaling_test rope_scaling_test.cpp)
target_include_directories(qwen4exp_rope_scaling_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_rope_scaling_test PRIVATE gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4exp.rope_scaling COMMAND qwen4exp_rope_scaling_test)
set_tests_properties(qwen4exp.rope_scaling PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_rope_scaling_test)

# The HF-oracle/off-bit-identity checks link the scalar model oracle.

add_executable(qwen4exp_rope_scaling_oracle_test rope_scaling_oracle_test.cpp)
target_include_directories(qwen4exp_rope_scaling_oracle_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_rope_scaling_oracle_test PRIVATE gufo_qwen_qwen4exp_reference)
add_test(NAME qwen4exp.rope_scaling_oracle COMMAND qwen4exp_rope_scaling_oracle_test)
set_tests_properties(qwen4exp.rope_scaling_oracle PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_rope_scaling_oracle_test)

add_executable(qwen4exp_prompt_lookup_test prompt_lookup_test.cpp)
target_include_directories(qwen4exp_prompt_lookup_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_prompt_lookup_test PRIVATE gufo_core)
add_test(NAME qwen4exp.prompt_lookup COMMAND qwen4exp_prompt_lookup_test)
set_tests_properties(qwen4exp.prompt_lookup PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_prompt_lookup_test)

# TP=2 weight partition (HIP-free).
add_executable(qwen4exp_tp_partition_test tp_partition_test.cpp)
target_include_directories(qwen4exp_tp_partition_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_tp_partition_test PRIVATE gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4exp.tp_partition COMMAND qwen4exp_tp_partition_test)
set_tests_properties(qwen4exp.tp_partition PROPERTIES
  LABELS "qwen4exp;families;qwen;cpu")
add_dependencies(qwen4exp_tests qwen4exp_tp_partition_test)

# The F32 oracle alone, under each model's name (reference_probe).
set_source_files_properties(reference_probe.cpp PROPERTIES COMPILE_OPTIONS "-O2")

if (TARGET gufo_qwen38_flash_next)
  add_executable(qwen38_flash_next_reference_probe EXCLUDE_FROM_ALL reference_probe.cpp)
  target_include_directories(qwen38_flash_next_reference_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(qwen38_flash_next_reference_probe PRIVATE
    gufo_qwen_qwen4exp_reference gufo::qwen_family)
endif()

if (TARGET gufo_qwen4_35b_a3b)
  add_executable(qwen4_35b_a3b_reference_probe EXCLUDE_FROM_ALL reference_probe.cpp)
  target_include_directories(qwen4_35b_a3b_reference_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(qwen4_35b_a3b_reference_probe PRIVATE
    gufo_qwen_qwen4exp_reference gufo::qwen_family)
endif()


if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

# The family's default operator tables at both geometries (DefaultOps<G>).
add_library(qwen4exp_test_ops STATIC EXCLUDE_FROM_ALL qwen4exp_test_ops.hip.cpp)
set_source_files_properties(qwen4exp_test_ops.hip.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(qwen4exp_test_ops PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_options(qwen4exp_test_ops PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
target_link_libraries(qwen4exp_test_ops PUBLIC
  gufo_qwen_qwen4exp_kernels hip::host)

add_library(qwen4exp_test_hip INTERFACE)
target_link_libraries(qwen4exp_test_hip INTERFACE
  gufo_qwen_qwen4exp_engine qwen4exp_test_ops gufo_logging hip::host)

add_executable(qwen4exp_mtp_ops_test mtp_ops_test.cpp)
target_include_directories(qwen4exp_mtp_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_mtp_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.mtp_ops COMMAND qwen4exp_mtp_ops_test)
set_tests_properties(qwen4exp.mtp_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_mtp_ops_test)

add_executable(qwen4exp_head_screen_test head_screen_test.cpp)
target_include_directories(qwen4exp_head_screen_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_head_screen_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.head_screen COMMAND qwen4exp_head_screen_test)
set_tests_properties(qwen4exp.head_screen PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_head_screen_test)

add_executable(qwen4exp_q6k_head_screen_test q6k_head_screen_test.cpp)
target_include_directories(qwen4exp_q6k_head_screen_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_q6k_head_screen_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.q6k_head_screen COMMAND qwen4exp_q6k_head_screen_test)
set_tests_properties(qwen4exp.q6k_head_screen PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels"
  SKIP_RETURN_CODE 77)
add_dependencies(qwen4exp_tests qwen4exp_q6k_head_screen_test)

add_executable(qwen4exp_bf16_head_screen_test bf16_head_screen_test.cpp)
target_include_directories(qwen4exp_bf16_head_screen_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_bf16_head_screen_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.bf16_head_screen COMMAND qwen4exp_bf16_head_screen_test)
set_tests_properties(qwen4exp.bf16_head_screen PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_bf16_head_screen_test)

add_executable(qwen4exp_blaslt_ops_test blaslt_ops_test.cpp)
target_include_directories(qwen4exp_blaslt_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_blaslt_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.blaslt_ops COMMAND qwen4exp_blaslt_ops_test)
set_tests_properties(qwen4exp.blaslt_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_blaslt_ops_test)

add_executable(qwen4exp_hc_mix_ops_test hc_mix_ops_test.cpp)
target_include_directories(qwen4exp_hc_mix_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_hc_mix_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.hc_mix_ops COMMAND qwen4exp_hc_mix_ops_test)
set_tests_properties(qwen4exp.hc_mix_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_hc_mix_ops_test)

add_executable(qwen4exp_step_reader_test step_reader_test.cpp)
target_include_directories(qwen4exp_step_reader_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_step_reader_test PRIVATE gufo_qwen_qwen4exp_engine)
add_test(NAME qwen4exp.step_reader COMMAND qwen4exp_step_reader_test)
set_tests_properties(qwen4exp.step_reader PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_step_reader_test)

add_executable(qwen4exp_hc_route_ops_test hc_route_ops_test.cpp)
target_include_directories(qwen4exp_hc_route_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_hc_route_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.hc_route_ops COMMAND qwen4exp_hc_route_ops_test)
set_tests_properties(qwen4exp.hc_route_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_hc_route_ops_test)

add_executable(qwen4exp_gdn_ops_test gdn_ops_test.cpp)
target_include_directories(qwen4exp_gdn_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_gdn_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.gdn_ops COMMAND qwen4exp_gdn_ops_test)
set_tests_properties(qwen4exp.gdn_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_gdn_ops_test)

add_executable(qwen4exp_attention_ops_test attention_ops_test.cpp)
target_include_directories(qwen4exp_attention_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_attention_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.attention_ops COMMAND qwen4exp_attention_ops_test)
set_tests_properties(qwen4exp.attention_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_attention_ops_test)

add_executable(qwen4exp_moe_epilogue_ops_test moe_epilogue_ops_test.cpp)
target_include_directories(qwen4exp_moe_epilogue_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_moe_epilogue_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.moe_epilogue_ops COMMAND qwen4exp_moe_epilogue_ops_test)
set_tests_properties(qwen4exp.moe_epilogue_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_moe_epilogue_ops_test)

add_executable(qwen4exp_moe_ids_ops_test moe_ids_ops_test.cpp)
target_include_directories(qwen4exp_moe_ids_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_moe_ids_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.moe_ids_ops COMMAND qwen4exp_moe_ids_ops_test)
set_tests_properties(qwen4exp.moe_ids_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_moe_ids_ops_test)

add_executable(qwen4exp_projection_ops_test projection_ops_test.cpp)
target_include_directories(qwen4exp_projection_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_projection_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.projection_ops COMMAND qwen4exp_projection_ops_test)
set_tests_properties(qwen4exp.projection_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_projection_ops_test)

add_executable(qwen4exp_f16_projection_ops_test f16_projection_ops_test.cpp)
target_include_directories(qwen4exp_f16_projection_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_f16_projection_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.f16_projection_ops COMMAND qwen4exp_f16_projection_ops_test)
set_tests_properties(qwen4exp.f16_projection_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_f16_projection_ops_test)

add_executable(qwen4exp_routed_wmma_ops_test routed_wmma_ops_test.cpp)
target_include_directories(qwen4exp_routed_wmma_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_routed_wmma_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.routed_wmma_ops COMMAND qwen4exp_routed_wmma_ops_test)
set_tests_properties(qwen4exp.routed_wmma_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_routed_wmma_ops_test)

add_executable(qwen4exp_routed_vec_ops_test routed_vec_ops_test.cpp)
target_include_directories(qwen4exp_routed_vec_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_routed_vec_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.routed_vec_ops COMMAND qwen4exp_routed_vec_ops_test)
set_tests_properties(qwen4exp.routed_vec_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_routed_vec_ops_test)

add_executable(qwen4exp_select_ops_test select_ops_test.cpp)
target_include_directories(qwen4exp_select_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_select_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.select_ops COMMAND qwen4exp_select_ops_test)
set_tests_properties(qwen4exp.select_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_select_ops_test)

add_executable(qwen4exp_snapshot_copy_test snapshot_copy_test.cpp)
target_include_directories(qwen4exp_snapshot_copy_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_snapshot_copy_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.snapshot_copy COMMAND qwen4exp_snapshot_copy_test)
set_tests_properties(qwen4exp.snapshot_copy PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_snapshot_copy_test)

add_executable(qwen4exp_verification_sampling_test verification_sampling_test.cpp)
target_include_directories(qwen4exp_verification_sampling_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_verification_sampling_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.verification_sampling COMMAND qwen4exp_verification_sampling_test)
set_tests_properties(qwen4exp.verification_sampling PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_verification_sampling_test)

add_executable(qwen4exp_wide_verification_test wide_verification_test.cpp)
target_include_directories(qwen4exp_wide_verification_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_wide_verification_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.wide_verification COMMAND qwen4exp_wide_verification_test)
set_tests_properties(qwen4exp.wide_verification PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_wide_verification_test)

add_executable(qwen4exp_dflash2_ops_test dflash2_ops_test.cpp)
target_include_directories(qwen4exp_dflash2_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen4exp_dflash2_ops_test PRIVATE qwen4exp_test_hip)
add_test(NAME qwen4exp.dflash2_ops COMMAND qwen4exp_dflash2_ops_test)
set_tests_properties(qwen4exp.dflash2_ops PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_dependencies(qwen4exp_tests qwen4exp_dflash2_ops_test)

# Reuse the synthetic model fixture, with short prompts around a reduced
# sparse budget. This exercises actual Executor capture/replay without GGUFs.
add_test(NAME qwen4exp.decode_graph
  COMMAND qwen4exp_wide_verification_test --decode-graph-only)
set_tests_properties(qwen4exp.decode_graph PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_test(NAME qwen4exp.decode_batch
  COMMAND qwen4exp_wide_verification_test --decode-batch-only)
set_tests_properties(qwen4exp.decode_batch PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_test(NAME qwen4exp.copy_read
  COMMAND qwen4exp_wide_verification_test --copy-read-only)
set_tests_properties(qwen4exp.copy_read PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
add_test(NAME qwen4exp.invalid_expert_routing
  COMMAND qwen4exp_wide_verification_test --invalid-router-only)
set_tests_properties(qwen4exp.invalid_expert_routing PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
# Expert rows with a down view (640, 512) and without: a Flash-Next TP=2 rank
# holds 320; 256 only checks another width.
foreach(rows 640 512 320 256)
  add_test(NAME qwen4exp.decode_expert_rows_${rows}
    COMMAND qwen4exp_wide_verification_test --expert-rows=${rows})
  set_tests_properties(qwen4exp.decode_expert_rows_${rows} PROPERTIES
    LABELS "qwen4exp;families;qwen;hip;gpu;rdna35;qwen4exp-kernels")
endforeach()
# The rope phase and RMS checks compare against the scalar CPU oracle.
target_link_libraries(qwen4exp_attention_ops_test PRIVATE
  gufo_qwen_qwen4exp_reference)


add_executable(qwen4exp_dense_gemm_bench EXCLUDE_FROM_ALL dense_gemm_bench.cpp)
target_link_libraries(qwen4exp_dense_gemm_bench PRIVATE qwen4exp_test_hip)

add_executable(qwen4exp_dflash2_gemv_bench EXCLUDE_FROM_ALL dflash2_gemv_bench.cpp)
target_link_libraries(qwen4exp_dflash2_gemv_bench PRIVATE qwen4exp_test_hip)

add_executable(qwen4exp_hc_mix_bench EXCLUDE_FROM_ALL hc_mix_bench.cpp)
target_link_libraries(qwen4exp_hc_mix_bench PRIVATE qwen4exp_test_hip)

add_executable(qwen4exp_gdn_bench EXCLUDE_FROM_ALL gdn_bench.cpp)
target_link_libraries(qwen4exp_gdn_bench PRIVATE qwen4exp_test_hip)

add_executable(qwen4exp_attn_bench EXCLUDE_FROM_ALL attn_bench.cpp)
target_link_libraries(qwen4exp_attn_bench PRIVATE qwen4exp_test_hip)

add_executable(qwen4exp_decode_attn_bench EXCLUDE_FROM_ALL decode_attn_bench.cpp)
target_link_libraries(qwen4exp_decode_attn_bench PRIVATE qwen4exp_test_hip)

add_executable(qwen4exp_routed_gemm_bench EXCLUDE_FROM_ALL routed_gemm_bench.cpp)
target_link_libraries(qwen4exp_routed_gemm_bench PRIVATE qwen4exp_test_hip)

add_executable(qwen4exp_moe_fused_bench EXCLUDE_FROM_ALL moe_fused_bench.cpp)
target_link_libraries(qwen4exp_moe_fused_bench PRIVATE qwen4exp_test_hip)

# gpu_probe under each model's name: logits against the F32 oracle, MTP audits
# and cost calibration, launched through the model's own Ops().

if (TARGET gufo_qwen38_flash_next_hip)
  add_executable(qwen38_flash_next_gpu_probe EXCLUDE_FROM_ALL gpu_probe.cpp mtp_audit.cpp)
  target_compile_definitions(qwen38_flash_next_gpu_probe PRIVATE
    "QWEN4EXP_PROBE_MODEL_OPS=\"src/models/qwen38_flash_next/kernels/rocm/model_ops.hpp\""
    "QWEN4EXP_PROBE_MODEL_TRAITS=\"src/models/qwen38_flash_next/traits.hpp\""
    "QWEN4EXP_PROBE_MODEL_NS=gufo::models::qwen38_flash_next")
  target_link_libraries(qwen38_flash_next_gpu_probe PRIVATE
    gufo_qwen_qwen4exp_reference gufo_qwen38_flash_next_hip qwen4exp_test_hip)
endif()

# Two ranks of Flash-Next over RDMA against one host (tp_probe.cpp). It
# pairs over the authenticated TP=2 link, which is Linux only.
if (TARGET gufo_qwen38_flash_next_hip AND NOT WIN32)
  add_executable(qwen38_flash_next_tp_probe EXCLUDE_FROM_ALL tp_probe.cpp)
  target_compile_definitions(qwen38_flash_next_tp_probe PRIVATE
    "QWEN4EXP_TEST_MODEL_OPS=\"src/models/qwen38_flash_next/kernels/rocm/model_ops.hpp\""
    "QWEN4EXP_TEST_MODEL_TRAITS=\"src/models/qwen38_flash_next/traits.hpp\""
    "QWEN4EXP_TEST_MODEL_NS=gufo::models::qwen38_flash_next")
  target_link_libraries(qwen38_flash_next_tp_probe PRIVATE
    gufo_qwen38_flash_next_hip qwen4exp_test_hip gufo_tp_control)
endif()

# CTest reads QWEN38_FLASH_NEXT_MODEL and QWEN38_FLASH_NEXT_MTP_MODEL, else
# the store's flash-next-q4 under GUFO_MODELS_DIR. It skips without either. _DFLASH_MODEL and _TEXT_LORA are optional.
if (TARGET gufo_qwen38_flash_next_hip)
  add_executable(qwen38_flash_next_text_lora_test
    text_lora_test.cpp mixed_steering_checks.cpp)
  target_compile_definitions(qwen38_flash_next_text_lora_test PRIVATE
    "QWEN4EXP_TEST_MODEL_OPS=\"src/models/qwen38_flash_next/kernels/rocm/model_ops.hpp\""
    "QWEN4EXP_TEST_MODEL_TRAITS=\"src/models/qwen38_flash_next/traits.hpp\""
    "QWEN4EXP_TEST_MODEL_NS=gufo::models::qwen38_flash_next"
    "QWEN4EXP_TEST_MODEL_ENV=\"QWEN38_FLASH_NEXT\""
    "QWEN4EXP_TEST_STORE_MODEL=\"flash-next-q4/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf\""
    "QWEN4EXP_TEST_STORE_MTP=\"flash-next-q4/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf\""
    "QWEN4EXP_TEST_STORE_DFLASH=\"flash-next-q4/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf\"")
  target_link_libraries(qwen38_flash_next_text_lora_test PRIVATE
    gufo_qwen_qwen4exp_reference gufo_qwen38_flash_next_hip qwen4exp_test_hip)
  add_test(NAME qwen38_flash_next.text_lora COMMAND qwen38_flash_next_text_lora_test)
  set_tests_properties(qwen38_flash_next.text_lora PROPERTIES
    LABELS "qwen38-flash-next;qwen4exp;hip;gpu;gfx1151;external-model;qwen38-flash-next-gpu-slow"
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 3600)
  # The announced memory need equals the bytes the load allocates.
  add_executable(qwen38_flash_next_memory_need_test memory_need_test.cpp)
  target_compile_definitions(qwen38_flash_next_memory_need_test PRIVATE
    "QWEN4EXP_TEST_MODEL_OPS=\"src/models/qwen38_flash_next/kernels/rocm/model_ops.hpp\""
    "QWEN4EXP_TEST_MODEL_TRAITS=\"src/models/qwen38_flash_next/traits.hpp\""
    "QWEN4EXP_TEST_MODEL_NS=gufo::models::qwen38_flash_next"
    "QWEN4EXP_TEST_MODEL_ENV=\"QWEN38_FLASH_NEXT\""
    "QWEN4EXP_TEST_STORE_MODEL=\"flash-next-q4/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf\""
    "QWEN4EXP_TEST_STORE_MTP=\"flash-next-q4/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf\""
    "QWEN4EXP_TEST_STORE_DFLASH=\"flash-next-q4/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf\"")
  target_link_libraries(qwen38_flash_next_memory_need_test PRIVATE
    gufo_qwen38_flash_next_hip qwen4exp_test_hip)
  add_test(NAME qwen38_flash_next.memory_need COMMAND qwen38_flash_next_memory_need_test)
  set_tests_properties(qwen38_flash_next.memory_need PROPERTIES
    LABELS "qwen38-flash-next;qwen4exp;hip;gpu;gfx1151;external-model"
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)
endif()

# CTest reads QWEN4_35B_A3B_MODEL and QWEN4_35B_A3B_MTP_MODEL, else the
# store's qwen4-35b-a3b-q4 under GUFO_MODELS_DIR. Set both
# to the first shard for the built-in MTP head. _DFLASH_MODEL (gufo-org's
# Q4_K_M drafter) and _TEXT_LORA are optional. Build the test by name.
if (TARGET gufo_qwen4_35b_a3b_hip)
  add_executable(qwen4_35b_a3b_text_lora_test
    text_lora_test.cpp mixed_steering_checks.cpp)
  target_compile_definitions(qwen4_35b_a3b_text_lora_test PRIVATE
    "QWEN4EXP_TEST_MODEL_OPS=\"src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp\""
    "QWEN4EXP_TEST_MODEL_TRAITS=\"src/models/qwen4_35b_a3b/traits.hpp\""
    "QWEN4EXP_TEST_MODEL_NS=gufo::models::qwen4_35b_a3b"
    "QWEN4EXP_TEST_MODEL_ENV=\"QWEN4_35B_A3B\""
    "QWEN4EXP_TEST_STORE_MODEL=\"qwen4-35b-a3b-q4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf\""
    "QWEN4EXP_TEST_STORE_MTP=\"qwen4-35b-a3b-q4/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf\""
    "QWEN4EXP_TEST_STORE_DFLASH=\"qwen4-35b-a3b-q4/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf\"")
  target_link_libraries(qwen4_35b_a3b_text_lora_test PRIVATE
    gufo_qwen_qwen4exp_reference gufo_qwen4_35b_a3b_hip qwen4exp_test_hip)
  add_test(NAME qwen4_35b_a3b.text_lora COMMAND qwen4_35b_a3b_text_lora_test)
  set_tests_properties(qwen4_35b_a3b.text_lora PROPERTIES
    LABELS "qwen4-35b-a3b;qwen4exp;hip;gpu;gfx1151;external-model"
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 3600)
  # The announced memory need equals the bytes the load allocates.
  add_executable(qwen4_35b_a3b_memory_need_test memory_need_test.cpp)
  target_compile_definitions(qwen4_35b_a3b_memory_need_test PRIVATE
    "QWEN4EXP_TEST_MODEL_OPS=\"src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp\""
    "QWEN4EXP_TEST_MODEL_TRAITS=\"src/models/qwen4_35b_a3b/traits.hpp\""
    "QWEN4EXP_TEST_MODEL_NS=gufo::models::qwen4_35b_a3b"
    "QWEN4EXP_TEST_MODEL_ENV=\"QWEN4_35B_A3B\""
    "QWEN4EXP_TEST_STORE_MODEL=\"qwen4-35b-a3b-q4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf\""
    "QWEN4EXP_TEST_STORE_MTP=\"qwen4-35b-a3b-q4/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf\""
    "QWEN4EXP_TEST_STORE_DFLASH=\"qwen4-35b-a3b-q4/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf\"")
  target_link_libraries(qwen4_35b_a3b_memory_need_test PRIVATE
    gufo_qwen4_35b_a3b_hip qwen4exp_test_hip)
  add_test(NAME qwen4_35b_a3b.memory_need COMMAND qwen4_35b_a3b_memory_need_test)
  set_tests_properties(qwen4_35b_a3b.memory_need PROPERTIES
    LABELS "qwen4-35b-a3b;qwen4exp;hip;gpu;gfx1151;external-model"
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)
endif()

if (TARGET gufo_qwen4_35b_a3b_hip)
  add_executable(qwen4_35b_a3b_gpu_probe EXCLUDE_FROM_ALL gpu_probe.cpp mtp_audit.cpp)
  target_compile_definitions(qwen4_35b_a3b_gpu_probe PRIVATE
    "QWEN4EXP_PROBE_MODEL_OPS=\"src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp\""
    "QWEN4EXP_PROBE_MODEL_TRAITS=\"src/models/qwen4_35b_a3b/traits.hpp\""
    "QWEN4EXP_PROBE_MODEL_NS=gufo::models::qwen4_35b_a3b")
  target_link_libraries(qwen4_35b_a3b_gpu_probe PRIVATE
    gufo_qwen_qwen4exp_reference gufo_qwen4_35b_a3b_hip qwen4exp_test_hip)
endif()
