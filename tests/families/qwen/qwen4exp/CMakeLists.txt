# Tests of the shared qwen4exp engine (src/families/qwen/qwen4exp_*), which
# Qwen3.8-Flash-Next and Qwen4-35B-A3B run. Small operator checks are the
# default and cover every known geometry where a kernel depends on it; the
# model probes are built explicitly, once per model, under the model's name.
# Tests that need a model's artifacts stay with the model
# (tests/models/qwen38_flash_next/).

add_custom_target(qwen4exp_tests)

function(add_qwen4exp_test name library labels)
  set(target qwen4exp_${name}_test)
  add_executable(${target} ${name}_test.cpp)
  target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(${target} PRIVATE ${library})
  add_test(NAME qwen4exp.${name} COMMAND ${target})
  set_tests_properties(qwen4exp.${name} PROPERTIES
    LABELS "qwen4exp;families;qwen;${labels}")
  add_dependencies(qwen4exp_tests ${target})
endfunction()

add_qwen4exp_test(runner_options gufo_qwen_qwen4exp_engine_host "cpu")
add_qwen4exp_test(continuation_layout gufo_qwen_qwen4exp_engine_host "cpu")
add_qwen4exp_test(ngram gufo_qwen_qwen4exp_model "cpu")
add_qwen4exp_test(dflash2_policy gufo_qwen_qwen4exp_engine_host "cpu")
add_qwen4exp_test(rope_scaling gufo_qwen_qwen4exp_engine_host "cpu")
# The HF-oracle/off-bit-identity checks link the scalar model oracle, so
# (like ngram) this stays out of cmake/Checks.cmake's hosted check-pr set.
add_qwen4exp_test(rope_scaling_oracle gufo_qwen_qwen4exp_reference "cpu")
add_qwen4exp_test(prompt_lookup gufo_core "cpu")

# The F32 oracle alone, under each model's name (reference_probe).
set_source_files_properties(reference_probe.cpp PROPERTIES COMPILE_OPTIONS "-O2")
foreach(model IN ITEMS qwen38_flash_next qwen4_35b_a3b)
  if (TARGET gufo_${model})
    add_executable(${model}_reference_probe EXCLUDE_FROM_ALL reference_probe.cpp)
    target_include_directories(${model}_reference_probe PRIVATE
      ${PROJECT_SOURCE_DIR})
    target_link_libraries(${model}_reference_probe PRIVATE
      gufo_qwen_qwen4exp_reference gufo::qwen_family)
  endif()
endforeach()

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
foreach(name IN ITEMS mtp_ops blaslt_ops hc_mix_ops hc_route_ops gdn_ops
    attention_ops moe_epilogue_ops moe_ids_ops projection_ops routed_wmma_ops
    select_ops snapshot_copy verification_sampling wide_verification
    dflash2_ops)
  add_qwen4exp_test(${name} qwen4exp_test_hip "hip;gpu;gfx1151")
endforeach()
# Reuse the synthetic model fixture, with short prompts around a reduced
# sparse budget. This exercises actual Executor capture/replay without GGUFs.
add_test(NAME qwen4exp.decode_graph
  COMMAND qwen4exp_wide_verification_test --decode-graph-only)
set_tests_properties(qwen4exp.decode_graph PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")
add_test(NAME qwen4exp.invalid_expert_routing
  COMMAND qwen4exp_wide_verification_test --invalid-router-only)
set_tests_properties(qwen4exp.invalid_expert_routing PROPERTIES
  LABELS "qwen4exp;families;qwen;hip;gpu;gfx1151")
# The rope phase and RMS checks compare against the scalar CPU oracle.
target_link_libraries(qwen4exp_attention_ops_test PRIVATE
  gufo_qwen_qwen4exp_reference)

foreach(bench IN ITEMS dense_gemm hc_mix attn decode_attn routed_gemm)
  add_executable(qwen4exp_${bench}_bench EXCLUDE_FROM_ALL ${bench}_bench.cpp)
  target_link_libraries(qwen4exp_${bench}_bench PRIVATE qwen4exp_test_hip)
endforeach()

# gpu_probe under each model's name: logits against the F32 oracle, MTP audits
# and cost calibration, launched through the model's own Ops().
foreach(model IN ITEMS qwen38_flash_next qwen4_35b_a3b)
  if (NOT TARGET gufo_${model}_hip)
    continue()
  endif()
  add_executable(${model}_gpu_probe EXCLUDE_FROM_ALL gpu_probe.cpp mtp_audit.cpp)
  target_compile_definitions(${model}_gpu_probe PRIVATE
    "QWEN4EXP_PROBE_MODEL_OPS=\"src/models/${model}/kernels/rocm/model_ops.hpp\""
    "QWEN4EXP_PROBE_MODEL_NS=gufo::models::${model}")
  target_link_libraries(${model}_gpu_probe PRIVATE
    gufo_qwen_qwen4exp_reference gufo_${model}_hip qwen4exp_test_hip)
endforeach()
