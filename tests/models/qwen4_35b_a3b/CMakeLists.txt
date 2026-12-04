# Qwen4-35B-A3B engine checks. Small operator checks are the default;
# the model probes (reference_probe, gpu_probe) are built explicitly.
add_custom_target(qwen4_35b_a3b_tests)

function(add_qwen4_35b_a3b_test name library labels)
  set(target qwen4_35b_a3b_${name}_test)
  add_executable(${target} ${name}_test.cpp)
  target_link_libraries(${target} PRIVATE ${library})
  add_test(NAME qwen4_35b_a3b.${name} COMMAND ${target})
  set_tests_properties(qwen4_35b_a3b.${name} PROPERTIES
    LABELS "qwen4_35b_a3b;${labels}")
  add_dependencies(qwen4_35b_a3b_tests ${target})
endfunction()

add_qwen4_35b_a3b_test(runner_options gufo_qwen4_35b_a3b "cpu")
add_qwen4_35b_a3b_test(continuation_layout gufo_qwen4_35b_a3b "cpu")
add_qwen4_35b_a3b_test(ngram gufo_qwen4_35b_a3b "cpu")
add_qwen4_35b_a3b_test(mtp_sampling gufo_core "cpu")
add_qwen4_35b_a3b_test(rope_scaling gufo_qwen4_35b_a3b "cpu")

add_executable(qwen4_35b_a3b_reference_probe EXCLUDE_FROM_ALL reference_probe.cpp)
target_link_libraries(qwen4_35b_a3b_reference_probe PRIVATE
  gufo_qwen_qwen4exp_reference gufo_qwen4_35b_a3b gufo::qwen_family)
set_source_files_properties(reference_probe.cpp PROPERTIES COMPILE_OPTIONS "-O2")

if (ENGINE_ENABLE_HIP)
  add_library(qwen4_35b_a3b_test_hip INTERFACE)
  target_link_libraries(qwen4_35b_a3b_test_hip INTERFACE
    gufo_qwen4_35b_a3b_hip gufo_qwen_qwen4exp_mmq hip::host)
  target_compile_definitions(qwen4_35b_a3b_test_hip INTERFACE ENGINE_ENABLE_HIP=1)
  foreach(name IN ITEMS mtp_ops blaslt_ops hc_mix_ops hc_route_ops gdn_ops
      attention_ops moe_epilogue_ops moe_ids_ops projection_ops routed_wmma_ops
      select_ops)
    add_qwen4_35b_a3b_test(${name} qwen4_35b_a3b_test_hip "hip;gpu;gfx1151")
  endforeach()
  # The rope phase and RMS checks compare against the scalar CPU oracle.
  target_link_libraries(qwen4_35b_a3b_attention_ops_test PRIVATE
    gufo_qwen_qwen4exp_reference gufo_qwen4_35b_a3b)

  add_executable(qwen4_35b_a3b_gpu_probe EXCLUDE_FROM_ALL gpu_probe.cpp
    mtp_audit.cpp)
  target_link_libraries(qwen4_35b_a3b_gpu_probe PRIVATE
    gufo_qwen_qwen4exp_reference gufo_qwen4_35b_a3b qwen4_35b_a3b_test_hip)
endif()
