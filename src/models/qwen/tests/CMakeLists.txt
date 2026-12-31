# Qwen3.8-27B (qwen extension) tests. They link host libraries, so the root
# CMakeLists adds this directory and qwen27b/ when the extension is selected.

function(add_qwen_cpu_test target source labels)
  add_executable(${target} ${PROJECT_SOURCE_DIR}/${source})
  target_link_libraries(${target} PRIVATE gufo_core
    ${GUFO_QWEN_LIBRARIES})
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES LABELS "${labels}")
endfunction()

# Qwen tests mirror the family libraries under src/families/qwen and the Qwen
# 27B model in src/models/qwen, so focused module, policy, and runtime changes
# have an obvious validation target while preserving CTest names. Shared code
# changes and model changes are covered from here, so the helpers link the
# whole Qwen set (src/models/qwen/CMakeLists.txt defines GUFO_QWEN_LIBRARIES).
add_qwen_cpu_test(qwen_vision_cache_test
  src/models/qwen/tests/vision_cache_test.cpp
  "cpu;vision;qwen;correctness")
add_qwen_cpu_test(qwen_tokenizer_test
  src/models/qwen/tests/tokenization/tokenizer_test.cpp
  "cpu;tokenization;qwen")
target_compile_definitions(qwen_tokenizer_test PRIVATE
  GUFO_QWEN3_SPLIT_GOLDENS="${PROJECT_SOURCE_DIR}/tests/fixtures/tokenization/qwen3_split_goldens.json")
add_test(NAME qwen_tokenizer_model_test
  COMMAND qwen_tokenizer_test --external-model)
set_tests_properties(qwen_tokenizer_model_test PROPERTIES
  LABELS "cpu;tokenization;qwen;external-model" SKIP_RETURN_CODE 77)
add_qwen_cpu_test(qwen_chat_template_test
  src/models/qwen/tests/tokenization/chat_template_test.cpp
  "cpu;tokenization;chat-template")
target_compile_definitions(qwen_chat_template_test PRIVATE
  GUFO_QWEN38_CHAT_TEMPLATE_REFERENCE="${PROJECT_SOURCE_DIR}/src/families/qwen/text/reference/chat_template.jinja"
  GUFO_QWEN38_GENERATION_CHAT_TEMPLATE_REFERENCE="${PROJECT_SOURCE_DIR}/src/families/qwen/text/reference/chat_template-37561816.jinja"
  GUFO_CHAT_TEMPLATE_HF_GOLDENS="${PROJECT_SOURCE_DIR}/tests/fixtures/chat_template_hf_goldens.json")

add_qwen_cpu_test(qwen_cpu_oracles_test
  src/models/qwen/tests/cpu/oracles_test.cpp
  "cpu;models;qwen;oracles")
add_qwen_cpu_test(qwen_forward_test
  src/models/qwen/tests/cpu/forward_test.cpp
  "cpu;models;qwen;forward;reference")
add_qwen_cpu_test(qwen_generator_test
  src/models/qwen/tests/cpu/generator_test.cpp
  "cpu;models;qwen;generator")
add_qwen_cpu_test(qwen_ssm_test
  src/models/qwen/tests/cpu/ssm_test.cpp
  "cpu;models;qwen;ssm;reference")
add_qwen_cpu_test(qwen_oracle_test
  src/models/qwen/tests/cpu/model_oracle_test.cpp
  "cpu;models;qwen;oracles")

add_qwen_cpu_test(qwen_l1_norm_module_test
  src/models/qwen/tests/modules/norm_test.cpp
  "cpu;models;qwen;module;norm")
add_qwen_cpu_test(qwen_l1_ffn_module_test
  src/models/qwen/tests/modules/ffn_test.cpp
  "cpu;models;qwen;module;ffn")
add_qwen_cpu_test(qwen_l1_ssm_module_test
  src/models/qwen/tests/modules/ssm_test.cpp
  "cpu;models;qwen;module;ssm")

# These four report candidate logits through the shared comparison support
# (src/families/qwen/logit_compare) via tests/support/test_common.hpp.
target_link_libraries(qwen_oracle_test PRIVATE gufo_compare)
target_link_libraries(qwen_l1_norm_module_test PRIVATE gufo_compare)
target_link_libraries(qwen_l1_ffn_module_test PRIVATE gufo_compare)
target_link_libraries(qwen_l1_ssm_module_test PRIVATE gufo_compare)

add_qwen_cpu_test(qwen_fusion_route_test
  src/models/qwen/tests/hip/execution_policy_test.cpp
  "cpu;models;qwen;policy;fusion")
target_link_libraries(qwen_fusion_route_test PRIVATE gufo_mem)
add_qwen_cpu_test(qwen_attention_policy_test
  src/models/qwen/tests/hip/attention_policy_test.cpp
  "cpu;models;qwen;attention;dispatch")
add_qwen_cpu_test(qwen_gemm_route_test
  src/models/qwen/tests/gemm_route_test.cpp
  "cpu;models;qwen;gemm;dispatch")

if (ENGINE_ENABLE_HIP)
  function(add_qwen_hip_test target source labels)
    add_executable(${target} ${PROJECT_SOURCE_DIR}/${source})
    target_link_libraries(${target} PRIVATE
      gufo_core ${GUFO_QWEN_LIBRARIES} gufo_qwen_kernels gufo_qwen_vision
      hip::host roc::hipblas roc::rocblas)
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES
      LABELS "${labels}"
      SKIP_RETURN_CODE 77)
  endfunction()

  add_qwen_hip_test(qwen_hip_device_gate_test
    src/models/qwen/tests/hip/device_gate_test.cpp
    "hip;qwen;test-support;device-gate;qwen27b-gpu")
  add_qwen_hip_test(qwen_prompt_hidden_buffer_test
    src/models/qwen/tests/hip/prompt_hidden_buffer_test.cpp
    "hip;gpu;qwen;qwen27b-gpu")
  # TextModelRunner::EncodeHiddenStates on GUFO_QWEN_HIDDEN_MODEL, optionally
  # against tools/qwen27b/hidden_state_reference.py output.
  add_qwen_hip_test(qwen_text_hidden_states_test
    src/models/qwen/tests/hip/text_hidden_states_test.cpp
    "hip;gpu;qwen;external-model;qwen27b-gpu")

  add_qwen_hip_test(qwen_gpu_ops_test
    src/models/qwen/tests/hip/basic/blas_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;basic;blas")
  add_qwen_hip_test(qwen_elementwise_ops_test
    src/models/qwen/tests/hip/basic/elementwise_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;basic;elementwise")

  add_qwen_hip_test(qwen_attention_decode_ops_test
    src/models/qwen/tests/hip/attention/backend_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;decode;backend")
  add_qwen_hip_test(qwen_reduction_barrier_ops_test
    src/models/qwen/tests/hip/reduction_barrier_ops_test.hip
    "hip;gpu;kernels;qwen;attention;sampling;qwen27b-gpu")
  add_qwen_hip_test(qwen_attention_long_context_ops_test
    src/models/qwen/tests/hip/attention/long_context_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;decode;long-context")
  add_qwen_hip_test(qwen_attention_kv_storage_ops_test
    src/models/qwen/tests/hip/attention/kv_storage_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;decode;long-context;snapshot;opt-c0133-fp16-kv")
  add_qwen_hip_test(qwen_attention_fusion_ops_test
    src/models/qwen/tests/hip/attention/qk_rope_kv_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;fusion;opt-c010-qk-rope-kv")
  add_qwen_hip_test(qwen_attention_wmma_decode_ops_test
    src/models/qwen/tests/hip/attention/wmma_decode_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;decode")
  add_qwen_hip_test(qwen_attention_wmma_prefill_ops_test
    src/models/qwen/tests/hip/attention/wmma_prefill_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;prefill;opt-c177-attn-wmma")
  add_qwen_hip_test(qwen_attention_projection_ops_test
    src/models/qwen/tests/hip/attention/projection_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;ssm;projection")
  add_qwen_hip_test(qwen_attention_component_ops_test
    src/models/qwen/tests/hip/attention/component_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;component")
  add_qwen_hip_test(qwen_attention_bf16_context_ops_test
    src/models/qwen/tests/hip/attention/bf16_context_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;bf16;context")

  add_qwen_hip_test(qwen_ssm_ops_test
    src/models/qwen/tests/hip/ssm_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;ssm;opt-c0138-bf16-recurrent")

  add_qwen_hip_test(qwen_graph_ops_test
    src/models/qwen/tests/hip/graph_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;graph")
  add_qwen_hip_test(qwen_quant_gemv_ops_test
    src/models/qwen/tests/hip/quant/q8_gemv_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;quant;gemv;q8;opt-c162-q8k-model;opt-c206-q8-small-batch")
  add_qwen_hip_test(qwen_prefill_quant_gemm_ops_test
    src/models/qwen/tests/hip/quant/prefill_quant_gemm_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;quant;gemm;prefill;q8;opt-c163-blocked-w8a8;opt-c192-swiglu-epilogue")
  add_qwen_hip_test(qwen_q4kxl_quant_ops_test
    src/models/qwen/tests/hip/quant/q4kxl_quant_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;quant;gemv;gemm;k-quant;iquant;opt-q4kxl")
  add_qwen_hip_test(qwen_kquant_gemv_ops_test
    src/models/qwen/tests/hip/quant/kquant_gemv_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;quant;gemv;k-quant")
  add_qwen_hip_test(qwen_dequant_ops_test
    src/models/qwen/tests/hip/dequant_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;quant;dequant;opt-c162-q8k-model")
  add_qwen_hip_test(qwen_module_ops_test
    src/models/qwen/tests/hip/module_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;module")
  add_qwen_hip_test(qwen_l2_gpu_integration_test
    src/models/qwen/tests/hip/integration_test.cpp
    "hip;gpu;kernels;qwen;module;l2;qwen27b-gpu")
  add_qwen_hip_test(qwen_upper_stale_parity_test
    src/models/qwen/tests/qwen_upper_stale_parity_test.cpp
    "hip;gpu;kernels;qwen;prefill")
endif()

gufo_add_test(exact_token_test
  SOURCES exact_token_test.cpp
  LIBS gufo_core ${GUFO_QWEN_LIBRARIES}
  LABELS cpu quality tokens)

# Every load-time buffer is counted by the announced memory need.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME qwen_uncounted_allocations_test
  COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py
    ${CMAKE_CURRENT_LIST_DIR}/uncounted_allocations.json)
set_tests_properties(qwen_uncounted_allocations_test PROPERTIES
  LABELS "cpu;repository;qwen" TIMEOUT 30)
