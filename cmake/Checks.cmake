# Hosted CPU regression suite. Other tests remain available through CTest and
# explicit targets; adding a model oracle must not make every PR expensive.
set(gufo_pr_targets
  cache_adapter_test
  cache_adapter_lifecycle_test
  cache_transfer_pool_test
  cache_ledger_test
  cache_device_arch_test
  cache_checkpoint_test
  cache_prefix_index_test
  cache_slot_test
  cache_idle_spill_test
  cache_disk_test
  cache_disk_manifest_test
  cache_disk_publication_test
  cache_streaming_test
  cache_tiered_test
  cache_retention_test
  cache_checkpoint_events_test
  tp_peer_store_test tp_control_test tp_executor_test tp_serve_options_test
  sched_policy_test
  extension_runtime_test extension_role_test
  transcribe_cli_test json_test json_parse_test json_write_test json_constraint_test json_schema_test icu_data_test gguf_reader_test gguf_header_test text_lora_test steering_test safetensors_header_test qwen_config_test qwen_draft_vocab_test
  qwen4exp_continuation_layout_test qwen4exp_dflash2_metadata_test
  qwen4exp_dflash2_policy_test qwen4exp_image_context_test
  qwen4exp_rope_scaling_test qwen4exp_runner_options_test qwen4exp_script_extension_test
  qwen4exp_weight_source_test qwen4exp_mtp_format_reject_test qwen4exp_tp_partition_test
  distributed_rdma_cable_test distributed_rdma_gid_test
  distributed_tp_exchange_protocol_test qwen4exp_ngram_test
  gguf_identity_test sha256_test
  png_test jpeg_decode_test wav_decode_test audio_decode_test base64_test websocket_frame_test
  http_request_test multipart_test chat_request_test embedding_request_test speech_request_test image_request_test
  heap_placement_test
  admission_memory_test
  arch_product_test
  platform_publish_test platform_prefault_test platform_mapped_file_test
  platform_fs_test platform_executable_path_test platform_cpu_topology_test
  platform_library_test
  platform_storage_medium_test
  platform_rdma_test platform_rdma_abi_test platform_rdma_events_test npu_test npu_host_ops_test
  logit_sampler_test ggml_dequant_test
  generation_parse_test logprobs_test sampling_test sampling_parity_test image_api_test sdapi_test
  openai_chat_test http_server_test http_server_signals_test trace_test
  cache_events_api_test
  audio_websocket_test audio_asr_result_test audio_buffer_test
  text_generation_scheduler_test layered_prefill_conformance_test
  component_text_cache_test text_model_runner_test
  bench_cli_test prompt_cli_test text_cli_dispatch_test
  http_client_parity model_download_driver
  extension_diagnostics_test rerank_api_test media_api_test
  # BEGIN GENERATED MODEL PR TARGETS
  deepseek41flash_chat_template_test deepseek41flash_text_contract_test deepseek41flash_tp_dspark_test
  deepseek41flash_tp_plan_test embedding_gemma2_batch_scheduler_test embedding_gemma2_config_test
  embedding_gemma2_embeddings_api_test embedding_gemma2_image_processor_test
  embedding_gemma2_video_processor_test inkling2_policy_test inkling2_probe_test
  inkling2_text_test loom_package_test loom_runner_logits_test minimax_h3_runtime_test
  minimax_h3_sampling_test nemochonk_nano_probe_test nemochonk_nano_text_test
  qwen27b_continuation_identity_test qwen27b_continuation_layout_test qwen27b_prefill_groups_test
  qwen38_flash_next_config_test qwen38_flash_next_continuation_identity_test
  qwen38_flash_next_mtp_sampling_test qwen38_flash_next_probe_test qwen3_asr_audio_api_test
  qwen3_asr_config_test qwen3_asr_decode_test qwen3_asr_live_text_test qwen3_reranker_probe_test
  qwen3_reranker_prompt_test qwen3_tts_audio_api_test qwen3_tts_config_test
  qwen3_tts_predictor_cpu_test qwen3_tts_prefix_cache_test qwen4_35b_a3b_probe_test
  qwen_chat_template_test qwen_image_21_lora_test qwen_image_21_test qwen_image_21_weights_test
  qwen_tokenizer_test video_api_test video_jobs_reference_test video_request_test
  yue2_cpu_test
  # END GENERATED MODEL PR TARGETS
)
set(gufo_pr_tests ${gufo_pr_targets})
list(REMOVE_ITEM gufo_pr_tests text_cli_dispatch_test http_client_parity model_download_driver)
list(APPEND gufo_pr_tests http_client_parity_test http_client_golden_test)
list(APPEND gufo_pr_tests text_cli_dispatch_prompt text_cli_dispatch_chat text_cli_dispatch_bench)
# One test per generation parse corpus file.
list(REMOVE_ITEM gufo_pr_tests generation_parse_test)
list(APPEND gufo_pr_tests "generation_parse_.*_test")
if(NOT WIN32)
  list(APPEND gufo_pr_tests platform_library_relocated_test extension_schema_test
    platform_rdma_events_old_test)
endif()
# The qwen4exp family tests are named qwen4exp.<name> in CTest.
list(REMOVE_ITEM gufo_pr_tests
  qwen4exp_continuation_layout_test qwen4exp_dflash2_metadata_test
  qwen4exp_dflash2_policy_test
  qwen4exp_image_context_test
  qwen4exp_rope_scaling_test qwen4exp_runner_options_test
  qwen4exp_script_extension_test qwen4exp_weight_source_test
  qwen4exp_mtp_format_reject_test
  qwen4exp_tp_partition_test qwen4exp_ngram_test)
list(APPEND gufo_pr_tests
  "qwen4exp\.continuation_layout" "qwen4exp\.dflash2_metadata"
  "qwen4exp\.dflash2_policy"
  "qwen4exp\.image_context"
  "qwen4exp\.rope_scaling" "qwen4exp\.runner_options"
  "qwen4exp\.script_extension" "qwen4exp\.weight_source"
  "qwen4exp\.mtp_format_reject"
  "qwen4exp\.tp_partition" "qwen4exp\.ngram")
# BEGIN GENERATED MODEL CTEST OVERRIDES
list(REMOVE_ITEM gufo_pr_tests
  deepseek41flash_chat_template_test deepseek41flash_text_contract_test deepseek41flash_tp_dspark_test
  deepseek41flash_tp_plan_test inkling2_policy_test inkling2_probe_test inkling2_text_test
  nemochonk_nano_probe_test nemochonk_nano_text_test qwen38_flash_next_config_test
  qwen38_flash_next_mtp_sampling_test qwen38_flash_next_probe_test qwen3_reranker_probe_test
  qwen3_reranker_prompt_test qwen4_35b_a3b_probe_test)
list(APPEND gufo_pr_tests
  "deepseek41flash\.chat_template" "deepseek41flash\.text_contract" "deepseek41flash\.tp_dspark"
  "deepseek41flash\.tp_plan" "inkling2\.policy" "inkling2\.probe" "inkling2\.text"
  "nemochonk_nano\.probe" "nemochonk_nano\.text" "qwen38_flash_next\.config"
  "qwen38_flash_next\.mtp_sampling" "qwen38_flash_next\.probe" "qwen3_reranker\.probe"
  "qwen3_reranker\.prompt" "qwen4_35b_a3b\.probe")
# END GENERATED MODEL CTEST OVERRIDES
list(APPEND gufo_pr_tests
  gufo_version gufo_help serve_cli_test cli_parity_test eval_http_test functional_runner_test
  cache_workloads_test cache_disk_faults_test cache_tiered_oracle_test
  cache_boundary_test sched_boundary_test
  npu_decoder_plan_test npu_prefill_plan_test kernel_resources_parser_test check_docs_test benchmarks_test check_pr_title_test
  check_benchmarks_fresh_test
  cache_growth_test prune_caches_test hip_ccache_device_test
  generate_infrastructure_test extension_distribution_test
  check_extension_isolation_test check_source_layout_test review_risk_test
  check_runtime_libraries_test runtime_bundle_test
  extension_isolation_report
  extension_layer_rules_gate
  extension_family_graph_gate extension_metadata_test
  check_target_graph_test extension_link_graph_gate extension_sdk_layout_test
  "extension_discovery\\.[a-z0-9_]+" extension_api_policy_test extension_api_surface
  extension_cli_provenance_test extension_module_cli_test
  extension_model_cli_test extension_model_locks_test)
if (WIN32)
  # Linux-only hosted suites: RLIMIT_FSIZE and fork()-based tests, the
  # dup2/mmap/socket fixture tests, the permission-fault disk-store cases,
  # the cache tests that fork or wrap libc symbols, and the 1,250-chunk
  # per-file fsync stress in component_text_cache_test, and the CLI parity
  # goldens, which are recorded on Linux, and the video job comparison, which
  # makes symlinks and read-only directories.
  set(gufo_pr_linux_only
    gguf_reader_test gguf_identity_test platform_publish_test
    trace_test http_server_signals_test
    http_server_test cache_events_api_test audio_websocket_test
    component_text_cache_test cache_disk_faults_test
    cache_boundary_test sched_boundary_test cache_adapter_test cache_slot_test
    cache_disk_test
    cache_streaming_test cache_tiered_test cache_tiered_oracle_test
    cache_disk_publication_test cli_parity_test
    video_jobs_reference_test
    tp_peer_store_test tp_control_test tp_executor_test tp_serve_options_test
    platform_rdma_abi_test platform_rdma_events_test
    platform_rdma_events_old_test)
  list(REMOVE_ITEM gufo_pr_targets ${gufo_pr_linux_only})
  list(REMOVE_ITEM gufo_pr_tests ${gufo_pr_linux_only})
endif()

# Model tests, and shared tests that use a model's code, exist only for the
# extensions GUFO_EXTENSIONS selects; check-pr builds and runs what exists.
# Platform-only targets are removed above, so any other gap is a stale name.
set(gufo_pr_missing_targets)
foreach(target IN LISTS gufo_pr_targets)
  if(NOT TARGET ${target})
    list(APPEND gufo_pr_missing_targets ${target})
  endif()
endforeach()
if(gufo_pr_missing_targets)
  # With every extension selected, a missing target is a stale name.
  get_property(gufo_pr_excluded_extensions GLOBAL PROPERTY GUFO_EXCLUDED_EXTENSIONS)
  if(NOT gufo_pr_excluded_extensions)
    message(FATAL_ERROR "check-pr: no target named ${gufo_pr_missing_targets}")
  endif()
  list(REMOVE_ITEM gufo_pr_targets ${gufo_pr_missing_targets})
endif()

# Keep hosted tests within the runner's CPU budget. Nested compilation tests
# consume two slots each; ordinary contracts can fill the remaining slots.
include(ProcessorCount)
ProcessorCount(gufo_pr_jobs)
if(gufo_pr_jobs LESS 1)
  set(gufo_pr_jobs 1)
elseif(gufo_pr_jobs GREATER 4)
  set(gufo_pr_jobs 4)
endif()

list(JOIN gufo_pr_tests "|" gufo_pr_pattern)
add_custom_target(check-pr
  COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure --no-tests=error
    --parallel ${gufo_pr_jobs} --timeout 180 -R "^(${gufo_pr_pattern})$"
  DEPENDS gufo ${gufo_pr_targets}
    $<$<NOT:$<BOOL:${WIN32}>>:cache_disk_faults>
  USES_TERMINAL VERBATIM)
