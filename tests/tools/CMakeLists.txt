add_test(NAME kernel_resources_parser_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_resources_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(kernel_resources_parser_test PROPERTIES
  LABELS "cpu;kernels" TIMEOUT 30)

add_test(NAME device_code_check_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/device_code_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(device_code_check_test PROPERTIES
  LABELS "cpu;repository" TIMEOUT 30)

add_test(NAME check_extension_isolation_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/check_extension_isolation_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
# Language mixing, duplicate C++ file names and the file-size ratchet
# (tools/ci/source-layout.json).
add_test(NAME check_source_layout_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/check_source_layout_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(check_source_layout_test PROPERTIES
  LABELS "cpu;repository" TIMEOUT 60)
# Every library Gufo opens itself is in src/platform/os/runtime_libraries.json,
# and packages fail without it (tools/ci/runtime_bundle.py).
add_test(NAME check_runtime_libraries_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/check_runtime_libraries_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
add_test(NAME runtime_bundle_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime_bundle_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(check_runtime_libraries_test runtime_bundle_test PROPERTIES
  LABELS "cpu;repository" TIMEOUT 60)
# Review guide: risk ranking, include graph, mirrored tests and reviewed checks
# (tools/ci/review-risk.py, tools/ci/review-checks.json).
add_test(NAME review_risk_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/review_risk_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(review_risk_test PROPERTIES
  LABELS "cpu;repository" TIMEOUT 60)
# Its launchers are shell scripts; the bundle is built and run on Linux only.
if(NOT WIN32)
  add_test(NAME ctest_bundle_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/ctest_bundle_test.py
    WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
  set_tests_properties(ctest_bundle_test PROPERTIES
    LABELS "cpu;repository" TIMEOUT 60)
endif()
# Unit tests only: checks.yml and nix flake check run the script on the whole tree.
add_test(NAME check_devlab_rules_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/check_devlab_rules_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(check_devlab_rules_test PROPERTIES
  LABELS "cpu;repository" TIMEOUT 60)
add_test(NAME extension_isolation_report
  COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tools/ci/check-extension-isolation.py --mode report
    --json-report "${PROJECT_BINARY_DIR}/extension-isolation.json"
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
add_test(NAME extension_layer_rules_gate
  COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tools/ci/check-extension-isolation.py
    --inventory "${PROJECT_BINARY_DIR}/extension-isolation.json"
    --fail-on-layer-rules
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
add_test(NAME extension_family_graph_gate
  COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tools/ci/check-extension-isolation.py
    --inventory "${PROJECT_BINARY_DIR}/extension-isolation.json"
    --fail-on-family-graph
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
add_test(NAME extension_target_ownership_gate
  COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tools/ci/check-extension-isolation.py
    --inventory "${PROJECT_BINARY_DIR}/extension-isolation.json"
    --fail-on-target-ownership
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
# CTest refreshes the snapshot once per invocation, including when a single
# gate is selected with -R. Gates keep separate names and failure output.
set_tests_properties(extension_isolation_report PROPERTIES
  FIXTURES_SETUP gufo_extension_inventory)
set_tests_properties(extension_layer_rules_gate
  extension_family_graph_gate extension_target_ownership_gate PROPERTIES
  FIXTURES_REQUIRED gufo_extension_inventory)
set_tests_properties(check_extension_isolation_test PROPERTIES
  LABELS "cpu;repository" TIMEOUT 180)
# The report scans the whole tree: 6 s on Linux, 15-30 s on Windows runners
# running four tests at once. The gates only read its inventory.
set_tests_properties(extension_isolation_report PROPERTIES
  LABELS "cpu;repository" TIMEOUT 120)
set_tests_properties(extension_layer_rules_gate
  extension_family_graph_gate extension_target_ownership_gate
  PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

add_test(NAME check_docs_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/check_docs_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(check_docs_test PROPERTIES LABELS "cpu;docs" TIMEOUT 30)

add_test(NAME benchmarks_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(benchmarks_test PROPERTIES LABELS "cpu;docs" TIMEOUT 120)

add_test(NAME check_pr_title_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/check_pr_title_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(check_pr_title_test PROPERTIES LABELS "cpu;docs" TIMEOUT 30)

# Benchmark freshness gate of perf pull requests (tools/ci/check-benchmarks-fresh.py).
add_test(NAME check_benchmarks_fresh_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/check_benchmarks_fresh_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(check_benchmarks_fresh_test PROPERTIES
  LABELS "cpu;repository" TIMEOUT 120)

add_test(NAME cache_growth_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/cache_growth_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(cache_growth_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

add_test(NAME next_release_version_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/next_release_version_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(next_release_version_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

add_test(NAME release_text_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/release_text_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(release_text_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

add_test(NAME hip_ccache_device_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/hip_ccache_device_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(hip_ccache_device_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

add_test(NAME prune_caches_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/prune_caches_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(prune_caches_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

add_test(NAME main_caches_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/main_caches_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(main_caches_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

add_test(NAME loom_libdrm_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/loom_libdrm_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(loom_libdrm_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

add_test(NAME check_release_build_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/check_release_build_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(check_release_build_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

add_test(NAME loom_upstream_export_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/loom_upstream_export_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(loom_upstream_export_test PROPERTIES LABELS "cpu;repository" TIMEOUT 60)

add_test(NAME sanitizer_summary_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/sanitizer_summary_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(sanitizer_summary_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

add_test(NAME extension_distribution_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/extension_distribution_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(extension_distribution_test PROPERTIES LABELS "cpu;repository;extensions" TIMEOUT 30)

add_test(NAME generate_infrastructure_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/generate_infrastructure_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(generate_infrastructure_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

# It reads the gufo binary, which Windows does not build yet.
if(ENGINE_ENABLE_HIP AND TARGET gufo)
  # A compiler update can make a kernel spill with no source change. Clang 23
  # increased the scratch of the Q8 prefill GEMM from 0 to 480 bytes. This
  # test fails if a kernel uses more scratch than the baseline allows. It
  # reads the code objects in the binary and does not use a GPU.
  get_filename_component(GUFO_HIP_BIN_DIR ${CMAKE_HIP_COMPILER} DIRECTORY)
  add_test(NAME kernel_resources_test
    COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tools/ci/check-kernel-resources.py
      $<TARGET_FILE:gufo>
      --baseline ${PROJECT_SOURCE_DIR}/tools/ci/kernel-resources.json
      --bundler ${GUFO_HIP_BIN_DIR}/clang-offload-bundler
    WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
  set_tests_properties(kernel_resources_test PROPERTIES
    LABELS "hip;kernels" TIMEOUT 120)
endif()

add_test(NAME h3_profile_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/h3_profile_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(h3_profile_test PROPERTIES
  LABELS "cpu;profiling;video;minimax-h3;quality;h3-qualification")

add_test(NAME h3_preset_quality_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/h3_preset_quality_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(h3_preset_quality_test PROPERTIES
  LABELS "cpu;tools;models;minimax-h3;quality;video;audio;h3-qualification")

add_test(NAME h3_rng_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/h3_rng_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(h3_rng_test PROPERTIES
  LABELS "cpu;tools;models;minimax-h3;quality;h3-qualification")

add_test(NAME h3_latent_quality_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/h3_latent_quality_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(h3_latent_quality_test PROPERTIES
  LABELS "cpu;tools;models;minimax-h3;quality;h3-qualification")

add_test(NAME h3_cache_control_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/h3_cache_control_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(h3_cache_control_test PROPERTIES
  LABELS "cpu;tools;models;minimax-h3;profiling;h3-qualification")

add_test(NAME h3_profile_report_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/h3_profile_report_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(h3_profile_report_test PROPERTIES
  LABELS "cpu;tools;models;minimax-h3;profiling;h3-qualification")

add_test(NAME serving_bench_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/serving_bench_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(serving_bench_test PROPERTIES
  LABELS "cpu;tools;server;benchmarks;statistics;json")

add_test(NAME serving_bench_null_usage_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/serving_bench_null_usage_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(serving_bench_null_usage_test PROPERTIES
  LABELS "cpu;tools;server;benchmarks;statistics;json")

add_test(NAME interface_bench_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/interface_bench_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(interface_bench_test PROPERTIES
  LABELS "cpu;tools;server;benchmarks;statistics;json")

add_test(NAME interface_bench_overhead_retry_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/interface_bench_overhead_retry_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(interface_bench_overhead_retry_test PROPERTIES
  LABELS "cpu;tools;server;benchmarks;statistics;json")

add_test(NAME mixed_bench_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/mixed_bench_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(mixed_bench_test PROPERTIES
  LABELS "cpu;tools;server;benchmarks")

add_test(NAME speculative_corpus_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/speculative_corpus_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(speculative_corpus_test PROPERTIES
  LABELS "cpu;tools;benchmarks;speculative;qwen")

add_test(NAME prof_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/prof_test.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(prof_test PROPERTIES
  LABELS "cpu;tools;profiling")

add_test(NAME eval_http_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_eval_http.py
    --gufo $<TARGET_FILE:gufo>
    --data ${PROJECT_SOURCE_DIR}/tests/fixtures/eval/antirez-ds4.json
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(eval_http_test PROPERTIES
  LABELS "cpu;quality;eval;http;cli;server")
