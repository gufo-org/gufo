gufo_add_test(logprobs_test
  SOURCES logprobs_test.cpp
  LIBS gufo_http
  LABELS cpu server api openai)

# Expected results of the generation parser over the corpus in
# tests/fixtures/generation_parse, with the real Qwen scanner and tool
# grammar.
add_executable(generation_parse_test generation_parse_test.cpp)
target_include_directories(generation_parse_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(generation_parse_test PRIVATE gufo_core gufo_http
  ${GUFO_QWEN_FAMILY_LIBRARIES})
# One test per corpus file, so a parallel ctest spreads them.
file(GLOB generation_parse_corpus CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/tests/fixtures/generation_parse/*.json)
foreach(corpus IN LISTS generation_parse_corpus)
  get_filename_component(corpus_name "${corpus}" NAME_WE)
  string(REPLACE "-" "_" corpus_name "${corpus_name}")
  add_test(NAME generation_parse_${corpus_name}_test
    COMMAND generation_parse_test "${corpus}"
    WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
  set_tests_properties(generation_parse_${corpus_name}_test PROPERTIES
    LABELS "cpu;server;api;openai;streaming;tools")
endforeach()
add_test(NAME generation_parse_unenforced_test
  COMMAND generation_parse_test --unenforced)
set_tests_properties(generation_parse_unenforced_test PROPERTIES
  LABELS "cpu;server;api;openai;streaming;tools")

# The Rust chat request decoder through its C++ caller; no sockets.
gufo_add_test(chat_request_test
  SOURCES chat_request_test.cpp
  LIBS gufo_http
  LABELS cpu server api openai correctness)

# What the text endpoints read from sampling options, logprobs and stop
# sequences, over loopback HTTP with a fake backend.
gufo_add_test(sampling_request_golden_test
  SOURCES sampling_request_golden_test.cpp
  LIBS gufo_http
  LABELS cpu server api openai correctness
  TIMEOUT 60)
target_compile_definitions(sampling_request_golden_test PRIVATE
  GUFO_SAMPLING_REQUESTS="${CMAKE_CURRENT_SOURCE_DIR}/sampling_requests.golden")

# Windows flushes each payload file on its own (no syncfs) and its file opens
# cost milliseconds: with a 14 ms flush and a 3 ms open the suite takes about
# 230 s, against 8 s on Linux, most of it in four long-prompt cases (grid,
# shared stable target, unjoined write, retokenized answer).
set(component_text_cache_timeout)
if(WIN32)
  set(component_text_cache_timeout TIMEOUT 600)
endif()
gufo_add_test(component_text_cache_test
  SOURCES component_text_cache_test.cpp
    component_text_cache_assignment_test.cpp
    component_text_cache_frontier_test.cpp
    component_text_cache_disk_test.cpp
    component_text_cache_budget_test.cpp
    component_text_cache_prompt_test.cpp
    component_text_cache_writes_test.cpp
    component_text_cache_demotion_test.cpp
  LIBS gufo_cache_fake gufo_serving
  LABELS cpu server cache state lifecycle
  ${component_text_cache_timeout}
  DISCOVER)

gufo_add_test(text_model_runner_test
  SOURCES text_model_runner_test.cpp
  LIBS gufo_cache_fake gufo_serving ${GUFO_QWEN_FAMILY_LIBRARIES}
  LABELS cpu server runner cache state lifecycle)

gufo_add_test(layered_prefill_conformance_test
  SOURCES layered_prefill_conformance_test.cpp
  LIBS gufo_cache_fake gufo_test_support
  LABELS cpu server scheduler runner
  TIMEOUT 30)

gufo_add_test(text_generation_scheduler_test
  SOURCES text_generation_scheduler_test.cpp
    text_generation_scheduler_batch_test.cpp
    text_generation_scheduler_prefill_test.cpp
    text_generation_scheduler_adapter_test.cpp
    text_generation_scheduler_admission_test.cpp
    text_generation_scheduler_output_test.cpp
    text_generation_scheduler_state_test.cpp
  LIBS gufo_cache_fake gufo_http gufo_llm_cli gufo_serving
  LABELS cpu server scheduler queue state lifecycle cancellation
  DISCOVER)

# Whole requests: the HTTP routes, InferenceBackend and the scheduler around a
# scripted runner.
gufo_add_test(inference_backend_test
  SOURCES inference_backend_test.cpp
    inference_backend_cancel_test.cpp
    inference_backend_errors_test.cpp
    inference_backend_lifecycle_test.cpp
    inference_backend_log_test.cpp
    inference_backend_raise_test.cpp
    inference_backend_reply_test.cpp
  LIBS gufo_cache_fake gufo_http gufo_llm_cli gufo_serving
  LABELS cpu server scheduler lifecycle cancellation
  TIMEOUT 60
  DISCOVER)
target_compile_definitions(inference_backend_test PRIVATE
  GUFO_TEXT_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}")

# Defines steady_clock::now() and pthread_cond_clockwait() of its own, so it
# is an executable of its own and runs with libstdc++ only.
if(NOT WIN32)
  gufo_add_test(text_generation_scheduler_scenario_test
    SOURCES text_generation_scheduler_scenario_test.cpp
    LIBS gufo_cache_fake gufo_http gufo_llm_cli gufo_serving
    LABELS cpu server scheduler queue state lifecycle cancellation
    TIMEOUT 30)
  target_compile_definitions(text_generation_scheduler_scenario_test PRIVATE
    GUFO_TEXT_SCHEDULER_SCENARIOS="${CMAKE_CURRENT_SOURCE_DIR}/text_generation_scheduler_scenarios.golden")
endif()
