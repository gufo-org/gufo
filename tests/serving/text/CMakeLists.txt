gufo_add_test(logprobs_test
  SOURCES logprobs_test.cpp
  LIBS gufo_core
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

# The Rust chat request decoder through its C++ caller; no sockets.
gufo_add_test(chat_request_test
  SOURCES chat_request_test.cpp
  LIBS gufo_http
  LABELS cpu server api openai correctness)

# Start the long persistence suite early while other contracts fill the
# remaining CTest slots. Costs order tests; they do not change timeouts.
gufo_add_test(component_text_cache_test
  SOURCES component_text_cache_test.cpp
  LIBS gufo_cache_fake gufo_serving
  LABELS cpu server cache state lifecycle
  PROPERTIES COST 70)
if(WIN32)
  # Windows flushes each payload file on its own (no syncfs) and its file
  # opens cost milliseconds: with a 14 ms flush and a 3 ms open the suite
  # takes about 230 s, against 8 s on Linux, most of it in four long-prompt
  # cases (grid, shared stable target, unjoined write, retokenized answer).
  set_tests_properties(component_text_cache_test PROPERTIES TIMEOUT 600)
endif()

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
