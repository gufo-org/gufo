add_test(NAME gufo_version COMMAND gufo --version
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(gufo_version PROPERTIES
  LABELS "cpu"
  PASS_REGULAR_EXPRESSION
    "gufo version ${GUFO_RELEASE_VERSION} \\(${GUFO_REVISION}\\)")

# CLI smoke test: help exits 0 and an unknown option exits nonzero. The
# command lines themselves are covered by `cargo test -p gufo-cli`.
add_test(NAME gufo_help COMMAND gufo --help
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(gufo_help PROPERTIES LABELS "cpu;cli")
add_test(NAME gufo_unknown_option COMMAND gufo --gufo-no-such-option
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(gufo_unknown_option PROPERTIES
  LABELS "cpu;cli" WILL_FAIL TRUE)

# Command lines with their exit status and output, recorded, and closed pipes,
# signals and argument bytes.
add_test(NAME program_test
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/program_test.py
    $<TARGET_FILE:gufo>)
set_tests_properties(program_test PROPERTIES LABELS "cpu;cli" TIMEOUT 120)

add_test(NAME gufo_probe COMMAND gufo probe
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(gufo_probe PROPERTIES LABELS "cpu")

add_test(NAME strix_diagnose_help COMMAND gufo diagnose --help
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(strix_diagnose_help PROPERTIES LABELS "cpu")

add_test(NAME strix_diagnose_json COMMAND gufo diagnose --json --section platform
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(strix_diagnose_json PROPERTIES LABELS "cpu")

# Passes with or without libibverbs: a missing library is a warning.
add_test(NAME strix_diagnose_rdma COMMAND gufo diagnose --json --section rdma
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(strix_diagnose_rdma PROPERTIES LABELS "cpu"
  PASS_REGULAR_EXPRESSION "\"name\": \"rdma\"")

add_test(NAME strix_prompt_help COMMAND gufo prompt --help
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(strix_prompt_help PROPERTIES LABELS "cpu;server;cli")

add_test(NAME strix_video_help COMMAND gufo video --help
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(strix_video_help PROPERTIES
  LABELS "cpu;server;cli;minimax-h3")

add_test(NAME gufo_transcribe_help COMMAND gufo transcribe --help
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(gufo_transcribe_help PROPERTIES
  LABELS "cpu;server;cli;qwen3-asr")

add_test(NAME gufo_serve_asr_help COMMAND gufo serve asr --help
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(gufo_serve_asr_help PROPERTIES
  LABELS "cpu;server;cli;qwen3-asr")
add_test(NAME gufo_serve_tts_help COMMAND gufo serve tts --help
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(gufo_serve_tts_help PROPERTIES
  LABELS "cpu;server;cli;qwen3-tts")
add_test(NAME gufo_serve_rerank_help COMMAND gufo serve rerank --help
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(gufo_serve_rerank_help PROPERTIES
  LABELS "cpu;server;cli;rerank")
add_test(NAME gufo_serve_embedding_help COMMAND gufo serve embedding --help
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(gufo_serve_embedding_help PROPERTIES
  LABELS "cpu;server;cli;embedding-gemma2")

add_test(NAME strix_serve_help COMMAND gufo serve --help
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(strix_serve_help PROPERTIES LABELS "cpu;server;cli")

add_test(NAME strix_prompt_smoke COMMAND gufo prompt "Hello world"
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(strix_prompt_smoke PROPERTIES LABELS "cpu;server;cli")

if (ENGINE_ENABLE_HIP)
  add_test(NAME gufo_gpu_probe COMMAND gufo
    WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
  set_tests_properties(gufo_gpu_probe PROPERTIES
    LABELS "platform;probe;hip;gpu;core-gpu")
else()
  add_test(NAME gufo_cpu_probe COMMAND gufo
    WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
  set_tests_properties(gufo_cpu_probe PROPERTIES
    LABELS "platform;probe;cpu")
endif()

# Text models load only in HIP builds; the CPU build rejects every load.
if (ENGINE_ENABLE_HIP)
  gufo_add_test(serve_provider_options_test
    SOURCES serve_provider_options_test.cpp
    LIBS gufo_test_text gufo_llm_cli
    LABELS hip gpu server cli extensions core-gpu)
endif()

add_executable(text_cli_dispatch_test text_cli_dispatch_test.cpp
  ${PROJECT_SOURCE_DIR}/tests/support/cli_command_line.cpp)
target_include_directories(text_cli_dispatch_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(text_cli_dispatch_test PRIVATE gufo_llm_cli
  gufo_cli_host)
foreach(command prompt chat bench)
  add_test(NAME text_cli_dispatch_${command}
    COMMAND text_cli_dispatch_test ${command}
    WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
  set_tests_properties(text_cli_dispatch_${command} PROPERTIES LABELS "cpu;cli;extensions")
endforeach()

gufo_add_test(extension_diagnostics_test
  SOURCES extension_diagnostics_test.cpp
    ${PROJECT_SOURCE_DIR}/src/serving/program/model/cpp/extension_diagnostics.cpp
  LIBS gufo_ext_runtime gufo_rust
  LABELS cpu cli extensions)
