gufo_add_test(prompt_cli_test
  SOURCES prompt_test.cpp ${PROJECT_SOURCE_DIR}/tests/support/cli_command_line.cpp
  LIBS gufo_llm_cli gufo_cli_host
  LABELS cpu server cli)
gufo_target_extensions(prompt_cli_test EXTENSIONS ${gufo_selected_extensions})
