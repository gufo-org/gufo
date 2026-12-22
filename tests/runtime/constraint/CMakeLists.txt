gufo_add_test(json_constraint_test
  SOURCES json_constraint_test.cpp json_constraint_tools_test.cpp
    json_constraint_provider_test.cpp json_constraint_limits_test.cpp
  LIBS gufo_core
  LABELS cpu json sampling
  DISCOVER)
target_compile_definitions(json_constraint_test PRIVATE
  GUFO_LLAMA_TOOL_GRAMMAR_GOLDENS="${PROJECT_SOURCE_DIR}/tests/fixtures/llama_cpp_tool_grammar.json"
  GUFO_JSON_CONSTRAINT_GRAMMARS="${PROJECT_SOURCE_DIR}/tests/fixtures/json_constraint_grammars.json")

gufo_add_test(json_schema_test
  SOURCES json_schema_test.cpp
  LIBS gufo_core
  LABELS cpu json sampling correctness)
