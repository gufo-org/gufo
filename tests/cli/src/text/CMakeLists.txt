# The text commands of the program, with models that need no weights. `main`
# comes from gufo_rust, as in gufo.
add_executable(gufo_text_program text_program.cpp)
target_include_directories(gufo_text_program PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_text_program PRIVATE gufo_test_text gufo_llm_cli
  gufo_cli_host gufo_rust)
if(Python3_EXECUTABLE)
  add_test(NAME text_program_test
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/program_test.py
      $<TARGET_FILE:gufo_text_program>)
  set_tests_properties(text_program_test PROPERTIES
    LABELS "cpu;cli" PROCESSORS 2 TIMEOUT 120)
endif()
