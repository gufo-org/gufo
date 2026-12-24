add_test(NAME serve_cli_test
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/serve_test.py
    $<TARGET_FILE:gufo>
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(serve_cli_test PROPERTIES LABELS "cpu;server;cli" TIMEOUT 240)

add_test(NAME serve_port_env_test
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/serve_port_env_test.py
    $<TARGET_FILE:gufo>
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(serve_port_env_test PROPERTIES LABELS "cpu;server;cli" TIMEOUT 30)

add_test(NAME serve_download_test
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/serve_download_test.py
    $<TARGET_FILE:gufo>
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(serve_download_test PROPERTIES
  LABELS "cpu;server;cli" TIMEOUT 120)
