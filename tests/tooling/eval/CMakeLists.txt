# The Rust HTTP client against the results of the curl clients it replaced,
# through local HTTP, HTTPS and proxy fixtures: requests with the settings
# of the `gufo eval` client and image URLs.
add_executable(http_client_parity http_client_parity.cpp)
target_include_directories(http_client_parity PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(http_client_parity PRIVATE gufo_core Threads::Threads)
add_test(NAME http_client_parity_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/http_client_parity.py
    --driver $<TARGET_FILE:http_client_parity>
    --fixtures ${PROJECT_SOURCE_DIR}/tests/fixtures/tls
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(http_client_parity_test PROPERTIES
  LABELS "cpu;quality;eval;http")
