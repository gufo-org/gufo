# Model downloads and the registry download against results recorded from
# the curl implementation they replaced.
add_executable(model_download_driver model_download_driver.cpp)
target_include_directories(model_download_driver PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(model_download_driver PRIVATE gufo_core Threads::Threads)
add_test(NAME http_client_golden_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/http_client_golden.py
    --driver $<TARGET_FILE:model_download_driver> --gufo $<TARGET_FILE:gufo>
    --fixtures ${PROJECT_SOURCE_DIR}/tests/fixtures/tls
    --expected ${CMAKE_CURRENT_SOURCE_DIR}/http_client_expected.json
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(http_client_golden_test PROPERTIES
  LABELS "cpu;quality;http;cli")
