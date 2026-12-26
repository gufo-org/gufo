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

# The model services other than text and speech as processes, with models
# that need no weights. `main` comes from gufo_rust, as in gufo.
add_executable(gufo_services_program services_program.cpp media_models.cpp
  vision_models.cpp
  ${PROJECT_SOURCE_DIR}/src/serving/program/model/cpp/serve_request.cpp
  ${PROJECT_SOURCE_DIR}/src/serving/program/model/cpp/decide_host.cpp)
target_include_directories(gufo_services_program PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_services_program PRIVATE gufo_llm_cli gufo_cli_host
  gufo_serve_launch gufo_rust)
target_compile_definitions(gufo_services_program PRIVATE
  GUFO_RELEASE_VERSION="test" GUFO_REVISION="test")
add_test(NAME services_program_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/services_program_test.py
    $<TARGET_FILE:gufo_services_program> $<$<BOOL:${ENGINE_ENABLE_HIP}>:--hip>)
set_tests_properties(services_program_test PROPERTIES
  LABELS "cpu;server;cli" PROCESSORS 4 TIMEOUT 120)
add_test(NAME server_program_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/server_program_test.py
    $<TARGET_FILE:gufo_services_program>)
set_tests_properties(server_program_test PROPERTIES
  LABELS "cpu;server;cli" PROCESSORS 4 TIMEOUT 120)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_test(NAME peers_program_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/peers_program_test.py
      $<TARGET_FILE:gufo_services_program>)
  set_tests_properties(peers_program_test PROPERTIES
    LABELS "cpu;server;cli" PROCESSORS 4 TIMEOUT 120)
endif()
add_test(NAME media_program_test
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/media_program_test.py
    $<TARGET_FILE:gufo_services_program>)
set_tests_properties(media_program_test PROPERTIES
  LABELS "cpu;server;cli" PROCESSORS 4 TIMEOUT 120)
add_test(NAME vision_program_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/vision_program_test.py
    $<TARGET_FILE:gufo_services_program> $<$<BOOL:${ENGINE_ENABLE_HIP}>:--hip>)
set_tests_properties(vision_program_test PROPERTIES
  LABELS "cpu;server;cli" PROCESSORS 4 TIMEOUT 120)
