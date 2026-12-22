add_test(NAME functional_runner_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_runner.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(functional_runner_test PROPERTIES LABELS "cpu;server;functional")
add_test(NAME cache_workloads_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cache_workloads.py
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(cache_workloads_test PROPERTIES LABELS "cpu;server;functional")
# Unit tests of the functional suites' own checks; no server or model.
# test_devlab, test_impact and test_report run in checks.yml.
add_test(NAME functional_harness_test
  COMMAND ${Python3_EXECUTABLE} -m unittest
    test_agent_catalog test_agent_long test_cache_stalls test_long_context
    test_publication_wait test_qwen_recovery test_sampling_defaults
    test_service_http test_steering_batches test_tool_choice
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set_tests_properties(functional_harness_test PROPERTIES
  LABELS "cpu;functional" TIMEOUT 60)
# the fault runner needs the Linux-only gate library
if (NOT WIN32)
  add_test(NAME cache_disk_faults_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/cache_disk_faults_test.py
      $<TARGET_FILE:cache_disk_faults>
    WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
  set_tests_properties(cache_disk_faults_test PROPERTIES LABELS "cpu;server;functional")
endif()
