# Included by CTest through the TEST_INCLUDE_FILES that gufo_discover_tests
# (cmake/GufoTests.cmake) writes. Lists the doctest cases of
# GUFO_DISCOVER_EXECUTABLE when the executable is newer than the saved list,
# then registers one test GUFO_DISCOVER_PREFIX.<case> per case.

if(NOT EXISTS "${GUFO_DISCOVER_EXECUTABLE}")
  # Not built yet: a failing placeholder keeps the suite visible.
  add_test("${GUFO_DISCOVER_PREFIX}.NOT_BUILT" "${GUFO_DISCOVER_PREFIX}_NOT_BUILT")
  set_tests_properties("${GUFO_DISCOVER_PREFIX}.NOT_BUILT" PROPERTIES
    LABELS "${GUFO_DISCOVER_LABELS}")
  return()
endif()

if(NOT EXISTS "${GUFO_DISCOVER_LIST}"
   OR "${GUFO_DISCOVER_EXECUTABLE}" IS_NEWER_THAN "${GUFO_DISCOVER_LIST}")
  execute_process(
    COMMAND "${GUFO_DISCOVER_EXECUTABLE}" --list-test-cases --no-intro=true
            --no-version=true
    WORKING_DIRECTORY "${GUFO_DISCOVER_DIRECTORY}"
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
    RESULT_VARIABLE result)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR
      "Listing the test cases of ${GUFO_DISCOVER_EXECUTABLE} failed (${result}):\n${output}${error}")
  endif()
  string(REPLACE ";" "\;" output "${output}")
  string(REPLACE "\n" ";" lines "${output}")
  set(cases)
  foreach(line IN LISTS lines)
    if(line STREQUAL "" OR line MATCHES "^=+$" OR line MATCHES "^\\[doctest\\] ")
      continue()
    endif()
    if(line MATCHES "[*?,;]")
      message(FATAL_ERROR
        "${GUFO_DISCOVER_EXECUTABLE}: test case \"${line}\" uses a doctest filter character (* ? , ;)")
    endif()
    list(APPEND cases "${line}")
  endforeach()
  list(LENGTH cases count)
  list(REMOVE_DUPLICATES cases)
  list(LENGTH cases unique)
  if(NOT count EQUAL unique OR count EQUAL 0)
    message(FATAL_ERROR
      "${GUFO_DISCOVER_EXECUTABLE}: test case names must be unique and present (${count} listed, ${unique} unique)")
  endif()
  file(WRITE "${GUFO_DISCOVER_LIST}" "set(GUFO_DISCOVERED_CASES")
  foreach(case IN LISTS cases)
    file(APPEND "${GUFO_DISCOVER_LIST}" " [==[${case}]==]")
  endforeach()
  file(APPEND "${GUFO_DISCOVER_LIST}" ")\n")
endif()

include("${GUFO_DISCOVER_LIST}")
foreach(case IN LISTS GUFO_DISCOVERED_CASES)
  set(name "${GUFO_DISCOVER_PREFIX}.${case}")
  add_test("${name}" "${GUFO_DISCOVER_EXECUTABLE}" "--test-case=${case}"
    --case-sensitive=true ${GUFO_DISCOVER_ARGS})
  set_tests_properties("${name}" PROPERTIES
    WORKING_DIRECTORY "${GUFO_DISCOVER_DIRECTORY}"
    LABELS "${GUFO_DISCOVER_LABELS}"
    ${GUFO_DISCOVER_PROPERTIES})
endforeach()
