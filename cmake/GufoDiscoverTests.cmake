# Included by CTest through the TEST_INCLUDE_FILES that gufo_discover_tests
# (cmake/GufoTests.cmake) writes. Lists the doctest cases of
# GUFO_DISCOVER_EXECUTABLE when the executable is newer than the saved list,
# then registers one test GUFO_DISCOVER_PREFIX.<case> per case.

# A failing placeholder keeps the suite visible without stopping CTest from
# reading the other tests: CTest cannot find its command, so it fails.
function(gufo_discover_placeholder name command)
  add_test("${GUFO_DISCOVER_PREFIX}.${name}" "${command}")
  set_tests_properties("${GUFO_DISCOVER_PREFIX}.${name}" PROPERTIES
    LABELS "${GUFO_DISCOVER_LABELS}")
endfunction()

if(NOT EXISTS "${GUFO_DISCOVER_EXECUTABLE}")
  # Not built yet. The command is the executable still to be built, so tools
  # that collect test executables from `ctest --show-only` find it.
  gufo_discover_placeholder(NOT_BUILT "${GUFO_DISCOVER_EXECUTABLE}")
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
    message(WARNING
      "Listing the test cases of ${GUFO_DISCOVER_EXECUTABLE} failed (${result}):\n${output}${error}")
    gufo_discover_placeholder(DISCOVERY_FAILED
      "${GUFO_DISCOVER_PREFIX}_DISCOVERY_FAILED")
    return()
  endif()
  string(REPLACE ";" "\;" output "${output}")
  string(REPLACE "\n" ";" lines "${output}")
  set(cases)
  set(invalid)
  foreach(line IN LISTS lines)
    if(line STREQUAL "" OR line MATCHES "^=+$" OR line MATCHES "^\\[doctest\\] ")
      continue()
    endif()
    if(line MATCHES "[*?,;\\\\]" OR line MATCHES "]==]")
      set(invalid "test case \"${line}\" uses a doctest filter character (* ? , ; \\)")
      break()
    endif()
    list(APPEND cases "${line}")
  endforeach()
  list(LENGTH cases count)
  list(REMOVE_DUPLICATES cases)
  list(LENGTH cases unique)
  if(NOT invalid AND (NOT count EQUAL unique OR count EQUAL 0))
    set(invalid "test case names must be unique and present (${count} listed, ${unique} unique)")
  endif()
  if(invalid)
    message(WARNING "${GUFO_DISCOVER_EXECUTABLE}: ${invalid}")
    gufo_discover_placeholder(DISCOVERY_FAILED
      "${GUFO_DISCOVER_PREFIX}_DISCOVERY_FAILED")
    return()
  endif()
  # Written whole and renamed, so a concurrent CTest never reads half a list.
  set(content "set(GUFO_DISCOVERED_CASES")
  foreach(case IN LISTS cases)
    string(APPEND content " [==[${case}]==]")
  endforeach()
  string(APPEND content ")\n")
  string(RANDOM LENGTH 8 suffix)
  file(WRITE "${GUFO_DISCOVER_LIST}.${suffix}" "${content}")
  file(RENAME "${GUFO_DISCOVER_LIST}.${suffix}" "${GUFO_DISCOVER_LIST}")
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
