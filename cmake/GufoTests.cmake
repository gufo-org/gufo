# gufo_add_test(<name>
#   SOURCES <source>...
#   [LIBS <library>...]
#   [INCLUDES <directory>...]
#   [LABELS <label>...]
#   [ARGS <argument>...]
#   [TIMEOUT <seconds>] [PROCESSORS <count>] [SKIP_RETURN_CODE <code>]
#   [PROPERTIES <property> <value>...])
#
# Builds the test executable <name> and registers the CTest <name>, which runs
# it with ARGS from the build root. The source root is on the include path;
# LIBS and INCLUDES are private. PROPERTIES passes any other test property.
# Labels say what a test needs (cpu, hip, npu, external-model, slow); the
# directory that registers it says who owns it.
function(gufo_add_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg ""
    "TIMEOUT;PROCESSORS;SKIP_RETURN_CODE"
    "SOURCES;LIBS;INCLUDES;LABELS;ARGS;PROPERTIES")
  if(arg_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "gufo_add_test(${name}): unknown arguments ${arg_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT arg_SOURCES)
    message(FATAL_ERROR "gufo_add_test(${name}): SOURCES is required")
  endif()
  add_executable(${name} ${arg_SOURCES})
  target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR} ${arg_INCLUDES})
  if(arg_LIBS)
    target_link_libraries(${name} PRIVATE ${arg_LIBS})
  endif()
  add_test(NAME ${name} COMMAND ${name} ${arg_ARGS}
    WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
  if(arg_LABELS)
    set_tests_properties(${name} PROPERTIES LABELS "${arg_LABELS}")
  endif()
  foreach(property IN ITEMS TIMEOUT PROCESSORS SKIP_RETURN_CODE)
    if(DEFINED arg_${property})
      set_tests_properties(${name} PROPERTIES ${property} ${arg_${property}})
    endif()
  endforeach()
  if(arg_PROPERTIES)
    set_tests_properties(${name} PROPERTIES ${arg_PROPERTIES})
  endif()
endfunction()

# A test labelled `cpu` runs in a HIP-off build; one that needs a HIP build is
# labelled `hip` instead, so `ctest -L cpu` and `-L hip` select by what a test
# needs. Labels use hyphens, not underscores. Called once, after every test is
# registered; needs CMake 3.28 to read another directory's tests. Tests of
# out-of-tree extensions are not checked: their labels are their own.
function(gufo_check_test_labels)
  if(CMAKE_VERSION VERSION_LESS 3.28)
    return()
  endif()
  get_property(external GLOBAL PROPERTY GUFO_EXTERNAL_WRAPPERS)
  set(directories ${PROJECT_SOURCE_DIR})
  set(wrong)
  while(directories)
    list(POP_FRONT directories directory)
    if(directory IN_LIST external)
      continue()
    endif()
    get_property(children DIRECTORY ${directory} PROPERTY SUBDIRECTORIES)
    list(APPEND directories ${children})
    get_property(tests DIRECTORY ${directory} PROPERTY TESTS)
    foreach(test IN LISTS tests)
      get_property(labels TEST ${test} DIRECTORY ${directory} PROPERTY LABELS)
      foreach(label IN LISTS labels)
        if(label MATCHES "_")
          list(APPEND wrong "${test} (label ${label}: use hyphens)")
        endif()
      endforeach()
      if("cpu" IN_LIST labels AND "hip" IN_LIST labels)
        list(APPEND wrong "${test} (both cpu and hip)")
      elseif(NOT ENGINE_ENABLE_HIP AND NOT "cpu" IN_LIST labels)
        list(APPEND wrong "${test} (built without HIP, no cpu label)")
      elseif(ENGINE_ENABLE_HIP AND NOT "cpu" IN_LIST labels AND NOT "hip" IN_LIST labels)
        list(APPEND wrong "${test} (neither cpu nor hip)")
      endif()
    endforeach()
  endwhile()
  if(wrong)
    list(JOIN wrong "\n  " wrong)
    message(FATAL_ERROR "Label each test cpu or hip, with hyphens (cmake/GufoTests.cmake):\n  ${wrong}")
  endif()
endfunction()
