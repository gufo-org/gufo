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
