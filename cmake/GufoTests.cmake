# gufo_add_test(<name>
#   SOURCES <source>...
#   [LIBS <library>...]
#   [INCLUDES <directory>...]
#   [LABELS <label>...]
#   [ARGS <argument>...]
#   [TIMEOUT <seconds>] [PROCESSORS <count>] [SKIP_RETURN_CODE <code>]
#   [PROPERTIES <property> <value>...]
#   [DISCOVER])
#
# Builds the test executable <name> and registers the CTest <name>, which runs
# it with ARGS from the build root. The source root is on the include path;
# LIBS and INCLUDES are private. PROPERTIES passes any other test property.
# Labels say what a test needs (cpu, hip, npu, external-model, slow); the
# directory that registers it says who owns it.
#
# DISCOVER is for doctest suites: the executable links gufo_test_main and each
# TEST_CASE becomes its own CTest test <name>.<case>, run in its own process
# with the same ARGS, labels and properties (TIMEOUT applies per case). See
# gufo_discover_tests.
function(gufo_add_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "DISCOVER"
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
  if(arg_DISCOVER)
    target_link_libraries(${name} PRIVATE gufo_test_main)
    set(properties ${arg_PROPERTIES})
    foreach(property IN ITEMS TIMEOUT PROCESSORS SKIP_RETURN_CODE)
      if(DEFINED arg_${property})
        list(APPEND properties ${property} ${arg_${property}})
      endif()
    endforeach()
    gufo_discover_tests(${name} TARGET ${name} ARGS ${arg_ARGS}
      LABELS ${arg_LABELS} PROPERTIES ${properties})
    return()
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

# gufo_add_cargo_test(<name> PACKAGE <crate> MODULE <path>
#   [LABELS <label>...] [TIMEOUT <seconds>])
#
# Registers the CTest <name>, which runs the unit tests of <crate> whose path
# starts with <path>, such as `transfer::tests::`. The build compiles them
# with the profile and in the target directory of the Rust library.
# `cargo test --workspace` runs them too, with every other Rust test: register
# only tests that a C++ developer looks for in CTest.
function(gufo_add_cargo_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "PACKAGE;MODULE;TIMEOUT" "LABELS")
  if(arg_UNPARSED_ARGUMENTS OR NOT arg_PACKAGE OR NOT arg_MODULE)
    message(FATAL_ERROR "gufo_add_cargo_test(${name}): needs PACKAGE and MODULE")
  endif()
  get_property(environment GLOBAL PROPERTY GUFO_CARGO_ENVIRONMENT)
  get_property(profile GLOBAL PROPERTY GUFO_CARGO_PROFILE)
  if(WIN32)
    # Cargo links the test itself, some with libopus.
    foreach(directory IN LISTS OPUS_LIBRARY_DIRS)
      list(APPEND environment --modify "LIB=path_list_prepend:${directory}")
    endforeach()
  endif()
  set(test ${environment} "${CARGO_EXECUTABLE}" test --profile "${profile}"
    --locked --package ${arg_PACKAGE} --lib)
  add_custom_target(${name} ALL
    COMMAND ${test} --no-run
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    COMMENT "Building the Rust tests of ${arg_PACKAGE}"
    VERBATIM)
  # Cargo locks the target directory; without this, both would wait there.
  add_dependencies(${name} gufo_rust_cargo)
  add_test(NAME ${name} COMMAND ${test} -- ${arg_MODULE}
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  # A path that names no test must not pass.
  set_tests_properties(${name} PROPERTIES
    LABELS "${arg_LABELS}" FAIL_REGULAR_EXPRESSION "running 0 tests")
  if(arg_TIMEOUT)
    set_tests_properties(${name} PROPERTIES TIMEOUT ${arg_TIMEOUT})
  endif()
endfunction()

# gufo_discover_tests(<prefix> TARGET <target> [ARGS <argument>...]
#   [LABELS <label>...] [PROPERTIES <property> <value>...])
#
# Registers one CTest test <prefix>.<case> for each doctest TEST_CASE of
# <target>, which runs `<target> --test-case=<case> ARGS` from the build root.
# CTest lists the cases when it starts, and again only after <target> is
# rebuilt, so adding a case needs no CMake rerun and the build never runs a
# test binary. Call it again with another prefix to run the same cases with
# other ARGS. Case names are matched exactly, so they must avoid the doctest
# filter characters `*`, `?`, `,`, `;` and `\`. A suite whose cases cannot be
# listed gets one failing test <prefix>.DISCOVERY_FAILED. Multi-config
# generators get one case list per configuration, selected by `ctest -C`.
function(gufo_discover_tests prefix)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "TARGET" "ARGS;LABELS;PROPERTIES")
  if(arg_UNPARSED_ARGUMENTS OR NOT arg_TARGET)
    message(FATAL_ERROR "gufo_discover_tests(${prefix}): needs TARGET, got ${arg_UNPARSED_ARGUMENTS}")
  endif()
  set(base "${CMAKE_CURRENT_BINARY_DIR}/${prefix}_cases")
  get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
  if(multi_config)
    set(base "${base}-$<CONFIG>")
  endif()
  set(content "")
  foreach(variable IN ITEMS ARGS LABELS PROPERTIES)
    set(quoted "")
    foreach(item IN LISTS arg_${variable})
      string(APPEND quoted " [==[${item}]==]")
    endforeach()
    string(APPEND content "set(GUFO_DISCOVER_${variable}${quoted})\n")
  endforeach()
  string(APPEND content
    "set(GUFO_DISCOVER_PREFIX [==[${prefix}]==])\n"
    "set(GUFO_DISCOVER_EXECUTABLE [==[$<TARGET_FILE:${arg_TARGET}>]==])\n"
    "set(GUFO_DISCOVER_DIRECTORY [==[${PROJECT_BINARY_DIR}]==])\n"
    "set(GUFO_DISCOVER_LIST [==[${base}.cmake]==])\n"
    "include([==[${PROJECT_SOURCE_DIR}/cmake/GufoDiscoverTests.cmake]==])\n")
  file(GENERATE OUTPUT "${base}_include.cmake" CONTENT "${content}")
  set(include "${CMAKE_CURRENT_BINARY_DIR}/${prefix}_cases_include.cmake")
  if(multi_config)
    # One generated include per configuration: CTest reads the one -C names.
    file(WRITE "${include}"
      "set(gufo_discover_include \"${CMAKE_CURRENT_BINARY_DIR}/${prefix}_cases-\${CTEST_CONFIGURATION_TYPE}_include.cmake\")\n"
      "if(EXISTS \"\${gufo_discover_include}\")\n"
      "  include(\"\${gufo_discover_include}\")\n"
      "else()\n"
      "  add_test([==[${prefix}.NOT_BUILT]==] [==[${prefix}_NOT_BUILT]==])\n"
      "endif()\n")
  endif()
  set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${include}")
  set_property(DIRECTORY APPEND PROPERTY GUFO_DISCOVERED_TESTS ${prefix})
  set_property(DIRECTORY PROPERTY GUFO_DISCOVERED_LABELS_${prefix} ${arg_LABELS})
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
    get_property(discovered DIRECTORY ${directory} PROPERTY GUFO_DISCOVERED_TESTS)
    foreach(test IN LISTS tests discovered)
      if(test IN_LIST discovered)
        # The cases of a discovered suite exist only once CTest lists them;
        # they all carry the labels the suite was registered with.
        get_property(labels DIRECTORY ${directory} PROPERTY GUFO_DISCOVERED_LABELS_${test})
        set(test "${test}.*")
      else()
        get_property(labels TEST ${test} DIRECTORY ${directory} PROPERTY LABELS)
      endif()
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
