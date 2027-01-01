# Synthetic metadata/targets live in a separate CMake project: real extensions
# may use the same names, and BUILD_TESTING must not alter production metadata.
if(NOT GUFO_EXTENSION_FIXTURE)
  include(ExternalProject)
  set(fixture_build "${CMAKE_CURRENT_BINARY_DIR}/isolated-fixture")
  ExternalProject_Add(extension_fixture_build
    SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/fixture"
    BINARY_DIR "${fixture_build}"
    CMAKE_ARGS
      "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
      "-DENGINE_ENABLE_HIP=${ENGINE_ENABLE_HIP}"
      "-DBUILD_TESTING=ON"
      "-DGUFO_ENABLE_WARNINGS=${GUFO_ENABLE_WARNINGS}"
      "-DGUFO_ENABLE_SANITIZERS=${GUFO_ENABLE_SANITIZERS}"
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target
      extension_runtime_test extension_role_test
      ext_runtime_neutral_contracts_test ext_text_hidden_states_contract_test
    INSTALL_COMMAND ""
    BUILD_ALWAYS TRUE)
  add_custom_target(extension_runtime_test DEPENDS extension_fixture_build)
  add_custom_target(extension_role_test DEPENDS extension_fixture_build)
  add_custom_target(ext_runtime_neutral_contracts_test
    DEPENDS extension_fixture_build)
  add_custom_target(ext_text_hidden_states_contract_test
    DEPENDS extension_fixture_build)
  add_test(NAME extension_runtime_test COMMAND "${fixture_build}/extensions/extension_runtime_test${CMAKE_EXECUTABLE_SUFFIX}")
  add_test(NAME extension_role_test COMMAND "${fixture_build}/extensions/extension_role_test${CMAKE_EXECUTABLE_SUFFIX}")
  add_test(NAME ext_runtime_neutral_contracts_test
    COMMAND "${fixture_build}/extensions/ext_runtime_neutral_contracts_test${CMAKE_EXECUTABLE_SUFFIX}")
  add_test(NAME ext_text_hidden_states_contract_test
    COMMAND "${fixture_build}/extensions/ext_text_hidden_states_contract_test${CMAKE_EXECUTABLE_SUFFIX}")
  set_tests_properties(extension_runtime_test extension_role_test
    ext_runtime_neutral_contracts_test ext_text_hidden_states_contract_test
    PROPERTIES LABELS "cpu;extensions")
  # The fixture project has no gufo_core, so the implementation behind the public
  # services links here. Like an external target, this one drops the directory's
  # repository include path.
  add_executable(ext_public_link_test ext_public_link_test.cpp)
  set_property(TARGET ext_public_link_test PROPERTY INCLUDE_DIRECTORIES "")
  target_link_libraries(ext_public_link_test PRIVATE gufo_ext_runtime gufo_ext_core
    gufo_ext_cache $<$<TARGET_EXISTS:gufo_ext_hip>:gufo_ext_hip>)
  add_test(NAME ext_public_link_test COMMAND ext_public_link_test)
  set_tests_properties(ext_public_link_test PROPERTIES LABELS "cpu;extensions")
  # The same view of the experimental Qwen family library. Gufo always defines
  # it; the discovery fixture projects that reuse this list do not.
  if(TARGET gufo::qwen_family)
    add_executable(qwen_family_public_link_test qwen_family_public_link_test.cpp)
    set_property(TARGET qwen_family_public_link_test PROPERTY INCLUDE_DIRECTORIES "")
    target_link_libraries(qwen_family_public_link_test PRIVATE gufo_ext_runtime gufo::qwen_family
      $<$<TARGET_EXISTS:gufo_ext_hip>:gufo_ext_hip>)
    add_test(NAME qwen_family_public_link_test COMMAND qwen_family_public_link_test)
    set_tests_properties(qwen_family_public_link_test PROPERTIES LABELS "cpu;extensions")
  endif()
  if(TARGET gufo_qwen4_35b_a3b)
    add_executable(qwen4_35b_a3b_public_test qwen4_35b_a3b_public_test.cpp)
    set_property(TARGET qwen4_35b_a3b_public_test PROPERTY INCLUDE_DIRECTORIES "")
    target_link_libraries(qwen4_35b_a3b_public_test PRIVATE gufo_ext_runtime
      gufo::qwen_family gufo::qwen4_35b_a3b)
    if(TARGET gufo_qwen4_35b_a3b_hip)
      target_link_libraries(qwen4_35b_a3b_public_test PRIVATE
        gufo::qwen4_35b_a3b_hip gufo_ext_hip)
    endif()
    add_test(NAME qwen4_35b_a3b_public_test COMMAND qwen4_35b_a3b_public_test)
    set_tests_properties(qwen4_35b_a3b_public_test PROPERTIES
      LABELS "cpu;extensions;qwen4-35b-a3b")
  endif()
  if(TARGET gufo_qwen)
    add_executable(qwen_public_test qwen_public_test.cpp)
    set_property(TARGET qwen_public_test PROPERTY INCLUDE_DIRECTORIES "")
    target_link_libraries(qwen_public_test PRIVATE gufo_ext_runtime
      gufo::qwen_family gufo::qwen)
    if(TARGET gufo_qwen_hip)
      target_link_libraries(qwen_public_test PRIVATE gufo::qwen_hip gufo_ext_hip)
    endif()
    add_test(NAME qwen_public_test COMMAND qwen_public_test)
    set_tests_properties(qwen_public_test PROPERTIES LABELS "cpu;extensions;qwen")
  endif()
  # The experimental Flash-Next model headers over the in-tree extension.
  if(TARGET gufo_qwen38_flash_next_hip)
    # One translation unit per public header, so each compiles on its own.
    set(flash_next_header_tus)
    foreach(header config model ngram primitives runner stages traits weight_source
        weights)
      set(tu "${CMAKE_CURRENT_BINARY_DIR}/qwen_flash_next_public_${header}.cpp")
      file(CONFIGURE OUTPUT "${tu}" CONTENT
        "#include <gufo/ext/families/qwen/models/flash_next/${header}.hpp>\n")
      list(APPEND flash_next_header_tus "${tu}")
    endforeach()
    add_executable(qwen_flash_next_public_test qwen_flash_next_public_test.cpp
      ${flash_next_header_tus})
    set_property(TARGET qwen_flash_next_public_test PROPERTY INCLUDE_DIRECTORIES "")
    target_link_libraries(qwen_flash_next_public_test PRIVATE gufo_ext_runtime
      gufo::qwen_family gufo_qwen38_flash_next_hip hip::host)
    target_compile_definitions(qwen_flash_next_public_test PRIVATE
      ENGINE_ENABLE_HIP=1)
    add_test(NAME qwen_flash_next_public_test COMMAND qwen_flash_next_public_test)
    set_tests_properties(qwen_flash_next_public_test PROPERTIES
      LABELS "hip;extensions;qwen38-flash-next;qwen38-flash-next-gpu")
  endif()
  if(Python3_EXECUTABLE)
    add_test(NAME extension_cli_provenance_test COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_LIST_DIR}/cli_provenance_test.py $<TARGET_FILE:gufo>)
    # The provenance contract covers this build, not the user's installed modules.
    set_tests_properties(extension_cli_provenance_test PROPERTIES LABELS "cpu;extensions"
      ENVIRONMENT "GUFO_EXTENSIONS_DIR=${CMAKE_CURRENT_BINARY_DIR}/empty-extension-store")
    add_test(NAME extension_model_cli_test COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_LIST_DIR}/model_cli_test.py $<TARGET_FILE:gufo>)
    set_tests_properties(extension_model_cli_test PROPERTIES
      LABELS "cpu;extensions" TIMEOUT 120)
    file(GLOB model_lock_extensions LIST_DIRECTORIES true
      "${PROJECT_SOURCE_DIR}/src/models/*" "${PROJECT_SOURCE_DIR}/src/families/*/*")
    set(model_lock_dirs)
    foreach(dir IN LISTS model_lock_extensions)
      if(EXISTS "${dir}/extension.json")
        list(APPEND model_lock_dirs "${dir}")
      endif()
    endforeach()
    add_test(NAME extension_model_locks_test COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tools/models/lock.py --check ${model_lock_dirs})
    set_tests_properties(extension_model_locks_test PROPERTIES
      LABELS "cpu;extensions" TIMEOUT 30)
    add_test(NAME extension_module_cli_test COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_LIST_DIR}/module_cli_test.py $<TARGET_FILE:gufo>)
    set_tests_properties(extension_module_cli_test PROPERTIES
      LABELS "cpu;extensions" PROCESSORS 2 TIMEOUT 600)
    # One CTest test per case, extension_discovery.<case>, so the nested
    # configures and builds run in parallel rather than as one serial test
    # on the critical path. Cases come from the script; a new one registers
    # on the next configure.
    set(discovery_script ${CMAKE_CURRENT_LIST_DIR}/discovery_test.py)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${discovery_script})
    file(STRINGS ${discovery_script} discovery_defs REGEX "^ +def test_")
    file(STRINGS ${discovery_script} discovery_cases REGEX "^    def test_[a-z0-9_]+\\(self\\):")
    list(LENGTH discovery_defs discovery_def_count)
    list(LENGTH discovery_cases discovery_case_count)
    if(discovery_case_count EQUAL 0 OR NOT discovery_case_count EQUAL discovery_def_count)
      message(FATAL_ERROR "${discovery_script}: register every case as `    def test_<name>(self):`")
    endif()
    list(TRANSFORM discovery_cases REPLACE "^    def test_([a-z0-9_]+)\\(self\\):.*$" "\\1")
    # The cases start from one check of the compiler instead of one each.
    set(discovery_compiler_check ${CMAKE_CURRENT_BINARY_DIR}/discovery-compiler-check)
    add_test(NAME extension_discovery.compiler_check COMMAND ${Python3_EXECUTABLE}
      ${discovery_script} --compiler-check ${discovery_compiler_check})
    set_tests_properties(extension_discovery.compiler_check PROPERTIES LABELS "cpu;extensions" TIMEOUT 120
      FIXTURES_SETUP extension_discovery_compiler_check
      ENVIRONMENT "CXX=${CMAKE_CXX_COMPILER}")
    foreach(case IN LISTS discovery_cases)
      add_test(NAME extension_discovery.${case} COMMAND ${Python3_EXECUTABLE}
        ${discovery_script} DiscoveryTests.test_${case})
      # Nested projects configure and build; Windows needs the headroom.
      # They use the build's own compiler instead of whichever one CMake finds.
      set_tests_properties(extension_discovery.${case} PROPERTIES LABELS "cpu;extensions" TIMEOUT 300
        SKIP_RETURN_CODE 77 FIXTURES_REQUIRED extension_discovery_compiler_check
        ENVIRONMENT "CXX=${CMAKE_CXX_COMPILER};GUFO_DISCOVERY_COMPILER_CHECK=${discovery_compiler_check};GUFO_PKG_CONFIG_EXECUTABLE=${PKG_CONFIG_EXECUTABLE}")
    endforeach()
    add_test(NAME extension_api_policy_test COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/tools/check_extension_api_test.py)
    add_test(NAME extension_api_surface COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tools/ci/check-extension-api.py)
    set_tests_properties(extension_api_policy_test extension_api_surface PROPERTIES LABELS "cpu;extensions")
    add_test(NAME extension_metadata_test COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_LIST_DIR}/metadata_test.py)
    set_tests_properties(extension_metadata_test PROPERTIES LABELS "cpu;extensions" PROCESSORS 2 COST 80 TIMEOUT 300
      ENVIRONMENT "CXX=${CMAKE_CXX_COMPILER}")
    add_test(NAME extension_schema_test COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_LIST_DIR}/metadata_test.py --schema)
    set_tests_properties(extension_schema_test PROPERTIES LABELS "cpu;extensions" TIMEOUT 30)
  endif()
  return()
endif()
include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/GufoExtension.cmake)
# Deliberately reverse discovery order: registry ordering is dependency-sorted.
foreach(name beta alpha base)
  gufo_extension(MANIFEST "${CMAKE_CURRENT_LIST_DIR}/fixture/${name}.json")
endforeach()
gufo_extensions_validate()
gufo_extension_target(NAME extension_test_base SOURCES fixture/base.cpp)
gufo_extension_target(NAME extension_role_test SOURCES fixture/role_test.cpp)
add_test(NAME extension_role_test COMMAND extension_role_test)
set_tests_properties(extension_role_test PROPERTIES LABELS "cpu;extensions")
gufo_extension_target(NAME alpha_registration SOURCES fixture/registration.cpp
  LINK_LIBRARIES gufo_ext_runtime)
gufo_extension_target(NAME alpha_cpu SOURCES fixture/cpu.cpp
  LINK_LIBRARIES gufo_ext_runtime extension_test_base)
gufo_extension_target(NAME alpha_hip SOURCES fixture/hip.cpp
  LINK_LIBRARIES gufo_ext_runtime)
gufo_extension_target(NAME beta_registration SOURCES fixture/beta.cpp
  LINK_LIBRARIES gufo_ext_runtime)
# Card 09 (RFC step 6): the neutral runtime contracts must stand on their own.
# gufo_ext_runtime is the only Gufo library on this link line, so a continuation
# base, host budget or device probe that still needed serving would fail here.
add_executable(ext_runtime_neutral_contracts_test
  ext_runtime_neutral_contracts_test.cpp)
target_link_libraries(ext_runtime_neutral_contracts_test PRIVATE
  gufo_ext_runtime)
add_test(NAME ext_runtime_neutral_contracts_test
  COMMAND ext_runtime_neutral_contracts_test)
set_tests_properties(ext_runtime_neutral_contracts_test PROPERTIES
  LABELS "cpu;extensions")

# An image extension using a registered text model as its encoder sees only
# this public contract; see src/models/qwen/tests/hip for the Qwen numerics.
add_executable(ext_text_hidden_states_contract_test
  ext_text_hidden_states_contract_test.cpp)
target_link_libraries(ext_text_hidden_states_contract_test PRIVATE
  gufo_ext_runtime)
add_test(NAME ext_text_hidden_states_contract_test
  COMMAND ext_text_hidden_states_contract_test)
set_tests_properties(ext_text_hidden_states_contract_test PROPERTIES
  LABELS "cpu;extensions")

add_executable(extension_runtime_test runtime_test.cpp)
# This in-tree integration test also exercises the private CLI logging facade.
# The public runtime deliberately no longer exports the repository root.
target_include_directories(extension_runtime_test PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_definitions(extension_runtime_test PRIVATE
  TEST_PROVIDER_HIP=$<BOOL:${ENGINE_ENABLE_HIP}>)
gufo_target_extensions(extension_runtime_test EXTENSIONS beta base alpha)
add_test(NAME extension_runtime_test COMMAND extension_runtime_test)
set_tests_properties(extension_runtime_test PROPERTIES LABELS "cpu;extensions")
