find_program(CARGO_EXECUTABLE cargo REQUIRED)
find_program(RUSTC_EXECUTABLE rustc REQUIRED)

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/rust-toolchain.toml")

# CI gives every build tree the same path, so that they can share a Rust
# compiler cache, which keys on it.
set(GUFO_CARGO_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/cargo" CACHE PATH "Cargo's target directory")
mark_as_advanced(GUFO_CARGO_TARGET_DIR)
set(cargo_target_dir "${GUFO_CARGO_TARGET_DIR}")
# Test builds keep debug assertions and overflow checks, like their C++
# assertions; shipped builds (BUILD_TESTING=OFF) use the unchecked profiles.
if(BUILD_TESTING)
  set(cargo_optimized_profile checked)
  # The C exports that only tests use, which no shipped build has.
  set(cargo_features --features test-interface)
else()
  set(cargo_optimized_profile relwithdebinfo)
  set(cargo_features)
endif()
set(cargo_profile "$<IF:$<CONFIG:Debug>,dev,$<IF:$<CONFIG:RelWithDebInfo>,${cargo_optimized_profile},release>>")
set(cargo_profile_dir "$<IF:$<CONFIG:Debug>,debug,$<IF:$<CONFIG:RelWithDebInfo>,${cargo_optimized_profile},release>>")
set(rust_filename "${CMAKE_STATIC_LIBRARY_PREFIX}gufo_rust${CMAKE_STATIC_LIBRARY_SUFFIX}")
set(rust_library "${cargo_target_dir}/${cargo_profile_dir}/${rust_filename}")

# Cargo as every build and test runs it; gufo_add_cargo_test uses both.
set(cargo "${CMAKE_COMMAND}" -E env "CARGO_TARGET_DIR=${cargo_target_dir}"
  "RUSTC=${RUSTC_EXECUTABLE}")
set_property(GLOBAL PROPERTY GUFO_CARGO_ENVIRONMENT "${cargo}")
set_property(GLOBAL PROPERTY GUFO_CARGO_PROFILE "${cargo_profile}")

# A custom target runs on every build, so Cargo, not CMake, decides what to
# rebuild from sources, manifests and the toolchain. Unchanged builds stay cheap.
add_custom_target(gufo_rust_cargo
  COMMAND ${cargo} "${CARGO_EXECUTABLE}" build --profile "${cargo_profile}" --locked
    ${cargo_features}
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  BYPRODUCTS "${rust_library}"
  COMMENT "Building the Rust components (${cargo_profile})"
  VERBATIM)

# Shell completions, written from the command lines gufo reads. The tool that
# writes them is built after the library, whose compiled crates it shares.
if(NOT WIN32)
  set(completions "${CMAKE_CURRENT_BINARY_DIR}/completions")
  add_custom_target(gufo_completions ALL
    COMMAND ${cargo} "${CARGO_EXECUTABLE}" run --quiet --profile "${cargo_profile}" --locked
      --package gufo-cli --features completions --bin gufo-completions -- "${completions}"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    BYPRODUCTS "${completions}/gufo.bash" "${completions}/_gufo" "${completions}/gufo.fish"
    COMMENT "Writing the shell completions"
    VERBATIM)
  add_dependencies(gufo_completions gufo_rust_cargo)
  install(FILES "${completions}/gufo.bash"
    DESTINATION share/bash-completion/completions RENAME gufo)
  install(FILES "${completions}/_gufo" DESTINATION share/zsh/site-functions)
  install(FILES "${completions}/gufo.fish" DESTINATION share/fish/vendor_completions.d)
endif()

add_library(gufo_rust STATIC IMPORTED GLOBAL)
set_target_properties(gufo_rust PROPERTIES
  IMPORTED_LOCATION "${cargo_target_dir}/release/${rust_filename}"
  IMPORTED_LOCATION_DEBUG "${cargo_target_dir}/debug/${rust_filename}"
  IMPORTED_LOCATION_RELWITHDEBINFO "${cargo_target_dir}/${cargo_optimized_profile}/${rust_filename}"
  INTERFACE_INCLUDE_DIRECTORIES
    "${PROJECT_SOURCE_DIR}/src/serving/audio/include;${PROJECT_SOURCE_DIR}/src/serving/audio/model/include;${PROJECT_SOURCE_DIR}/src/serving/decision/include;${PROJECT_SOURCE_DIR}/src/serving/api/router/include;${PROJECT_SOURCE_DIR}/src/formats/audio_decode/include;${PROJECT_SOURCE_DIR}/src/formats/base64/include;${PROJECT_SOURCE_DIR}/src/runtime/cache/cache_manifest/include;${PROJECT_SOURCE_DIR}/src/protocol/chat_request/include;${PROJECT_SOURCE_DIR}/src/platform/crypto/include;${PROJECT_SOURCE_DIR}/src/serving/embed/include;${PROJECT_SOURCE_DIR}/src/serving/launch/serve_host/include;${PROJECT_SOURCE_DIR}/src/protocol/embedding_request/include;${PROJECT_SOURCE_DIR}/src/ext/extension_manager/include;${PROJECT_SOURCE_DIR}/src/serving/text/generation_parse/include;${PROJECT_SOURCE_DIR}/src/serving/text/launch/include;${PROJECT_SOURCE_DIR}/src/serving/text/model_record/include;${PROJECT_SOURCE_DIR}/src/serving/text/scheduler/include;${PROJECT_SOURCE_DIR}/src/serving/text/tp_pair/include;${PROJECT_SOURCE_DIR}/src/formats/gguf/include;${PROJECT_SOURCE_DIR}/src/formats/gzip/include;${PROJECT_SOURCE_DIR}/src/protocol/http_server/include;${PROJECT_SOURCE_DIR}/src/serving/vision/image_service/include;${PROJECT_SOURCE_DIR}/src/formats/jpeg_decode/include;${PROJECT_SOURCE_DIR}/src/formats/json/include;${PROJECT_SOURCE_DIR}/src/formats/media_url/include;${PROJECT_SOURCE_DIR}/src/runtime/constraint/json_schema/include;${PROJECT_SOURCE_DIR}/src/runtime/diagnostics/machine_inventory/include;${PROJECT_SOURCE_DIR}/src/runtime/sampling/logit_sampler/include;${PROJECT_SOURCE_DIR}/src/serving/media/media_service/include;${PROJECT_SOURCE_DIR}/src/serving/metrics/include;${PROJECT_SOURCE_DIR}/src/formats/png/include;${PROJECT_SOURCE_DIR}/src/formats/safetensors/include;${PROJECT_SOURCE_DIR}/src/formats/tokenizer_json/include;${PROJECT_SOURCE_DIR}/src/protocol/tp_wire/include;${PROJECT_SOURCE_DIR}/src/serving/vision/video_jobs/include;${PROJECT_SOURCE_DIR}/src/ext/video_parameters/include;${PROJECT_SOURCE_DIR}/src/serving/text/backend/include;${PROJECT_SOURCE_DIR}/src/serving/program/model/include;${PROJECT_SOURCE_DIR}/src/tooling/eval/client_testing/include")
add_dependencies(gufo_rust gufo_rust_cargo)
# The audio decoder decodes Ogg Opus through libopus.
find_package(PkgConfig REQUIRED)
pkg_check_modules(OPUS REQUIRED IMPORTED_TARGET GLOBAL opus)
target_link_libraries(gufo_rust INTERFACE PkgConfig::OPUS)

# A tiny std-using staticlib reports the same standard-library requirements as
# the components. Probe from the source directory so rustup uses our toolchain
# file, with the same rustc that Cargo builds the components with.
set(native_probe "${CMAKE_CURRENT_BINARY_DIR}/native-libs")
file(WRITE "${native_probe}.rs" "pub fn probe() { let _ = std::env::args(); }\n")
execute_process(
  COMMAND "${RUSTC_EXECUTABLE}" --crate-name gufo_native_libs
    --crate-type staticlib --print native-static-libs
    "${native_probe}.rs" -o "${native_probe}${CMAKE_STATIC_LIBRARY_SUFFIX}"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  RESULT_VARIABLE native_probe_status
  OUTPUT_VARIABLE native_probe_stdout
  ERROR_VARIABLE native_probe_stderr)
file(REMOVE "${native_probe}${CMAKE_STATIC_LIBRARY_SUFFIX}")
if(NOT native_probe_status EQUAL 0)
  message(FATAL_ERROR "Rust native-library probe failed: ${native_probe_stderr}")
endif()
string(REGEX MATCH "native-static-libs: ([^\r\n]+)" native_probe_match
  "${native_probe_stdout}${native_probe_stderr}")
if(NOT native_probe_match)
  message(FATAL_ERROR "rustc did not report native-static-libs")
endif()
separate_arguments(native_probe_libs NATIVE_COMMAND "${CMAKE_MATCH_1}")
set(rust_native_libs "")
foreach(lib IN LISTS native_probe_libs)
  # Linker directives such as /defaultlib:msvcrt are embedded in Rust's
  # objects; MSVC supplies the dynamic CRT they name.
  if(lib MATCHES "^[-/]" AND NOT lib MATCHES "^-l")
    continue()
  endif()
  string(REGEX REPLACE "^-l" "" lib "${lib}")
  string(REGEX REPLACE "\\.lib$" "" lib "${lib}")
  list(APPEND rust_native_libs "${lib}")
endforeach()
list(REMOVE_DUPLICATES rust_native_libs)
if(NOT rust_native_libs)
  message(FATAL_ERROR "rustc reported no native-static-libs")
endif()
# cmake/TargetGraph.cmake classifies these as system libraries.
set(GUFO_RUST_LIBS ${rust_native_libs} PARENT_SCOPE)
target_link_libraries(gufo_rust INTERFACE ${rust_native_libs})
