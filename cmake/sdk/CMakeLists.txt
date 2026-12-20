# Gufo extension SDK: builds extensions as modules for the one gufo build that
# installed this SDK. `gufo extension install` drives it:
#
#   cmake -S <sdk> -B <build> -C <sdk>/profile.cmake \
#     -DGUFO_EXTENSION_DIRS=<extension source> -DGUFO_EXTENSION_MODULES=<name>
#
# The profile pins the host's compilers, flags and dependency prefixes; the
# configure step fails when the resulting build identity differs from the
# host's, before anything is compiled.
cmake_minimum_required(VERSION 3.27)
if(NOT DEFINED GUFO_SDK_BUILD_ID)
  message(FATAL_ERROR "configure the Gufo extension SDK with -C <sdk>/profile.cmake")
endif()
project(gufo_extension_module LANGUAGES C CXX)
# Nix's compiler wrapper drops -march=native (any -m*=native) while this is set,
# as in `nix develop`. A module builds for the machine that loads it: say so
# here rather than in one compiler line among thousands (#1998).
if("$ENV{NIX_ENFORCE_NO_NATIVE}" STREQUAL "1")
  message(WARNING "NIX_ENFORCE_NO_NATIVE=1 is set: Nix's compiler wrapper drops "
    "-march=native and other -m*=native flags from this extension's build. Unset "
    "it before `gufo extension install` to build for this CPU.")
endif()
if(WIN32)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN PSAPI_VERSION=2)
endif()
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(BUILD_TESTING OFF CACHE BOOL "Extension tests build with a Gufo checkout" FORCE)
if(GUFO_SDK_PKG_CONFIG_PATH)
  set(ENV{PKG_CONFIG_PATH} "${GUFO_SDK_PKG_CONFIG_PATH}")
endif()
# Linux libstdc++ must be parsed before HIP defines its __noinline__ macro.
if(NOT WIN32)
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include \"${CMAKE_CURRENT_LIST_DIR}/support/libstdcxx_noinline.hpp\">")
endif()

# The dependencies the gufo build offers extensions. Only the toolchain and the
# libraries behind the public link contracts are required.
find_package(Threads REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc i18n)
foreach(package ZLIB OpenMP)
  find_package(${package} QUIET)
endforeach()
# Extension-only libraries come from each extension's manifest `packages`.
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(WEBP QUIET IMPORTED_TARGET libwebp)
endif()

include(${CMAKE_CURRENT_LIST_DIR}/cmake/GufoExtensionDiscovery.cmake)
# The extensions built into the host, before discovery checks `depends`.
include(${CMAKE_CURRENT_LIST_DIR}/host-extensions.cmake)
gufo_discover_extensions()
if(EXISTS /opt/rocm)
  list(APPEND CMAKE_SYSTEM_PREFIX_PATH /opt/rocm)
endif()
if(ENGINE_ENABLE_HIP)
  enable_language(HIP)
  if(WIN32)
    string(REPLACE "/Fo<OBJECT>" "-o <OBJECT>" CMAKE_HIP_COMPILE_OBJECT
      "${CMAKE_HIP_COMPILE_OBJECT}")
  endif()
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  find_package(hipblaslt REQUIRED)
  find_package(rocblas REQUIRED)
  find_package(rocm-core CONFIG QUIET)
  find_path(HIPCUB_INCLUDE_DIR hipcub/hipcub.hpp REQUIRED)
  find_path(ROCPRIM_INCLUDE_DIR rocprim/rocprim.hpp REQUIRED)
  find_path(ROCWMMA_INCLUDE_DIR rocwmma/rocwmma.hpp REQUIRED)
  # Outside a development shell nothing exports the device library path.
  if(GUFO_SDK_HIP_DEVICE_LIB_PATH AND NOT DEFINED ENV{HIP_DEVICE_LIB_PATH})
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:HIP>:--rocm-device-lib-path=${GUFO_SDK_HIP_DEVICE_LIB_PATH}>")
  endif()
endif()
if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  # As in the gufo build: lld-link skips the clang-cl runtime selection.
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /clang:-print-runtime-dir
    OUTPUT_VARIABLE clang_rt_dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(EXISTS "${clang_rt_dir}/clang_rt.builtins-x86_64.lib")
    add_link_options("${clang_rt_dir}/clang_rt.builtins-x86_64.lib")
  endif()
endif()
if(GUFO_ENABLE_WARNINGS)
  if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    add_compile_options(/W4)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
  endif()
endif()
if(GUFO_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

# The public link contracts carry headers only: the loading gufo executable
# supplies every implementation.
set(generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
include(${CMAKE_CURRENT_LIST_DIR}/cmake/GufoExtensionVersion.cmake)
configure_file("${CMAKE_CURRENT_LIST_DIR}/cmake/GufoExtensionVersion.hpp.in"
  "${generated}/gufo/ext/detail/api_version.hpp" @ONLY)
add_library(gufo_ext_runtime INTERFACE)
# public-include holds only stubs that reject the old src/ spelling of
# internal headers; the headers themselves are under include/gufo/ext/internal.
target_include_directories(gufo_ext_runtime INTERFACE
  "${CMAKE_CURRENT_LIST_DIR}/include" "${CMAKE_CURRENT_LIST_DIR}/public-include"
  "${generated}")
target_compile_features(gufo_ext_runtime INTERFACE cxx_std_20)
add_library(gufo_ext_core INTERFACE)
add_library(gufo_ext_cache INTERFACE)
if(ENGINE_ENABLE_HIP)
  add_library(gufo_ext_hip INTERFACE)
  target_compile_definitions(gufo_ext_hip INTERFACE ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_ext_hip SYSTEM INTERFACE
    ${HIPCUB_INCLUDE_DIR} ${ROCPRIM_INCLUDE_DIR})
  # `hip_utils.hpp` in the public surface includes hipBLAS.
  target_link_libraries(gufo_ext_hip INTERFACE hip::host roc::hipblas)
endif()

if(NOT WIN32)
  # The experimental Qwen family library: like gufo_ext_core, its headers come
  # with gufo_ext_runtime and its code from the gufo executable.
  add_library(gufo_qwen_family INTERFACE)
  add_library(gufo::qwen_family ALIAS gufo_qwen_family)
endif()

if(WIN32)
  # Windows modules import the host services from gufo's import library.
  add_library(gufo_host_import UNKNOWN IMPORTED)
  set_target_properties(gufo_host_import PROPERTIES
    IMPORTED_LOCATION "${CMAKE_CURRENT_LIST_DIR}/lib/gufo.lib")
  set(GUFO_EXTENSION_MODULE_HOST gufo_host_import)
endif()
if(NOT GUFO_EXTENSION_MODULES)
  message(FATAL_ERROR "GUFO_EXTENSION_MODULES names the extensions to build")
endif()
set(GUFO_SURFACE_DIGESTS "${CMAKE_CURRENT_LIST_DIR}/surface-digests.txt")
gufo_extension_build_id(build_id)
if(NOT build_id STREQUAL GUFO_SDK_BUILD_ID)
  # Name the entries that differ, such as a compiler version, so the reader
  # sees what to install without comparing the two files. Characters that
  # CMake lists treat specially (; [ ] \) are encoded while the lines are
  # split, then restored for the message.
  set(keys "")
  foreach(side here sdk)
    if(side STREQUAL here)
      file(READ "${CMAKE_BINARY_DIR}/extension-build-id.txt" text)
    else()
      file(READ "${CMAKE_CURRENT_LIST_DIR}/extension-build-id.txt" text)
    endif()
    string(REPLACE "\\" "<gufo-bs>" text "${text}")
    string(REPLACE ";" "<gufo-sc>" text "${text}")
    string(REPLACE "[" "<gufo-lb>" text "${text}")
    string(REPLACE "]" "<gufo-rb>" text "${text}")
    string(REPLACE "\n" ";" lines "${text}")
    foreach(line IN LISTS lines)
      if(line MATCHES "^([^=]+)=(.*)$")
        set("gufo_id_${side}_${CMAKE_MATCH_1}" "${CMAKE_MATCH_2}")
        list(APPEND keys "${CMAKE_MATCH_1}")
      endif()
    endforeach()
  endforeach()
  list(REMOVE_DUPLICATES keys)
  set(differences "")
  foreach(key IN LISTS keys)
    foreach(side here sdk)
      if(DEFINED "gufo_id_${side}_${key}")
        set(${side}_value "${gufo_id_${side}_${key}}")
      else()
        set(${side}_value "(unset)")
      endif()
    endforeach()
    if(NOT here_value STREQUAL sdk_value)
      string(APPEND differences "\n  ${key}: gufo ${sdk_value}, here ${here_value}")
    endif()
  endforeach()
  string(REPLACE "<gufo-bs>" "\\" differences "${differences}")
  string(REPLACE "<gufo-sc>" ";" differences "${differences}")
  string(REPLACE "<gufo-lb>" "[" differences "${differences}")
  string(REPLACE "<gufo-rb>" "]" differences "${differences}")
  message(FATAL_ERROR "this toolchain does not match the gufo build that "
    "installed this SDK: build identity ${build_id}, gufo ${GUFO_SDK_BUILD_ID}."
    "${differences}\n"
    "Compare ${CMAKE_BINARY_DIR}/extension-build-id.txt with "
    "${CMAKE_CURRENT_LIST_DIR}/extension-build-id.txt.")
endif()
gufo_build_discovered_extensions()
gufo_extension_modules(EXTENSIONS ${GUFO_EXTENSION_MODULES})
