cmake_minimum_required(VERSION 3.21)
project(gufo LANGUAGES C CXX)
# Production remains Linux x86-64 on an AMD RDNA 3.5 GPU (gfx1151 Strix Halo
# or gfx1150 Strix Point); Windows x86-64 is a supported native build target
# sharing the same source tree.
if (NOT (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_SYSTEM_NAME STREQUAL "Windows")
    OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  message(FATAL_ERROR "Gufo requires Linux or Windows on x86-64 with an AMD RDNA 3.5 GPU (gfx1151 Strix Halo or gfx1150 Strix Point)")
endif()
if (WIN32)
  # Declared before any subdirectory: windows.h must never define the
  # min/max macros that break std::min/std::max and rocPRIM device headers.
  # PSAPI_VERSION=2 resolves GetProcessMemoryInfo through kernel32 directly.
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN PSAPI_VERSION=2)
endif()
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
option(BUILD_TESTING "Build correctness tests" OFF)
option(GUFO_BUILD_TOOLS "Build development benchmarks and tuning tools" OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(GUFO_RELEASE_VERSION "development" CACHE STRING "Gufo release version")
set(GUFO_REVISION "unknown" CACHE STRING "Gufo source revision")
include_directories(${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)

# Reuse the compiler cache whenever it is installed, as the CPU check
# derivations do. HIP kernels stay uncached: hipcc drive files and bitcode
# paths need their own hit-rate measurement before they join the cache.
include(cmake/CompilerCache.cmake)

# Windows host checks build only the OS leaves, the CPU cache library with the
# Rust components it uses, and their portable tests. The rest of the tree
# targets Linux only.
option(GUFO_PLATFORM_ONLY
  "Build only the platform leaves, the CPU cache and their portable tests" OFF)
if (GUFO_PLATFORM_ONLY)
  find_package(Threads REQUIRED)
  if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    add_compile_options(/W4 /UNDEBUG)
  else()
    add_compile_options(-Wall -Wextra -Wpedantic -UNDEBUG)
  endif()
  add_subdirectory(src/platform/os)
  add_subdirectory(src/platform/ffi/rust_bundle)
  add_subdirectory(src/runtime/cache)
  include(CTest)
  if (BUILD_TESTING)
    if (NOT WIN32)
      find_package(Python3 REQUIRED COMPONENTS Interpreter)
    endif()
    include(cmake/PlatformTests.cmake)
    add_subdirectory(tests/runtime/cache)
  endif()
  return()
endif()
# Linux libstdc++ must be parsed before HIP defines its __noinline__ macro.
if (NOT WIN32)
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include \"${CMAKE_SOURCE_DIR}/src/runtime/hip/libstdcxx_noinline.hpp\">")
endif()
find_package(ICU REQUIRED COMPONENTS uc i18n)
find_package(Threads REQUIRED)
if (WIN32)
  # Windows has no system pkg-config; locate the pkgconf tool vcpkg installs.
  # .pc files resolve via CMAKE_PREFIX_PATH, which the vcpkg toolchain already
  # points at the manifest install tree.
  find_program(PKG_CONFIG_EXECUTABLE pkgconf REQUIRED
    HINTS "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/tools/pkgconf")
endif()
find_package(PkgConfig REQUIRED)
pkg_check_modules(WEBP REQUIRED IMPORTED_TARGET libwebp)
# Extension-only libraries come from each selected extension's manifest
# `packages` (gufo_build_discovered_extensions).
# The NPU runtime only needs XRT's coreutil library. Import it directly:
# XRT's package config validates every exported target, including optional
# static OpenCL libraries that may not be installed. On Windows, use XRT from
# C:\xrt; do not set XILINX_XRT there because the NPU driver supplies XRT.
set(_GUFO_XRT_PREFIXES /opt/xilinx/xrt C:/xrt/xrt_sdk/xrt)
if(XRT_DIR)
  get_filename_component(_GUFO_XRT_CONFIG_PREFIX "${XRT_DIR}/../../.." ABSOLUTE)
  list(PREPEND _GUFO_XRT_PREFIXES "${_GUFO_XRT_CONFIG_PREFIX}")
endif()
if(DEFINED ENV{XILINX_XRT} AND NOT "$ENV{XILINX_XRT}" STREQUAL "")
  list(PREPEND _GUFO_XRT_PREFIXES "$ENV{XILINX_XRT}")
endif()
find_path(GUFO_XRT_INCLUDE_DIR NAMES xrt/xrt_bo.h
  HINTS ${_GUFO_XRT_PREFIXES} PATH_SUFFIXES include REQUIRED)
if(WIN32)
  find_library(GUFO_XRT_COREUTIL_LIBRARY NAMES xrt_coreutil
    HINTS ${_GUFO_XRT_PREFIXES} PATH_SUFFIXES lib lib64 REQUIRED)
  add_library(XRT::xrt_coreutil UNKNOWN IMPORTED)
else()
  # Production XRT is dynamically linked; do not fall back to a static archive.
  set(_GUFO_SAVED_FIND_LIBRARY_SUFFIXES "${CMAKE_FIND_LIBRARY_SUFFIXES}")
  set(CMAKE_FIND_LIBRARY_SUFFIXES .so)
  find_library(GUFO_XRT_COREUTIL_LIBRARY NAMES xrt_coreutil
    HINTS ${_GUFO_XRT_PREFIXES} PATH_SUFFIXES lib lib64 REQUIRED)
  set(CMAKE_FIND_LIBRARY_SUFFIXES "${_GUFO_SAVED_FIND_LIBRARY_SUFFIXES}")
  unset(_GUFO_SAVED_FIND_LIBRARY_SUFFIXES)
  add_library(XRT::xrt_coreutil SHARED IMPORTED)
endif()
set_target_properties(XRT::xrt_coreutil PROPERTIES
  IMPORTED_LOCATION "${GUFO_XRT_COREUTIL_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${GUFO_XRT_INCLUDE_DIR}")
if(NOT WIN32)
  # XRT's public headers include <uuid/uuid.h>. Publish libuuid's header and
  # library directories with the target so compilers that do not inherit the
  # Nix wrapper's include and library flags (hipcc as CMAKE_CXX_COMPILER) find
  # them too. CMake drops either directory where the compiler already
  # searches it implicitly.
  find_path(GUFO_UUID_INCLUDE_DIR NAMES uuid/uuid.h REQUIRED)
  find_library(GUFO_UUID_LIBRARY NAMES uuid REQUIRED)
  get_filename_component(_GUFO_UUID_LIBRARY_DIR "${GUFO_UUID_LIBRARY}"
    DIRECTORY)
  set_property(TARGET XRT::xrt_coreutil APPEND PROPERTY
    INTERFACE_INCLUDE_DIRECTORIES "${GUFO_UUID_INCLUDE_DIR}")
  set_property(TARGET XRT::xrt_coreutil PROPERTY
    INTERFACE_LINK_DIRECTORIES "${_GUFO_UUID_LIBRARY_DIR}")
  set_property(TARGET XRT::xrt_coreutil PROPERTY INTERFACE_LINK_LIBRARIES uuid)
  unset(_GUFO_UUID_LIBRARY_DIR)
endif()
unset(_GUFO_XRT_PREFIXES)
unset(_GUFO_XRT_CONFIG_PREFIX)
set(GUFO_FFMPEG_EXECUTABLE "ffmpeg" CACHE STRING
  "FFmpeg executable used for generated media")
set(GUFO_FFPROBE_EXECUTABLE "ffprobe" CACHE STRING
  "FFprobe executable used to validate generated media")

# clang-cl (Windows) ignores GCC-style driver options such as -ffast-math,
# -ffp-contract=off or -fno-slp-vectorize; its only diagnostic is a
# -Wunknown-argument warning. It also leaves a plain -O3 unused: since clang 24
# (ROCm 10.1) HIP device code then gets no optimisation level at all. Prefix such
# options with ${GUFO_CLANG_OPTION} so they reach clang on both platforms.
if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
    AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  set(GUFO_CLANG_OPTION "/clang:")
else()
  set(GUFO_CLANG_OPTION "")
endif()

# CPU-only builds exist for host checks; production targets RDNA 3.5 APUs.
# gfx1151 is Strix Halo (Radeon 8060S/8050S), gfx1150 is Strix Point
# (Radeon 890M). Both are Wave32 with the same instructions, but gfx1151 has
# 1536 VGPRs per SIMD and gfx1150 1024, so each part needs its own code
# object. A list of both builds one binary that runs on either: the HIP
# runtime loads the code object of the GPU it finds.
option(ENGINE_ENABLE_HIP "Build the RDNA 3.5 HIP backend" ON)
option(GUFO_CCACHE_HIP "Compile HIP sources through ccache too (Linux; Windows always does)" OFF)
include(cmake/GufoExtensionDiscovery.cmake)
gufo_discover_extensions()
set(CMAKE_HIP_ARCHITECTURES gfx1151 CACHE STRING
  "HIP architectures: gfx1151 (Strix Halo), gfx1150 (Strix Point), or both")
if (ENGINE_ENABLE_HIP)
  set(gufo_hip_architectures_ok TRUE)
  if (CMAKE_HIP_ARCHITECTURES STREQUAL "")
    set(gufo_hip_architectures_ok FALSE)
  endif()
  foreach(gufo_hip_architecture IN LISTS CMAKE_HIP_ARCHITECTURES)
    if (NOT gufo_hip_architecture MATCHES "^gfx115[01]$")
      set(gufo_hip_architectures_ok FALSE)
    endif()
  endforeach()
  if (NOT gufo_hip_architectures_ok)
    message(FATAL_ERROR
      "Gufo kernels require CMAKE_HIP_ARCHITECTURES to list gfx1151 (Strix "
      "Halo), gfx1150 (Strix Point) or both; got '${CMAKE_HIP_ARCHITECTURES}'")
  endif()
endif()
# Standard ROCm installations; custom prefixes use CMAKE_PREFIX_PATH. As a
# system prefix /opt/rocm is searched after CMAKE_PREFIX_PATH in the
# environment, so a development shell's ROCm wins over the host's.
if (EXISTS /opt/rocm)
  list(APPEND CMAKE_SYSTEM_PREFIX_PATH /opt/rocm)
endif()

if (ENGINE_ENABLE_HIP)
  enable_language(HIP)
  # clang-cl compiles HIP like C++ on Windows, so ccache covers it there,
  # through cmake/hip_ccache_cwd.py: ccache alone compiles every HIP object
  # uncached (/clang: options), and its /Fo would race (see below). Depend
  # mode takes the headers from /showIncludes, which lists the device pass's
  # too: the direct and preprocessed modes miss a header only the device pass
  # includes and reuse a stale object. An empty base_dir keeps the absolute
  # paths of a build without ccache: device code embeds __FILE__.
  if (GUFO_CCACHE_CLANG_CL)
    find_package(Python3 COMPONENTS Interpreter)
    if (Python3_Interpreter_FOUND)
      set(gufo_hip_ccache_cwd ON)
      set(CMAKE_HIP_COMPILER_LAUNCHER "${Python3_EXECUTABLE}" -I
        "${PROJECT_SOURCE_DIR}/cmake/hip_ccache_cwd.py" "${GUFO_CCACHE_PROGRAM}"
        depend_mode=true base_dir=)
    else()
      set(CMAKE_HIP_COMPILER_LAUNCHER "${GUFO_CCACHE_PROGRAM}")
    endif()
    set(CMAKE_DEPFILE_FLAGS_HIP "/showIncludes")
    set(CMAKE_HIP_DEPFILE_FORMAT msvc)
    message(STATUS "gufo: compiling HIP through ${GUFO_CCACHE_PROGRAM}")
  elseif (GUFO_CCACHE_HIP AND GUFO_CCACHE_PROGRAM)
    # Elsewhere ccache sees only the host pass of a HIP compile: a change to
    # a header that only the device pass includes would reuse a stale
    # object. cmake/hip_ccache_device.py adds each GPU target's preprocessed
    # device pass to the key. Off by default; the Nix package turns it on
    # where CI provides a compiler cache.
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(CMAKE_HIP_COMPILER_LAUNCHER "${Python3_EXECUTABLE}" -I
      "${PROJECT_SOURCE_DIR}/cmake/hip_ccache_device.py" "${GUFO_CCACHE_PROGRAM}")
    message(STATUS "gufo: compiling HIP through ${GUFO_CCACHE_PROGRAM} (device pass keyed)")
  endif()
  # clang-cl maps the MSVC RelWithDebInfo /Ob1 to -finline-hint-functions for
  # the device compile too, which marks every __device__ helper without
  # inline/__forceinline__ noinline: the kernels then call them. Linux builds
  # inline them; /Ob2 restores the normal inliner for HIP sources.
  if (WIN32)
    string(REPLACE "/Ob1" "/Ob2" CMAKE_HIP_FLAGS_RELWITHDEBINFO
      "${CMAKE_HIP_FLAGS_RELWITHDEBINFO}")
    string(REPLACE "/Ob1" "/Ob2" CMAKE_HIP_FLAGS_MINSIZEREL
      "${CMAKE_HIP_FLAGS_MINSIZEREL}")
    # Since clang 24 (ROCm 10.1) clang-cl's /O2 no longer reaches the device
    # compile, so HIP sources without their own level build device code at
    # -O0. /clang:-O3 is what /O2 already means to clang and reaches both
    # compiles.
    string(REPLACE "/O2" "/O2 /clang:-O3" CMAKE_HIP_FLAGS_RELWITHDEBINFO
      "${CMAKE_HIP_FLAGS_RELWITHDEBINFO}")
    string(REPLACE "/O2" "/O2 /clang:-O3" CMAKE_HIP_FLAGS_RELEASE
      "${CMAKE_HIP_FLAGS_RELEASE}")
    # Under /Fo, clang-cl writes the device image and .hipfb into the build
    # directory named after the source, so same-named sources race and can
    # swap device code in parallel builds. -o keeps them in unique temp files
    # and is still recognised by ccache.
    string(REPLACE "/Fo<OBJECT>" "-o <OBJECT>" CMAKE_HIP_COMPILE_OBJECT
      "${CMAKE_HIP_COMPILE_OBJECT}")
    # ccache hands clang-cl the object as /Fo again, so its launcher compiles
    # each object from a directory of its own, given absolute paths.
    if (gufo_hip_ccache_cwd)
      string(REPLACE "-o <OBJECT>" "-o ${CMAKE_BINARY_DIR}/<OBJECT>"
        CMAKE_HIP_COMPILE_OBJECT "${CMAKE_HIP_COMPILE_OBJECT}")
      string(REPLACE "/Fd<TARGET_COMPILE_PDB>" "/Fd${CMAKE_BINARY_DIR}/<TARGET_COMPILE_PDB>"
        CMAKE_HIP_COMPILE_OBJECT "${CMAKE_HIP_COMPILE_OBJECT}")
    endif()
  endif()
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  find_package(hipblaslt REQUIRED)
  find_package(rocblas REQUIRED)
  find_package(rocm-core CONFIG QUIET)
  find_path(HIPCUB_INCLUDE_DIR hipcub/hipcub.hpp REQUIRED)
  find_path(ROCPRIM_INCLUDE_DIR rocprim/rocprim.hpp REQUIRED)
  find_path(ROCWMMA_INCLUDE_DIR rocwmma/rocwmma.hpp REQUIRED)
  message(STATUS "gufo: HIP target ${CMAKE_HIP_ARCHITECTURES}")
  # Store each offload bundle zstd-compressed; the HIP runtime inflates a
  # code object when it loads it. Not every HIP compiler compresses by
  # default (the /opt/rocm and Windows SDK clang do not).
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}--offload-compress>")
  # DWARF in GPU code objects serves rocgdb and source-level GPU profiles,
  # and is most of the device code. Shipped builds (the release presets and
  # the Nix package) turn it off; development builds keep it. It is appended
  # to the compile rule, after the per-source options, some of which ask for
  # line tables. Host debug information is unchanged.
  option(GUFO_DEVICE_DEBUG_INFO "Keep debug information in GPU code objects" ON)
  if (NOT GUFO_DEVICE_DEBUG_INFO)
    string(APPEND CMAKE_HIP_COMPILE_OBJECT
      " ${GUFO_CLANG_OPTION}-Xarch_device ${GUFO_CLANG_OPTION}-g0")
  endif()
  if (WIN32)
    # The AMD driver installs an older amdhip64 into System32 that shadows
    # the TheRock runtime on the DLL search path; executables must carry the
    # matching runtime beside them (the exe directory precedes System32).
    # ROCM_PATH comes from cmake/toolchains/windows-therock.cmake (HIP_PATH).
    if (NOT EXISTS "${ROCM_PATH}/bin/amdhip64_7.dll")
      message(FATAL_ERROR "No HIP runtime under ROCM_PATH=${ROCM_PATH}/bin")
    endif()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
  endif()
endif()

# Copies the HIP runtime DLLs the target imports, with what those open
# themselves (tools/ci/vendor-runtime-loads.json: comgr, the rocBLAS and
# hipBLASLt kernel directories), beside it. Computed from the import tables
# by tools/windows/stage_bundle.py, as the Windows packages are.
function(gufo_stage_hip_runtime target)
  if (ENGINE_ENABLE_HIP AND WIN32)
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND "${Python3_EXECUTABLE}" -I
              "${PROJECT_SOURCE_DIR}/tools/windows/stage_bundle.py" --build-tree
              --root "$<TARGET_FILE:${target}>" --search "${ROCM_PATH}/bin"
              --output "$<TARGET_FILE_DIR:${target}>"
      VERBATIM)
  endif()
endfunction()



# Compiler warnings and sanitizers
option(GUFO_ENABLE_WARNINGS "Enable compiler warnings" ON)
option(GUFO_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if (GUFO_ENABLE_WARNINGS)
  # clang-cl interprets -Wall as /Wall, enabling compatibility warnings and
  # diagnostics in SDK headers. Use the frontend's normal warning level.
  if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    add_compile_options(/W4)
  elseif (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
  endif()
endif()

if (GUFO_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

# Build-tree and binary size on Linux. Compilers and linkers write their
# debug sections compressed: zlib, which every gdb, perf, rocgdb and binutils
# reads (the Nix binutils cannot read zstd; zstd would save about 1%).
# Only host code: device DWARF stays plain for the GPU debugger, and the
# offload bundle around it is compressed already. Static libraries are thin
# archives that reference their objects instead of copying them; none is
# installed. Each function and object gets its own section, so the linker
# drops the unreferenced ones, and lld folds identical functions whose
# address is never taken (--icf=safe).
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
  include(CheckCompilerFlag)
  include(CheckLinkerFlag)
  get_property(gufo_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
  foreach(lang IN ITEMS C CXX HIP)
    if (NOT lang IN_LIST gufo_languages)
      continue()
    endif()
    set(CMAKE_${lang}_ARCHIVE_CREATE "<CMAKE_AR> qcT <TARGET> <LINK_FLAGS> <OBJECTS>")
    set(CMAKE_${lang}_ARCHIVE_APPEND "<CMAKE_AR> qT <TARGET> <LINK_FLAGS> <OBJECTS>")
    if (lang STREQUAL "HIP")
      set(gufo_host_only -Xarch_host)
    else()
      set(gufo_host_only "")
    endif()
    set(gufo_size_options
      ${gufo_host_only} -ffunction-sections ${gufo_host_only} -fdata-sections)
    check_compiler_flag(${lang} -gz=zlib GUFO_${lang}_GZ_ZLIB)
    if (GUFO_${lang}_GZ_ZLIB)
      list(APPEND gufo_size_options ${gufo_host_only} -gz=zlib)
    endif()
    add_compile_options("$<$<COMPILE_LANGUAGE:${lang}>:${gufo_size_options}>")
    check_linker_flag(${lang} "LINKER:--compress-debug-sections=zlib" GUFO_${lang}_LINK_ZLIB)
    if (GUFO_${lang}_LINK_ZLIB)
      add_link_options("$<$<LINK_LANGUAGE:${lang}>:LINKER:--compress-debug-sections=zlib>")
    endif()
    add_link_options("$<$<LINK_LANGUAGE:${lang}>:LINKER:--gc-sections>")
    check_linker_flag(${lang} "LINKER:--icf=safe" GUFO_${lang}_LINK_ICF)
    if (GUFO_${lang}_LINK_ICF)
      add_link_options("$<$<LINK_LANGUAGE:${lang}>:LINKER:--icf=safe>")
    endif()
  endforeach()
elseif (WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
        AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  # /DEBUG (RelWithDebInfo) turns lld-link's /OPT:REF and /OPT:ICF off;
  # restore them, folding only functions whose address is never taken.
  add_link_options("$<$<NOT:$<CONFIG:Debug>>:LINKER:/OPT:REF,/OPT:SAFEICF>")
endif()

if (WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  # CMake drives lld-link directly, which skips the clang-cl driver and its
  # runtime selection. Code using __builtin_cpu_supports (the disk CRC
  # dispatch) needs the builtins' __cpu_model at link time.
  # Ask the compiler in use for its runtime directory.
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /clang:-print-runtime-dir
                  OUTPUT_VARIABLE GUFO_CLANG_RT_DIR
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  set(GUFO_CLANG_RT_BUILTINS
      "${GUFO_CLANG_RT_DIR}/clang_rt.builtins-x86_64.lib")
  if (EXISTS "${GUFO_CLANG_RT_BUILTINS}")
    add_link_options("${GUFO_CLANG_RT_BUILTINS}")
  else()
    message(WARNING "clang_rt.builtins not found under '${GUFO_CLANG_RT_DIR}'")
  endif()
  if (ENGINE_ENABLE_HIP)
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /clang:-print-resource-dir
                    OUTPUT_VARIABLE GUFO_CLANG_RESOURCE_DIR
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    set(GUFO_HIP_CMATH "${GUFO_CLANG_RESOURCE_DIR}/include/__clang_hip_cmath.h")
    if (EXISTS "${GUFO_HIP_CMATH}")
      file(READ "${GUFO_HIP_CMATH}" GUFO_HIP_CMATH_CONTENT)
      if (NOT GUFO_HIP_CMATH_CONTENT MATCHES "GUFO_MSVC_CMATH_PATCH")
        message(FATAL_ERROR
          "TheRock HIP math headers are not patched for MSVC 14.40+; run: "
          "python tools/windows/patch_sdk_math.py")
      endif()
    endif()
  endif()
endif()

add_subdirectory(src/runtime/cache)
add_subdirectory(src/runtime/sched)
add_subdirectory(src/runtime/mem)

if (ENGINE_ENABLE_HIP)
  add_library(gufo_mem_hip STATIC src/runtime/hip/address_space.cpp
    src/runtime/hip/state_page_pool.cpp
    src/runtime/hip/state_lendable_range.cpp src/runtime/hip/state_region.cpp
    src/runtime/hip/state_shared_page.cpp src/runtime/hip/scratch_arena.cpp
    src/runtime/hip/session_state.cpp src/runtime/hip/remap_barrier_device.cpp)
  target_link_libraries(gufo_mem_hip PUBLIC gufo_mem hip::host Threads::Threads)
  # SessionState places fixed buffers like other session state
  # (src/runtime/hip/managed_alloc.hpp, HIP builds only).
  target_compile_definitions(gufo_mem_hip PRIVATE ENGINE_ENABLE_HIP=1)
  if (BUILD_TESTING)
    target_compile_options(gufo_mem_hip PRIVATE -UNDEBUG)
  endif()
  add_library(gufo_hip_host STATIC src/runtime/hip/host_allocations.cpp)
  target_link_libraries(gufo_hip_host PUBLIC hip::host gufo_platform gufo_mem_hip)
  # HIP loads ROCr through libamdhip64's own RUNPATH, so a build tree runs
  # the unpatched runtime unless LD_LIBRARY_PATH names the patched one (the
  # Nix package wraps `gufo` for this). With GUFO_ROCR_LIBRARY_DIR (the Nix
  # shells export it) every HIP binary links that ROCr directly: the loader
  # maps it first and HIP reuses it, one soname per process.
  set(GUFO_ROCR_LIBRARY_DIR "" CACHE PATH
      "ROCr runtime directory HIP binaries load (empty: HIP's own)")
  set(gufo_rocr_dir "${GUFO_ROCR_LIBRARY_DIR}")
  if (NOT gufo_rocr_dir AND DEFINED ENV{GUFO_ROCR_LIBRARY_DIR})
    set(gufo_rocr_dir "$ENV{GUFO_ROCR_LIBRARY_DIR}")
  endif()
  if (gufo_rocr_dir AND NOT WIN32)
    find_library(GUFO_ROCR_LIBRARY hsa-runtime64 PATHS "${gufo_rocr_dir}"
                 NO_DEFAULT_PATH NO_CACHE REQUIRED)
    target_link_libraries(gufo_hip_host PUBLIC
                          "${GUFO_ROCR_LIBRARY}")
    message(STATUS "gufo: ROCr runtime ${GUFO_ROCR_LIBRARY}")
  endif()
  target_include_directories(gufo_hip_host PUBLIC ${PROJECT_SOURCE_DIR})
  add_library(gufo_cache_hip STATIC
    src/runtime/hip/committed_backing.cpp
    src/runtime/hip/component_cache_resources.cpp
    "$<$<NOT:$<PLATFORM_ID:Windows>>:${PROJECT_SOURCE_DIR}/src/runtime/hip/copy_engine.cpp>"
    "$<$<PLATFORM_ID:Windows>:${PROJECT_SOURCE_DIR}/src/runtime/hip/copy_engine_windows.cpp>"
    src/runtime/hip/snapshot_copy.hip
    src/runtime/hip/transfer_pool.cpp)
  target_link_libraries(gufo_cache_hip PUBLIC gufo_cache gufo_hip_host hip::host)
  # The copy engine resolves ROCr's functions from the runtime HIP loaded, so
  # it needs only the headers.
  if (NOT WIN32 AND TARGET hsa-runtime64::hsa-runtime64)
    target_include_directories(gufo_cache_hip PRIVATE
      $<TARGET_PROPERTY:hsa-runtime64::hsa-runtime64,INTERFACE_INCLUDE_DIRECTORIES>)
  endif()
  if (BUILD_TESTING)
    target_compile_options(gufo_cache_hip PRIVATE -UNDEBUG)
  endif()
  if (GUFO_BUILD_TOOLS)
    add_executable(cache_idle_spill_bench tests/runtime/cache/idle_spill_bench.cpp)
    target_link_libraries(cache_idle_spill_bench PRIVATE gufo_cache_hip)
    add_executable(cache_backing_bench tests/runtime/cache/backing_bench.cpp)
    target_link_libraries(cache_backing_bench PRIVATE gufo_cache_hip)
    add_executable(cache_streaming_bench tests/runtime/cache/streaming_bench.cpp)
    target_link_libraries(cache_streaming_bench PRIVATE gufo_cache_hip)
  endif()
  # Experimental: streams mixture-of-experts weights from files into a bounded
  # device cache for extensions (include/gufo/ext/experimental/expert_stream.hpp).
  add_library(gufo_expert_stream_hip STATIC
    src/runtime/hip/expert_stream/file_reads.cpp
    src/runtime/hip/expert_stream/store.cpp
    src/runtime/hip/expert_stream/store_setup.cpp)
  target_compile_definitions(gufo_expert_stream_hip PRIVATE _GNU_SOURCE
    ENGINE_ENABLE_HIP=1)
  target_link_libraries(gufo_expert_stream_hip PUBLIC gufo_hip_host
    gufo_platform gufo_logging hip::host Threads::Threads
    PRIVATE gufo_ext_runtime)
endif()

# json::parse (src/formats/json/cpp/json.hpp), which builds its values from the events of
# the Rust parser. The extension host keeps and exports it. The Rust headers
# stay private, since extensions reach this library through gufo_ext_runtime.
add_library(gufo_json STATIC src/formats/json/cpp/json.cpp)
target_link_libraries(gufo_json PRIVATE gufo_rust)
# Test builds check the order of the parser's events.
if (BUILD_TESTING)
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(gufo_json PRIVATE -UNDEBUG)
  elseif (MSVC)
    target_compile_options(gufo_json PRIVATE /UNDEBUG)
  endif()
endif()

# DecodeGzip (src/formats/gzip/cpp/gzip.hpp), one gzip member decoded by the
# Rust decoder: the compressed NPU instruction streams.
add_library(gufo_gzip STATIC src/formats/gzip/cpp/gzip.cpp)
target_include_directories(gufo_gzip PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(gufo_gzip PUBLIC cxx_std_20)
target_link_libraries(gufo_gzip PRIVATE gufo_rust)

# safetensors::Parse (src/formats/safetensors/cpp/safetensors.hpp), which checks headers with the
# Rust reader. The extension host keeps and exports it. The Rust header stays
# private, since extensions reach this library through gufo_ext_runtime.
add_library(gufo_safetensors STATIC src/formats/safetensors/cpp/safetensors.cpp)
target_link_libraries(gufo_safetensors PRIVATE gufo_rust)

add_library(gufo_diagnostics STATIC
  src/runtime/diagnostics/gpu_queues.cpp
  src/runtime/diagnostics/linux_sysfs.cpp
  src/runtime/diagnostics/system_inventory.cpp
  src/runtime/diagnostics/compatibility.cpp
  src/runtime/diagnostics/fingerprint.cpp
  src/runtime/diagnostics/artifact_validator.cpp
  src/runtime/diagnostics/allocation_benchmark.cpp
  src/runtime/diagnostics/bandwidth.cpp
  src/runtime/hip/bandwidth.cpp
  src/runtime/diagnostics/report.cpp
  src/cli/diagnose/diagnose.cpp
)
target_include_directories(gufo_diagnostics PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(gufo_diagnostics PUBLIC gufo_platform gufo_json)
# For the fingerprint's SHA-256 (src/platform/crypto/sha256.hpp).
target_link_libraries(gufo_diagnostics PRIVATE gufo_core)
# The compiler that built this binary, as diagnostics report it ("GCC 16.2.0").
if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(GUFO_CXX_COMPILER "GCC ${CMAKE_CXX_COMPILER_VERSION}")
else()
  set(GUFO_CXX_COMPILER "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
endif()
target_compile_definitions(gufo_diagnostics PRIVATE
  GUFO_REVISION="${GUFO_REVISION}"
  GUFO_CXX_COMPILER="${GUFO_CXX_COMPILER}")

if (ENGINE_ENABLE_HIP)
  target_sources(gufo_diagnostics PRIVATE
    src/runtime/hip/allocation_benchmark.hip)
  target_compile_definitions(gufo_diagnostics PRIVATE ENGINE_ENABLE_HIP=1)
  if (rocm-core_FOUND)
    target_compile_definitions(gufo_diagnostics PRIVATE
      GUFO_ROCM_VERSION="${rocm-core_VERSION}")
  endif()
  target_link_libraries(gufo_diagnostics PRIVATE hip::host roc::hipblas roc::rocblas)
endif()

add_subdirectory(src/platform/os)
add_subdirectory(src/platform/ffi/rust_bundle)
# The in-tree NPU designs, compiled with IRON when available (or prebuilt) and
# installed to share/gufo/npu/<name>, where gufo::npu::FindDesign looks for them.
include(cmake/GufoNpuDesigns.cmake)
include(cmake/GufoNpuDesignList.cmake)
add_subdirectory(src/platform/npu)

add_library(gufo_core STATIC
  src/formats/base64/cpp/base64.cpp
  src/serving/metrics/cpp/metrics.cpp
  src/formats/image/image.cpp
  src/formats/png/cpp/png.cpp
  src/platform/crypto/sha256.cpp
  src/runtime/cache/checkpoint_events.cpp
  src/formats/gguf/cpp/gguf_reader.cpp
  src/formats/gguf/cpp/gguf_identity.cpp
  src/runtime/constraint/json_constraint.cpp
  src/runtime/constraint/json_constraint_forced.cpp
  src/runtime/constraint/json_constraint_reasoning.cpp
  src/runtime/constraint/json_constraint_state.cpp
  src/runtime/constraint/json_tool_syntax.cpp
  src/runtime/constraint/json_tool_tags.cpp
  src/runtime/constraint/json_schema_lexeme.cpp
  src/runtime/constraint/json_schema_regex.cpp
  src/runtime/lora/text_adapter.cpp
  src/runtime/lora/steering.cpp
  src/runtime/lora/adapter.cpp
  src/runtime/sampling/sampling.cpp
  src/runtime/hip/hipblaslt_plan_database.cpp
  src/runtime/quant/ggml_dequant.cpp
  src/runtime/quant/ggml_gemm.cpp
  src/formats/audio_decode/cpp/audio.cpp
)
target_include_directories(gufo_core PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(gufo_core PUBLIC gufo_platform gufo_npu ICU::uc ICU::i18n
  Threads::Threads gufo_json gufo_safetensors gufo_rust PkgConfig::WEBP)

# The TP=2 transport, shared by the families and models that run as a pair.
add_subdirectory(src/runtime/distributed)

# Family libraries come before the model that needs them; they may depend on
# gufo_core and on each other, never on a model directory.
add_subdirectory(src/families/qwen)
# The Qwen family libraries a test or tool links without a Qwen model; they
# build whatever GUFO_EXTENSIONS selects. GUFO_QWEN_LIBRARIES adds the 27B
# model when the qwen extension is selected.
set(GUFO_QWEN_FAMILY_LIBRARIES
  gufo_qwen_config
  gufo_qwen_control_tokens
  gufo_qwen_draft_vocab
  gufo_qwen_hip_common
  gufo_qwen_text
  gufo_qwen_vision)

find_package(OpenMP)
if (OpenMP_CXX_FOUND)
  # FindOpenMP links the runtime only when it can read it from the compiler's
  # link line. It cannot parse hipcc's (as CMAKE_CXX_COMPILER), and then
  # executables linked by the HIP compiler get no OpenMP runtime. Link the
  # runtime the -fopenmp=<runtime> flag names, as the compiler resolves it.
  if (NOT WIN32 AND NOT OpenMP_CXX_LIBRARIES
      AND OpenMP_CXX_FLAGS MATCHES "-fopenmp=(lib[A-Za-z0-9_]+)")
    set(_GUFO_OPENMP_RUNTIME_NAME "${CMAKE_MATCH_1}.so")
    execute_process(
      COMMAND "${CMAKE_CXX_COMPILER}" "-print-file-name=${_GUFO_OPENMP_RUNTIME_NAME}"
      OUTPUT_VARIABLE _GUFO_OPENMP_RUNTIME
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if (IS_ABSOLUTE "${_GUFO_OPENMP_RUNTIME}" AND EXISTS "${_GUFO_OPENMP_RUNTIME}")
      get_filename_component(_GUFO_OPENMP_RUNTIME "${_GUFO_OPENMP_RUNTIME}"
        REALPATH)
      set_property(TARGET OpenMP::OpenMP_CXX APPEND PROPERTY
        INTERFACE_LINK_LIBRARIES "${_GUFO_OPENMP_RUNTIME}")
    else()
      message(WARNING "${CMAKE_CXX_COMPILER} does not locate the OpenMP "
        "runtime ${_GUFO_OPENMP_RUNTIME_NAME}; executables linked by the HIP "
        "compiler may miss it")
    endif()
    unset(_GUFO_OPENMP_RUNTIME)
    unset(_GUFO_OPENMP_RUNTIME_NAME)
  endif()
  target_link_libraries(gufo_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# Timing tool for any configuration, so shipped builds (BUILD_TESTING=OFF,
# unchecked Rust) can be measured with -DGUFO_BUILD_TOOLS=ON:
# sampling_bench [--tokens N] [--reps R] [--vocab V] [--case NAME].
if (GUFO_BUILD_TOOLS)
  add_executable(sampling_bench tests/runtime/sampling/sampling_bench.cpp)
  target_link_libraries(sampling_bench PRIVATE gufo_core)
endif()

if (ENGINE_ENABLE_HIP)
  target_sources(gufo_core PRIVATE
    src/runtime/lora/device_lora.cpp
    src/runtime/lora/low_rank.hip
    src/runtime/lora/steering.hip
    src/runtime/hip/weight_upload.cpp
    src/runtime/speculative/speculative_verifier.cpp
  )
  target_compile_definitions(gufo_core PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_core SYSTEM PRIVATE
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR})
  target_link_libraries(gufo_core PUBLIC gufo_hip_host hip::host roc::hipblas
    roc::hipblaslt roc::rocblas PRIVATE gufo_ext_runtime)
endif()

# The link contracts for extensions. They add no Gufo include path: the headers
# come from the audited public surface of gufo_ext_runtime.
add_library(gufo_ext_core INTERFACE)
target_link_libraries(gufo_ext_core INTERFACE $<LINK_ONLY:gufo_core>)
add_library(gufo_ext_cache INTERFACE)
if (ENGINE_ENABLE_HIP)
  target_link_libraries(gufo_ext_cache INTERFACE $<LINK_ONLY:gufo_cache_hip>)
  add_library(gufo_ext_hip INTERFACE)
  target_compile_definitions(gufo_ext_hip INTERFACE ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_ext_hip SYSTEM INTERFACE
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR})
  # `hip_utils.hpp` in the public surface includes hipBLAS.
  target_link_libraries(gufo_ext_hip INTERFACE $<LINK_ONLY:gufo_hip_host>
    $<LINK_ONLY:gufo_expert_stream_hip> $<LINK_ONLY:gufo_distributed_hip>
    hip::host roc::hipblas)
else()
  target_link_libraries(gufo_ext_cache INTERFACE $<LINK_ONLY:gufo_cache>)
endif()

# The model, comparison and eval tiers that used to be
# object files of gufo_core are separate targets now. They are added here,
# after the warning/sanitizer block, so their sources keep the compile
# environment they had inside gufo_core.
add_subdirectory(src/tooling/logit_compare)

add_library(gufo_llm_cli STATIC
  src/cli/bench/bench.cpp
  src/cli/prompt/prompt.cpp
  src/cli/runner_cli.cpp
  src/cli/provider_options.cpp)
# runner_cli.cpp drives the server backend for runner-only providers.
target_link_libraries(gufo_llm_cli PUBLIC gufo_core gufo_compare gufo_ext_runtime
  gufo_serving)
# The C++ side of the Rust dispatcher's typed requests (include/gufo/cli.h):
# the registry and provider option callbacks and the request conversions
# that the gufo binary and the text command tests share.
add_library(gufo_cli_host STATIC src/cli/cli_host.cpp)
target_link_libraries(gufo_cli_host PUBLIC gufo_llm_cli gufo_ext_runtime
  gufo_rust)

add_subdirectory(src/ext)
# The extension surface includes json::parse and safetensors::Parse; programs
# that link the runtime without gufo_core get them here. Projects that build
# src/ext on its own stay free of Rust.
target_link_libraries(gufo_ext_runtime PUBLIC gufo_json gufo_safetensors)

# TP=2 rank control (Linux only, like TP=2 itself): the authenticated control
# channel between the two ranks and the bulk connection that mirrors rank 0's
# disk cache on rank 1, over TCP or an RDMA queue pair. The wire protocol is
# the Rust tp_wire component in gufo_rust.
if(NOT WIN32)
add_library(gufo_tp_control STATIC src/serving/text/tp_control.cpp
  src/serving/text/tp_bulk.cpp
  src/serving/text/tp_link.cpp)
target_include_directories(gufo_tp_control PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(gufo_tp_control PUBLIC cxx_std_20)
target_link_libraries(gufo_tp_control PUBLIC gufo_core gufo_platform
  gufo_logging gufo_rust Threads::Threads)
endif()
# The text-serving tier the gufo executable used to compile into
# itself. Scheduler, runner pool, component text cache and InferenceBackend
# live here; queueing, retention/admission and API policy stay on this core
# side of the boundary, while models reach execution through gufo_ext_runtime.
add_library(gufo_serving STATIC
  src/serving/text/selection_partitions.cpp
  src/serving/text/text_lora.cpp
  src/serving/text/component_text_cache.cpp
  src/serving/text/device_identity.cpp
  src/serving/text/frontier_text.cpp
  src/serving/text/text_model_runner.cpp
  src/serving/text/text_generation_scheduler.cpp
  src/serving/text/inference_backend.cpp
  src/serving/text/speculative_settings.cpp)
target_link_libraries(gufo_serving PUBLIC gufo_ext_runtime gufo_logging
  gufo_core gufo_cache gufo_sched gufo_mem)
# Rank 1's store of rank 0's cache entries, mirrored over the bulk connection,
# and the executor that replays rank 0's model calls on rank 1's runner.
if(NOT WIN32)
  target_sources(gufo_serving PRIVATE src/serving/text/tp_executor.cpp
    src/serving/text/tp_executor_worker.cpp
    src/serving/text/tp_serve.cpp)
  target_link_libraries(gufo_serving PUBLIC gufo_tp_control gufo_tp_peer_store
    gufo_distributed_host)
  # `gufo serve llm --tp-world-size 2` (inference_backend.cpp,
  # text_serve_launch.cpp).
  target_compile_definitions(gufo_serving PUBLIC GUFO_HAS_TP2=1)
endif()
# The executable's own objects carried production NDEBUG, the test binaries that
# re-compiled these sources forced assertions on. One library can only pick
# one: test builds keep assertions, so a test-preset `gufo` now asserts where it
# previously did not. Production (BUILD_TESTING=OFF) is unchanged.
if (BUILD_TESTING)
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(gufo_serving PRIVATE -UNDEBUG)
  elseif (MSVC)
    target_compile_options(gufo_serving PRIVATE /UNDEBUG)
  endif()
endif()
if (ENGINE_ENABLE_HIP)
  target_link_libraries(gufo_serving PUBLIC gufo_cache_hip
    gufo_expert_stream_hip hip::host)
endif()

add_library(gufo_http STATIC
  src/serving/audio/audio_buffer.cpp
  src/serving/api/image_api.cpp
  src/serving/vision/image_service.cpp
  src/serving/api/sdapi.cpp
  src/serving/api/audio_asr_api.cpp
  src/serving/audio/asr_service.cpp
  src/serving/api/embeddings_api.cpp
  src/serving/embed/embedding_service.cpp
  src/serving/api/rerank_api.cpp
  src/serving/embed/rerank_service.cpp
  src/serving/api/media_api.cpp
  src/serving/media/media_jobs.cpp
  src/serving/media/media_service.cpp
  src/serving/media/media_video.cpp
  src/serving/api/audio_tts_api.cpp
  src/serving/audio/tts_service.cpp
  src/serving/api/video_api.cpp
  src/serving/vision/video_jobs/cpp/video_jobs.cpp
  src/serving/api/api_routes.cpp
  src/serving/api/cache_events_api.cpp
  src/serving/api/multipart.cpp
  src/serving/api/websocket_upgrade.cpp
  src/protocol/websocket/cpp/websocket.cpp
  src/serving/audio/asr_websocket.cpp
  src/serving/audio/voice_websocket.cpp
  src/serving/audio/voice_page.cpp
  src/serving/decision/decision_service.cpp
  src/serving/audio/tts_websocket.cpp
  src/serving/text/chat_request.cpp
  src/serving/text/generation_parse/cpp/generation_parse.cpp
  src/serving/api/openai_chat.cpp
)
target_link_libraries(gufo_http PUBLIC gufo_logging gufo_ext_runtime gufo_core gufo_qwen_text)

# `gufo serve` after parsing: validates a ServeConfig, loads the modality's
# services and runs the HTTP server (src/serving/launch). Each modality's
# launcher lives with its serving context and is compiled here, above
# gufo_http and gufo_serving.
add_library(gufo_serve_launch STATIC
  src/serving/launch/serve_launch.cpp
  src/serving/launch/serve_process.cpp
  src/serving/text/text_serve_launch.cpp
  src/serving/audio/speech_serve_launch.cpp
  src/serving/vision/image_serve_launch.cpp
  src/serving/vision/video_serve_launch.cpp
  src/serving/media/media_serve_launch.cpp
  src/serving/embed/embedding_serve_launch.cpp
  src/serving/embed/rerank_serve_launch.cpp
  src/serving/decision/decision_serve_launch.cpp)
target_link_libraries(gufo_serve_launch PUBLIC gufo_http gufo_serving
  gufo_diagnostics gufo_logging gufo_core)

add_executable(gufo
  src/cli/main.cpp
  src/cli/extension_diagnostics.cpp
  src/cli/banner.cpp
  src/cli/transcribe/transcribe.cpp
  src/cli/speak/speak.cpp
  src/cli/decide/decide.cpp
  src/cli/video/video.cpp
  src/cli/serve/serve_request.cpp
)
target_link_libraries(gufo PRIVATE gufo_cache gufo_diagnostics gufo_core
  gufo_llm_cli gufo_cli_host gufo_serve_launch gufo_http gufo_serving
  gufo_rust)
# Extension directories register their own tests, so CTest is enabled before
# they are added.
include(CTest)
gufo_build_discovered_extensions()
get_property(gufo_selected_extensions GLOBAL PROPERTY GUFO_SELECTED_EXTENSIONS)
if (GUFO_EXTENSION_MODULES)
  list(REMOVE_ITEM gufo_selected_extensions ${GUFO_EXTENSION_MODULES})
endif()
gufo_target_extensions(gufo LOAD_MODULES EXTENSIONS ${gufo_selected_extensions})
set(GUFO_EXTENSION_MODULE_HOST gufo)
gufo_extension_modules(EXTENSIONS ${GUFO_EXTENSION_MODULES})
gufo_extension_build_id(gufo_extension_build_id)
gufo_extension_host_identities(gufo_extension_host_extensions)
include(cmake/GufoExtensionSdk.cmake)
gufo_extension_sdk(gufo)
target_sources(gufo PRIVATE src/ext/extension_host/extension_host.cpp
  src/ext/extension_host/extension_modules.cpp
  src/ext/extension_host/extension_store.cpp)
set_property(SOURCE src/ext/extension_host/extension_modules.cpp APPEND PROPERTY
  COMPILE_DEFINITIONS GUFO_EXTENSION_BUILD_ID="${gufo_extension_build_id}"
  GUFO_EXTENSION_HOST_EXTENSIONS="${gufo_extension_host_extensions}"
  GUFO_EXECUTABLE_FILE_NAME="$<TARGET_FILE_NAME:gufo>")
include(cmake/GufoExtensionHost.cmake)
gufo_extension_host(gufo)
gufo_stage_hip_runtime(gufo)
target_compile_definitions(gufo PRIVATE
  GUFO_RELEASE_VERSION="${GUFO_RELEASE_VERSION}"
  GUFO_REVISION="${GUFO_REVISION}"
  GUFO_EVAL_SOURCE_DATA="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/eval/antirez-ds4.json"
  GUFO_EVAL_INSTALLED_DATA="${CMAKE_INSTALL_PREFIX}/share/gufo/eval/antirez-ds4.json"
  GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
  GUFO_H3_INSTALLED_SOURCE_MANIFEST="${CMAKE_INSTALL_PREFIX}/share/gufo/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")

if (ENGINE_ENABLE_HIP)
  target_link_libraries(gufo PRIVATE gufo_cache_hip)
endif()

if (NOT WIN32)
  add_custom_target(gufo-server ALL
    COMMAND ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE_NAME:gufo> ${CMAKE_CURRENT_BINARY_DIR}/gufo-server
    DEPENDS gufo
  )
else()
  add_custom_target(gufo-server ALL
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:gufo> ${CMAKE_CURRENT_BINARY_DIR}/gufo-server.exe
    DEPENDS gufo
  )
endif()
if (ENGINE_ENABLE_HIP AND GUFO_BUILD_TOOLS)
  # TheRock for Windows ships no roctx; skip only gufo-kernel-bench there so
  # the other tools (e.g. qwen27b_verify_sweep) still build.
  if (WIN32)
    find_path(ROCTX_INCLUDE_DIR rocprofiler-sdk-roctx/roctx.h)
    find_library(ROCTX_LIBRARY NAMES rocprofiler-sdk-roctx)
  else()
    find_path(ROCTX_INCLUDE_DIR rocprofiler-sdk-roctx/roctx.h REQUIRED)
    find_library(ROCTX_LIBRARY NAMES rocprofiler-sdk-roctx REQUIRED)
  endif()
  if (ROCTX_INCLUDE_DIR AND ROCTX_LIBRARY)
    add_executable(gufo-kernel-bench
      src/families/qwen/bench/kernel_bench_main.cpp
    )
    target_compile_definitions(gufo-kernel-bench PRIVATE
      GUFO_REVISION="${GUFO_REVISION}")
    target_include_directories(gufo-kernel-bench SYSTEM PRIVATE
      ${ROCTX_INCLUDE_DIR})
    target_link_libraries(gufo-kernel-bench PRIVATE
      gufo_kernel_bench_support
      gufo_diagnostics
      gufo_core
      ${GUFO_QWEN_FAMILY_LIBRARIES}
      gufo_qwen_kernels
      ${ROCTX_LIBRARY})
  else()
    message(STATUS "gufo: roctx not found, skipping gufo-kernel-bench")
  endif()

  add_executable(tune_hipblaslt tools/bench/tune_hipblaslt.cpp)
  target_link_libraries(tune_hipblaslt PRIVATE gufo_core gufo_qwen_kernels
    hip::host)

  add_executable(wmma_layout_test tools/bench/wmma_layout_test.hip)
  target_link_libraries(wmma_layout_test PRIVATE gufo_core hip::device)
endif()

install(TARGETS gufo DESTINATION bin)
install(FILES
  tests/fixtures/eval/antirez-ds4.json
  DESTINATION share/gufo/eval)
install(FILES LICENSE NOTICE THIRD_PARTY_NOTICES.md DESTINATION share/licenses/gufo)
install(DIRECTORY licenses/ DESTINATION share/licenses/gufo/third-party)
include(cmake/GufoInstallExecutableAlias.cmake)
if (ENGINE_ENABLE_HIP AND GUFO_BUILD_TOOLS)
  install(TARGETS tune_hipblaslt DESTINATION bin)
  if (TARGET gufo-kernel-bench)
    install(TARGETS gufo-kernel-bench DESTINATION bin)
  endif()
endif()

# CTest integration
include(CTest)

# Test assertions remain active when model code uses production optimization.
if (BUILD_TESTING)
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-UNDEBUG)
  elseif (MSVC)
    add_compile_options(/UNDEBUG)
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  # Only tests that diff Gufo's hashes against OpenSSL link it.
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)

  # In-tree test support for model API tests.
  # Wraps HTTP and serving fixtures so tests stop reaching src/cli/ directly.
  # Excluded from production, external extensions, and installation.
  add_library(gufo_test_support STATIC tests/support/test_support.cpp
    tests/support/layered_prefill_conformance.cpp)
  target_include_directories(gufo_test_support PUBLIC ${CMAKE_SOURCE_DIR})
  target_link_libraries(gufo_test_support PUBLIC gufo_http gufo_serving)

  # Fixture paths compiled into tests stay relocatable: Devlab runs GPU tests
  # from a bundle built on another host (tests/support/source_path.hpp).
  add_library(gufo_test_source_path INTERFACE)
  target_include_directories(gufo_test_source_path INTERFACE ${CMAKE_SOURCE_DIR})
  target_compile_definitions(gufo_test_source_path INTERFACE
    GUFO_TEST_BUILD_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

  # External-model tests resolve weights through GUFO_MODELS_DIR
  # (tests/support/model_path.hpp).
  add_executable(model_path_test tests/support/model_path_test.cpp)
  target_include_directories(model_path_test PRIVATE ${CMAKE_SOURCE_DIR})
  target_link_libraries(model_path_test PRIVATE gufo_platform)
  add_test(NAME model_path_test COMMAND model_path_test)
  set_tests_properties(model_path_test PROPERTIES LABELS "cpu;test-support")

  add_subdirectory(tests/runtime/cache)
  add_subdirectory(tests/runtime/sched)
  add_subdirectory(tests/runtime/mem)
  add_subdirectory(tests/runtime/distributed)
  add_subdirectory(tests/extensions)

  # Opt-in live process-failure checks, never preloaded into hosted tests or
  # production. No HIP headers are needed for these stable C ABI hooks.
  add_library(device_loss_faults SHARED EXCLUDE_FROM_ALL
    tests/functional/device_loss_faults.cpp)
  target_link_libraries(device_loss_faults PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
  # Linux-only: the gate interposes fsync via dlsym(RTLD_NEXT) and reads
  # /proc/self/fd, neither of which exists on Windows.
  if (NOT WIN32)
  add_library(cache_disk_faults SHARED
    tests/functional/cache_disk_faults.cpp)
  target_link_libraries(cache_disk_faults PRIVATE ${CMAKE_DL_LIBS})
  endif()
  # The fault libraries are LD_PRELOADed into uninstrumented processes (the
  # test's Python, a release server); a sanitized library aborts there with
  # "ASan runtime does not come first".
  if (GUFO_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    foreach(preload device_loss_faults cache_disk_faults)
      if (TARGET ${preload})
        target_compile_options(${preload} PRIVATE -fno-sanitize=all)
        target_link_options(${preload} PRIVATE -fno-sanitize=all)
      endif()
    endforeach()
  endif()

# The Loom runner's host sampling and package resolution, against a fake
# libloom_text_embed: no GPU and no Loom runtime.
function(gufo_loom_register_tests)
  if (NOT TARGET gufo_loom)
    return()
  endif()
  set(root ${PROJECT_SOURCE_DIR}/src/models/loom)
  add_executable(loom_package_test ${root}/tests/package_test.cpp)
  # The runner's include path, with its generated provider constants.
  target_include_directories(loom_package_test PRIVATE
    ${PROJECT_SOURCE_DIR} $<TARGET_PROPERTY:gufo_loom,INCLUDE_DIRECTORIES>)
  target_link_libraries(loom_package_test PRIVATE
    gufo_loom gufo_ext_runtime gufo_core gufo_platform)
  # A private temporary folder: the test counts the directories left in it.
  set(tmp ${CMAKE_CURRENT_BINARY_DIR}/loom_package_test_tmp)
  file(MAKE_DIRECTORY ${tmp})
  add_test(NAME loom_package_test COMMAND loom_package_test)
  set_tests_properties(loom_package_test PROPERTIES LABELS "cpu;models;loom"
    ENVIRONMENT "TMPDIR=${tmp};TMP=${tmp};TEMP=${tmp}")

  # The test compiles the runner itself (its types are file-local) and takes
  # the rest from gufo_loom.
  add_executable(loom_runner_logits_test ${root}/tests/runner_logits_test.cpp
    ${root}/tests/fake_embed.cpp)
  target_include_directories(loom_runner_logits_test PRIVATE
    ${PROJECT_SOURCE_DIR} $<TARGET_PROPERTY:gufo_loom,INCLUDE_DIRECTORIES>)
  target_compile_definitions(loom_runner_logits_test PRIVATE GUFO_LOOM_LINKED=1)
  target_link_libraries(loom_runner_logits_test PRIVATE
    gufo_loom gufo_ext_runtime gufo_core gufo_cache gufo_platform)
  add_test(NAME loom_runner_logits_test COMMAND loom_runner_logits_test)
  set_tests_properties(loom_runner_logits_test PROPERTIES
    LABELS "cpu;models;loom")
endfunction()

function(gufo_qwen3_asr_register_tests)
  if (NOT TARGET gufo_qwen3_asr)
    return()
  endif()
  add_executable(qwen3_asr_config_test
    ${PROJECT_SOURCE_DIR}/src/models/qwen3_asr/tests/config_test.cpp)
  target_link_libraries(qwen3_asr_config_test PRIVATE gufo_qwen3_asr)
  add_test(NAME qwen3_asr_config_test COMMAND qwen3_asr_config_test)
  set_tests_properties(qwen3_asr_config_test PROPERTIES
    LABELS "cpu;models;qwen3-asr;config;quality")

  add_executable(qwen3_asr_loader_test
    ${PROJECT_SOURCE_DIR}/src/models/qwen3_asr/tests/loader_test.cpp)
  target_link_libraries(qwen3_asr_loader_test PRIVATE gufo_qwen3_asr)
  add_test(NAME qwen3_asr_loader_test COMMAND qwen3_asr_loader_test)
  set_tests_properties(qwen3_asr_loader_test PROPERTIES
    LABELS "cpu;models;qwen3-asr;loader;safetensors;external-model"
    SKIP_RETURN_CODE 77)

  add_executable(qwen3_asr_audio_test
    ${PROJECT_SOURCE_DIR}/src/models/qwen3_asr/tests/audio_test.cpp)
  target_link_libraries(qwen3_asr_audio_test PRIVATE gufo_qwen3_asr)
  add_test(NAME qwen3_asr_audio_test COMMAND qwen3_asr_audio_test)
  set_tests_properties(qwen3_asr_audio_test PROPERTIES
    LABELS "cpu;models;qwen3-asr;audio;quality;external-model"
    SKIP_RETURN_CODE 77)

  add_executable(qwen3_asr_decode_test
    ${PROJECT_SOURCE_DIR}/src/models/qwen3_asr/tests/decode_test.cpp)
  target_link_libraries(qwen3_asr_decode_test PRIVATE gufo_qwen3_asr)
  target_compile_definitions(qwen3_asr_decode_test PRIVATE
    GUFO_QWEN3_ASR_SPEECH_FIXTURES="${PROJECT_SOURCE_DIR}/tests/functional/fixtures/audio"
    GUFO_AUDIO_DECODE_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures/audio")
  add_test(NAME qwen3_asr_decode_test COMMAND qwen3_asr_decode_test)
  set_tests_properties(qwen3_asr_decode_test PROPERTIES
    LABELS "cpu;models;qwen3-asr;audio;correctness")

  add_executable(qwen3_asr_live_text_test
    ${PROJECT_SOURCE_DIR}/src/models/qwen3_asr/tests/live_text_test.cpp)
  target_link_libraries(qwen3_asr_live_text_test PRIVATE gufo_qwen3_asr)
  add_test(NAME qwen3_asr_live_text_test COMMAND qwen3_asr_live_text_test)
  set_tests_properties(qwen3_asr_live_text_test PROPERTIES
    LABELS "cpu;models;qwen3-asr;correctness")

  add_executable(qwen3_asr_prompt_test
    ${PROJECT_SOURCE_DIR}/src/models/qwen3_asr/tests/prompt_test.cpp)
  target_link_libraries(qwen3_asr_prompt_test PRIVATE gufo_qwen3_asr)
  add_test(NAME qwen3_asr_prompt_test COMMAND qwen3_asr_prompt_test)
  set_tests_properties(qwen3_asr_prompt_test PROPERTIES
    LABELS "cpu;models;qwen3-asr;tokenizer;prompt;quality;external-model"
    SKIP_RETURN_CODE 77)

  add_executable(qwen3_asr_audio_api_test
    ${PROJECT_SOURCE_DIR}/src/models/qwen3_asr/tests/audio_api_test.cpp)
  target_link_libraries(qwen3_asr_audio_api_test PRIVATE gufo_qwen3_asr gufo_test_support)
  target_compile_definitions(qwen3_asr_audio_api_test PRIVATE
    GUFO_QWEN3_ASR_SPEECH_FIXTURES="${PROJECT_SOURCE_DIR}/tests/functional/fixtures/audio"
    GUFO_AUDIO_DECODE_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures/audio")
  add_test(NAME qwen3_asr_audio_api_test COMMAND qwen3_asr_audio_api_test)
  set_tests_properties(qwen3_asr_audio_api_test PROPERTIES
    LABELS "cpu;models;qwen3-asr;server;api;audio;quality")

  if (ENGINE_ENABLE_HIP AND TARGET gufo_qwen3_asr_hip)
    add_executable(qwen3_asr_audio_encoder_hip_test
      ${PROJECT_SOURCE_DIR}/src/models/qwen3_asr/tests/audio_encoder_hip_test.cpp)
    target_link_libraries(qwen3_asr_audio_encoder_hip_test PRIVATE
      gufo_qwen3_asr gufo_qwen3_asr_hip hip::host)
    target_compile_definitions(qwen3_asr_audio_encoder_hip_test PRIVATE
      ENGINE_ENABLE_HIP=1)
    add_test(NAME qwen3_asr_audio_encoder_hip_test
      COMMAND qwen3_asr_audio_encoder_hip_test)
    set_tests_properties(qwen3_asr_audio_encoder_hip_test PROPERTIES
      LABELS "gpu;models;qwen3-asr;audio-encoder;quality;external-model"
      SKIP_RETURN_CODE 77
      RUN_SERIAL TRUE)

    add_executable(qwen3_asr_text_decoder_hip_test
      ${PROJECT_SOURCE_DIR}/src/models/qwen3_asr/tests/text_decoder_hip_test.cpp)
    target_link_libraries(qwen3_asr_text_decoder_hip_test PRIVATE
      gufo_qwen3_asr gufo_qwen3_asr_hip hip::host)
    target_compile_definitions(qwen3_asr_text_decoder_hip_test PRIVATE
      ENGINE_ENABLE_HIP=1)
    add_test(NAME qwen3_asr_text_decoder_hip_test
      COMMAND qwen3_asr_text_decoder_hip_test)
    set_tests_properties(qwen3_asr_text_decoder_hip_test PROPERTIES
      LABELS "gpu;models;qwen3-asr;text-decoder;quality;external-model"
      SKIP_RETURN_CODE 77
      RUN_SERIAL TRUE)

    add_executable(qwen3_asr_transcription_hip_test
      ${PROJECT_SOURCE_DIR}/src/models/qwen3_asr/tests/transcription_hip_test.cpp)
    target_link_libraries(qwen3_asr_transcription_hip_test PRIVATE
      gufo_qwen3_asr gufo_qwen3_asr_hip hip::host)
    add_test(NAME qwen3_asr_transcription_hip_test
      COMMAND qwen3_asr_transcription_hip_test)
    set_tests_properties(qwen3_asr_transcription_hip_test PROPERTIES
      LABELS "gpu;models;qwen3-asr;transcription;quality;exact;external-model"
      SKIP_RETURN_CODE 77
      RUN_SERIAL TRUE)
  endif()
endfunction()

function(gufo_qwen_image_21_register_tests)
  if (NOT TARGET gufo_qwen_image_21)
    return()
  endif()
  add_executable(qwen_image_21_weights_test
    ${PROJECT_SOURCE_DIR}/tests/models/qwen_image_21/weights_test.cpp)
  target_link_libraries(qwen_image_21_weights_test PRIVATE gufo_qwen_image_21)
  add_test(NAME qwen_image_21_weights_test COMMAND qwen_image_21_weights_test)
  set_tests_properties(qwen_image_21_weights_test PROPERTIES LABELS "cpu;models;qwen-image")
  add_executable(qwen_image_21_test
    ${PROJECT_SOURCE_DIR}/tests/models/qwen_image_21/model_test.cpp)
  target_link_libraries(qwen_image_21_test PRIVATE gufo_qwen_image_21 gufo_test_support)
  add_test(NAME qwen_image_21_test COMMAND qwen_image_21_test)
  set_tests_properties(qwen_image_21_test PROPERTIES LABELS "cpu;models;qwen-image")
  add_executable(qwen_image_21_lora_test
    ${PROJECT_SOURCE_DIR}/tests/models/qwen_image_21/lora_test.cpp)
  target_link_libraries(qwen_image_21_lora_test PRIVATE gufo_qwen_image_21)
  add_test(NAME qwen_image_21_lora_test COMMAND qwen_image_21_lora_test)
  set_tests_properties(qwen_image_21_lora_test PROPERTIES LABELS "cpu;models;qwen-image")
  if(ENGINE_ENABLE_HIP AND TARGET gufo_qwen_image_21_hip)
    add_executable(qwen_image_21_weight_upload_test
      ${PROJECT_SOURCE_DIR}/tests/models/qwen_image_21/weights_test.cpp)
    target_compile_definitions(qwen_image_21_weight_upload_test PRIVATE
      GUFO_TEST_WEIGHT_UPLOAD=1)
    target_link_libraries(qwen_image_21_weight_upload_test PRIVATE
      gufo_qwen_image_21 gufo_qwen_image_21_hip hip::host)
    add_test(NAME qwen_image_21_weight_upload_test COMMAND qwen_image_21_weight_upload_test)
    set_tests_properties(qwen_image_21_weight_upload_test PROPERTIES
      LABELS "gpu;qwen-image" SKIP_RETURN_CODE 77)
    add_executable(qwen_image_21_kernel_test
      ${PROJECT_SOURCE_DIR}/tests/models/qwen_image_21/kernel_test.hip)
    target_link_libraries(qwen_image_21_kernel_test PRIVATE gufo_qwen_image_21 gufo_qwen_image_21_hip
      hip::host roc::hipblas)
    add_test(NAME qwen_image_21_kernel_test COMMAND qwen_image_21_kernel_test)
    set_tests_properties(qwen_image_21_kernel_test PROPERTIES
      LABELS "gpu;qwen-image" SKIP_RETURN_CODE 77)
    add_executable(qwen_image_21_probe
      ${PROJECT_SOURCE_DIR}/tools/models/qwen_image_21/probe.cpp)
    target_link_libraries(qwen_image_21_probe PRIVATE gufo_qwen_image_21 gufo_qwen_image_21_hip)
    add_executable(qwen_image_21_lora_dump
      ${PROJECT_SOURCE_DIR}/tools/models/qwen_image_21/lora_dump.cpp)
    target_link_libraries(qwen_image_21_lora_dump PRIVATE gufo_qwen_image_21 gufo_qwen_image_21_hip
      hip::host roc::hipblas)
  endif()
endfunction()

  add_subdirectory(tests/families/qwen)
  # Model test directories register only for selected extensions
  # (GUFO_EXTENSIONS); excluded models define no targets to link.
  if (TARGET gufo_qwen27b)
    add_subdirectory(tests/models/qwen)
    add_subdirectory(tests/models/qwen27b)
  endif()
  if (TARGET gufo_inkling2_hip)
    add_subdirectory(tests/models/inkling2)
  endif()

  gufo_loom_register_tests()
  gufo_qwen3_asr_register_tests()
  gufo_qwen_image_21_register_tests()

  add_subdirectory(tests/models/embedding_gemma2)

  add_test(NAME gufo_version COMMAND gufo --version)
  set_tests_properties(gufo_version PROPERTIES
    LABELS "cpu"
    PASS_REGULAR_EXPRESSION
      "gufo version ${GUFO_RELEASE_VERSION} \\(${GUFO_REVISION}\\)")

  # CLI smoke test: help exits 0 and an unknown option exits nonzero. The
  # command lines themselves are covered by `cargo test -p gufo-cli`.
  add_test(NAME gufo_help COMMAND gufo --help)
  set_tests_properties(gufo_help PROPERTIES LABELS "cpu;cli")
  add_test(NAME gufo_unknown_option COMMAND gufo --gufo-no-such-option)
  set_tests_properties(gufo_unknown_option PROPERTIES
    LABELS "cpu;cli" WILL_FAIL TRUE)

  add_test(NAME gufo_probe COMMAND gufo probe)
  set_tests_properties(gufo_probe PROPERTIES LABELS "cpu")

  add_test(NAME strix_diagnose_help COMMAND gufo diagnose --help)
  set_tests_properties(strix_diagnose_help PROPERTIES LABELS "cpu")

  add_test(NAME strix_diagnose_json COMMAND gufo diagnose --json --section platform)
  set_tests_properties(strix_diagnose_json PROPERTIES LABELS "cpu")

  # Passes with or without libibverbs: a missing library is a warning.
  add_test(NAME strix_diagnose_rdma COMMAND gufo diagnose --json --section rdma)
  set_tests_properties(strix_diagnose_rdma PROPERTIES LABELS "cpu"
    PASS_REGULAR_EXPRESSION "\"name\": \"rdma\"")

  add_test(NAME strix_prompt_help COMMAND gufo prompt --help)
  set_tests_properties(strix_prompt_help PROPERTIES LABELS "cpu;server;cli")

  add_test(NAME strix_video_help COMMAND gufo video --help)
  set_tests_properties(strix_video_help PROPERTIES
    LABELS "cpu;server;cli;minimax-h3")

  add_test(NAME gufo_transcribe_help COMMAND gufo transcribe --help)
  set_tests_properties(gufo_transcribe_help PROPERTIES
    LABELS "cpu;server;cli;qwen3-asr")

  add_test(NAME gufo_serve_asr_help COMMAND gufo serve asr --help)
  set_tests_properties(gufo_serve_asr_help PROPERTIES
    LABELS "cpu;server;cli;qwen3-asr")
  add_test(NAME gufo_serve_tts_help COMMAND gufo serve tts --help)
  set_tests_properties(gufo_serve_tts_help PROPERTIES
    LABELS "cpu;server;cli;qwen3-tts")
  add_test(NAME gufo_serve_rerank_help COMMAND gufo serve rerank --help)
  set_tests_properties(gufo_serve_rerank_help PROPERTIES
    LABELS "cpu;server;cli;rerank")
  add_test(NAME gufo_serve_embedding_help COMMAND gufo serve embedding --help)
  set_tests_properties(gufo_serve_embedding_help PROPERTIES
    LABELS "cpu;server;cli;embedding-gemma2")

  add_test(NAME strix_serve_help COMMAND gufo serve --help)
  set_tests_properties(strix_serve_help PROPERTIES LABELS "cpu;server;cli")

  add_test(NAME strix_prompt_smoke COMMAND gufo prompt "Hello world")
  set_tests_properties(strix_prompt_smoke PROPERTIES LABELS "cpu;server;cli")

  if(NOT WIN32)
  add_executable(tp_control_test tests/serving/text/tp_control_test.cpp)
  target_link_libraries(tp_control_test PRIVATE gufo_tp_control)
  add_test(NAME tp_control_test COMMAND tp_control_test)
  set_tests_properties(tp_control_test PROPERTIES LABELS "cpu;tp2" TIMEOUT 30)

  # `gufo serve llm --tp-*` usage errors, and the transport the ranks choose
  # while they pair over loopback.
  add_executable(tp_serve_options_test
    tests/serving/text/tp_serve_options_test.cpp)
  target_link_libraries(tp_serve_options_test PRIVATE gufo_serve_launch)
  add_test(NAME tp_serve_options_test COMMAND tp_serve_options_test)
  set_tests_properties(tp_serve_options_test PROPERTIES
    LABELS "cpu;tp2;cli" TIMEOUT 30)

  # Two hosts, so never run by CTest: pairing, control latency and bulk
  # throughput of a TP=2 pair over TCP or RDMA.
  if (GUFO_BUILD_TOOLS)
    add_executable(tp_link_bench tests/serving/text/tp_link_bench.cpp)
    target_link_libraries(tp_link_bench PRIVATE gufo_tp_control)
  endif()

  # A measurement, not a gate: it asserts no threshold and never fails on a
  # slow result. It takes well under a second, so the cpu run keeps it; it is
  # not in check-pr.
  add_executable(tp_instruction_latency_test
    tests/serving/text/tp_instruction_latency_test.cpp)
  target_link_libraries(tp_instruction_latency_test PRIVATE gufo_tp_control)
  add_test(NAME tp_instruction_latency_test
    COMMAND tp_instruction_latency_test)
  set_tests_properties(tp_instruction_latency_test PROPERTIES
    LABELS "cpu;tp2;performance" TIMEOUT 300)

  add_executable(tp_executor_test tests/serving/text/tp_executor_test.cpp)
  target_link_libraries(tp_executor_test PRIVATE gufo_cache_fake gufo_serving)
  add_test(NAME tp_executor_test COMMAND tp_executor_test)
  set_tests_properties(tp_executor_test PROPERTIES LABELS "cpu;tp2" TIMEOUT 60)
  # The same cases with rank 1 reading its stored loads ahead (the default
  # with a disk tier, which these toy runs do not configure).
  add_test(NAME tp_executor_read_ahead_test
    COMMAND tp_executor_test --load-read-ahead 8)
  set_tests_properties(tp_executor_read_ahead_test PROPERTIES
    LABELS "cpu;tp2" TIMEOUT 60)
  endif()

  add_executable(transcribe_cli_test
    tests/cli/transcribe/transcribe_test.cpp
    src/cli/transcribe/transcribe.cpp
    src/cli/provider_options.cpp
    src/serving/audio/audio_buffer.cpp)
  target_link_libraries(transcribe_cli_test PRIVATE gufo_core gufo_ext_runtime)
  add_test(NAME transcribe_cli_test COMMAND transcribe_cli_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/fixtures/audio/clear-english-voice.wav")
  set_tests_properties(transcribe_cli_test PROPERTIES LABELS "cpu;cli;audio")

  add_executable(json_constraint_test tests/runtime/constraint/json_constraint_test.cpp)
  target_link_libraries(json_constraint_test PRIVATE gufo_core)
  target_compile_definitions(json_constraint_test PRIVATE
    GUFO_LLAMA_TOOL_GRAMMAR_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/llama_cpp_tool_grammar.json"
    GUFO_JSON_CONSTRAINT_GRAMMARS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/json_constraint_grammars.json")
  add_test(NAME json_constraint_test COMMAND json_constraint_test)
  set_tests_properties(json_constraint_test PROPERTIES LABELS "cpu;json;sampling")

  # Every ICU service Gufo calls works with the ICU data it ships with.
  add_executable(icu_data_test tests/runtime/icu_data_test.cpp)
  target_link_libraries(icu_data_test PRIVATE ICU::uc ICU::i18n)
  add_test(NAME icu_data_test COMMAND icu_data_test)
  set_tests_properties(icu_data_test PROPERTIES LABELS "cpu;correctness")

  add_executable(json_schema_test tests/runtime/constraint/json_schema_test.cpp)
  target_link_libraries(json_schema_test PRIVATE gufo_core)
  add_test(NAME json_schema_test COMMAND json_schema_test)
  set_tests_properties(json_schema_test PROPERTIES LABELS "cpu;json;sampling;correctness")

  add_executable(json_test tests/formats/json/json_test.cpp)
  target_link_libraries(json_test PRIVATE gufo_core)
  add_test(NAME json_test COMMAND json_test)
  set_tests_properties(json_test PROPERTIES LABELS "cpu;json")

  add_executable(json_parse_test tests/formats/json/json_parse_test.cpp)
  target_link_libraries(json_parse_test PRIVATE gufo_json)
  add_test(NAME json_parse_test COMMAND json_parse_test)
  set_tests_properties(json_parse_test PROPERTIES LABELS "cpu;json;correctness")

  # Compares the Rust JSON writer with json::Value::dump; the Rust header
  # comes from gufo_rust.
  add_executable(json_write_test tests/formats/json/json_write_test.cpp)
  target_link_libraries(json_write_test PRIVATE gufo_json gufo_rust)
  add_test(NAME json_write_test COMMAND json_write_test)
  set_tests_properties(json_write_test PROPERTIES LABELS "cpu;json;correctness")

  # The test writes its PNG cases itself, with stored deflate blocks.
  add_executable(png_test tests/formats/png/png_test.cpp)
  target_link_libraries(png_test PRIVATE gufo_core)
  add_test(NAME png_test COMMAND png_test)
  set_tests_properties(png_test PROPERTIES LABELS "cpu;image;correctness")

  add_executable(jpeg_decode_test tests/formats/jpeg_decode/jpeg_decode_test.cpp)
  target_link_libraries(jpeg_decode_test PRIVATE gufo_core)
  target_compile_definitions(jpeg_decode_test PRIVATE
    GUFO_JPEG_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures/jpeg")
  add_test(NAME jpeg_decode_test COMMAND jpeg_decode_test)
  set_tests_properties(jpeg_decode_test PROPERTIES LABELS "cpu;image;correctness")

  add_executable(audio_decode_test tests/formats/audio_decode/audio_decode_test.cpp)
  target_link_libraries(audio_decode_test PRIVATE gufo_core)
  target_compile_definitions(audio_decode_test PRIVATE
    GUFO_AUDIO_DECODE_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures/audio")
  add_test(NAME audio_decode_test COMMAND audio_decode_test)
  set_tests_properties(audio_decode_test PROPERTIES LABELS "cpu;audio;correctness")

  add_executable(wav_decode_test
    tests/formats/wav_decode/wav_decode_test.cpp)
  target_link_libraries(wav_decode_test PRIVATE gufo_core)
  add_test(NAME wav_decode_test COMMAND wav_decode_test)
  set_tests_properties(wav_decode_test PROPERTIES LABELS "cpu;audio;correctness")

  add_executable(heap_placement_test tests/runtime/hip/heap_placement_test.cpp)
  target_link_libraries(heap_placement_test PRIVATE gufo_core)
  add_test(NAME heap_placement_test COMMAND heap_placement_test)
  set_tests_properties(heap_placement_test PROPERTIES LABELS "cpu;hip;core")

  add_executable(admission_memory_test tests/runtime/hip/admission_memory_test.cpp)
  target_link_libraries(admission_memory_test PRIVATE gufo_core)
  add_test(NAME admission_memory_test COMMAND admission_memory_test)
  set_tests_properties(admission_memory_test PROPERTIES LABELS "cpu;hip;core")

  add_executable(arch_product_test tests/runtime/hip/arch_product_test.cpp)
  target_link_libraries(arch_product_test PRIVATE gufo_core)
  add_test(NAME arch_product_test COMMAND arch_product_test)
  set_tests_properties(arch_product_test PROPERTIES LABELS "cpu;hip;core")

  add_executable(sampling_test tests/runtime/sampling/sampling_test.cpp)
  target_link_libraries(sampling_test PRIVATE gufo_core)
  add_test(NAME sampling_test COMMAND sampling_test)
  set_tests_properties(sampling_test PROPERTIES LABELS "cpu;sampling")
  # The Rust token sampler against a frozen copy of the C++ it replaced.
  add_executable(sampling_parity_test
    tests/runtime/sampling/sampling_parity_test.cpp
    tests/runtime/sampling/sampling_reference.cpp
    tests/runtime/sampling/sampling_reference_row.cpp)
  target_link_libraries(sampling_parity_test PRIVATE gufo_core)
  # The frozen softmax-bracket error bounds were swept without FMA contraction.
  if (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "GNU")
    set_property(SOURCE tests/runtime/sampling/sampling_reference_row.cpp
      APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
  elseif (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set_property(SOURCE tests/runtime/sampling/sampling_reference_row.cpp
      APPEND PROPERTY COMPILE_OPTIONS /clang:-ffp-contract=off)
  endif()
  add_test(NAME sampling_parity_test COMMAND sampling_parity_test)
  set_tests_properties(sampling_parity_test PROPERTIES LABELS "cpu;sampling" TIMEOUT 120)

  add_executable(logprobs_test tests/serving/text/logprobs_test.cpp)
  target_link_libraries(logprobs_test PRIVATE gufo_core)
  add_test(NAME logprobs_test COMMAND logprobs_test)
  set_tests_properties(logprobs_test PROPERTIES LABELS "cpu;server;api;openai")

  # The suite covers the DeepSeek V4.1 chat template and tool dialect, so it
  # needs the deepseek41flash extension's host target.
  if (TARGET gufo_deepseek41flash)
    # openai_chat.cpp comes from gufo_http, and the DeepSeek tool-call scanner
    # and chat template from the extension's CPU-only host target: this test
    # compiles no second copy of any of them.
    add_executable(openai_chat_test
      tests/serving/api/openai_chat_test.cpp
    )
    target_link_libraries(openai_chat_test PRIVATE gufo_core gufo_logging gufo_http
      gufo_deepseek41flash ${GUFO_QWEN_FAMILY_LIBRARIES})
    add_test(NAME openai_chat_test COMMAND openai_chat_test)
    set_tests_properties(openai_chat_test PROPERTIES
      LABELS "cpu;server;api;openai;streaming;tools")
  endif()

  # Expected results of the generation parser over the corpus in
  # tests/fixtures/generation_parse, with the real Qwen scanner and tool
  # grammar.
  add_executable(generation_parse_test tests/serving/text/generation_parse_test.cpp)
  target_link_libraries(generation_parse_test PRIVATE gufo_core gufo_http
    ${GUFO_QWEN_FAMILY_LIBRARIES})
  # One test per corpus file, so a parallel ctest spreads them.
  file(GLOB generation_parse_corpus CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/tests/fixtures/generation_parse/*.json)
  foreach(corpus IN LISTS generation_parse_corpus)
    get_filename_component(corpus_name "${corpus}" NAME_WE)
    string(REPLACE "-" "_" corpus_name "${corpus_name}")
    add_test(NAME generation_parse_${corpus_name}_test
      COMMAND generation_parse_test "${corpus}")
    set_tests_properties(generation_parse_${corpus_name}_test PROPERTIES
      LABELS "cpu;server;api;openai;streaming;tools")
  endforeach()

  # Image provider startup options and request capabilities with fake
  # providers; no sockets, so it runs on every host.
  add_executable(image_api_test tests/serving/api/image_api_test.cpp)
  target_link_libraries(image_api_test PRIVATE gufo_http gufo_llm_cli)
  add_test(NAME image_api_test COMMAND image_api_test)
  set_tests_properties(image_api_test PROPERTIES LABELS "cpu;server;api;image")

  # `gufo serve` usage errors from the serving entry; no model loads.
  add_executable(serve_launch_test tests/serving/launch/serve_launch_test.cpp)
  target_link_libraries(serve_launch_test PRIVATE gufo_serve_launch)
  add_test(NAME serve_launch_test COMMAND serve_launch_test)
  set_tests_properties(serve_launch_test PROPERTIES LABELS "cpu;server;cli")

  # The A1111 (sdapi) image API with a recording runner; no sockets.
  add_executable(sdapi_test tests/serving/api/sdapi_test.cpp)
  target_link_libraries(sdapi_test PRIVATE gufo_http gufo_llm_cli)
  add_test(NAME sdapi_test COMMAND sdapi_test)
  set_tests_properties(sdapi_test PROPERTIES LABELS "cpu;server;api;image")

  # the trace suite simulates RLIMIT_FSIZE
  if (NOT WIN32)
  add_executable(trace_test tests/runtime/logging/trace_test.cpp)
  target_link_libraries(trace_test PRIVATE gufo_logging gufo_json gufo_platform)
  add_test(NAME trace_test COMMAND trace_test)
  set_tests_properties(trace_test PROPERTIES LABELS "cpu;server;trace")
  endif()

  add_executable(base64_test
    tests/formats/base64/base64_test.cpp)
  target_link_libraries(base64_test PRIVATE gufo_http)
  add_test(NAME base64_test COMMAND base64_test)
  set_tests_properties(base64_test PROPERTIES LABELS "cpu;server;correctness")

  add_executable(metrics_test tests/serving/metrics/metrics_test.cpp)
  target_link_libraries(metrics_test PRIVATE gufo_http)
  add_test(NAME metrics_test COMMAND metrics_test)
  set_tests_properties(metrics_test PROPERTIES LABELS "cpu;server;correctness")

  add_executable(websocket_frame_test
    tests/serving/audio/websocket_frame_test.cpp)
  target_link_libraries(websocket_frame_test PRIVATE gufo_core OpenSSL::Crypto)
  add_test(NAME websocket_frame_test COMMAND websocket_frame_test)
  set_tests_properties(websocket_frame_test PROPERTIES
    LABELS "cpu;server;correctness")

  add_executable(http_request_test
    tests/protocol/http/http_request_test.cpp)
  target_link_libraries(http_request_test PRIVATE gufo_core)
  add_test(NAME http_request_test COMMAND http_request_test)
  set_tests_properties(http_request_test PROPERTIES
    LABELS "cpu;server;http;correctness")

  # The Rust chat request decoder through its C++ caller; no sockets.
  add_executable(chat_request_test
    tests/serving/text/chat_request_test.cpp)
  target_link_libraries(chat_request_test PRIVATE gufo_http)
  add_test(NAME chat_request_test COMMAND chat_request_test)
  set_tests_properties(chat_request_test PROPERTIES
    LABELS "cpu;server;api;openai;correctness")

  # The Rust embedding request decoder against the frozen C++ handler; no
  # sockets or device.
  add_executable(embedding_request_test
    tests/serving/api/embedding_request_test.cpp
    tests/serving/api/embeddings_api_reference.cpp)
  target_link_libraries(embedding_request_test PRIVATE gufo_http)
  add_test(NAME embedding_request_test COMMAND embedding_request_test)
  set_tests_properties(embedding_request_test PROPERTIES
    LABELS "cpu;server;api;embedding;correctness")

  # The Rust image request decoder against the frozen C++ handlers; no
  # sockets, device or model.
  add_executable(image_request_test
    tests/serving/api/image_request_test.cpp
    tests/serving/api/image_api_reference.cpp
    tests/serving/api/sdapi_reference.cpp)
  target_link_libraries(image_request_test PRIVATE gufo_http gufo_llm_cli)
  add_test(NAME image_request_test COMMAND image_request_test)
  set_tests_properties(image_request_test PROPERTIES
    LABELS "cpu;server;api;image;correctness")

  # The Rust speech request decoder against the frozen C++ handler; no
  # sockets, device or model.
  add_executable(speech_request_test
    tests/serving/api/speech_request_test.cpp
    tests/serving/api/audio_tts_api_reference.cpp)
  target_link_libraries(speech_request_test PRIVATE gufo_http)
  add_test(NAME speech_request_test COMMAND speech_request_test)
  set_tests_properties(speech_request_test PROPERTIES
    LABELS "cpu;server;api;audio;correctness")

  add_executable(multipart_test
    tests/serving/api/multipart_test.cpp)
  target_link_libraries(multipart_test PRIVATE gufo_http)
  target_compile_definitions(multipart_test PRIVATE
    GUFO_MULTIPART_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures/multipart")
  add_test(NAME multipart_test COMMAND multipart_test)
  set_tests_properties(multipart_test PROPERTIES
    LABELS "cpu;server;http;correctness")

  add_executable(media_api_test tests/serving/api/media_api_test.cpp)
  target_link_libraries(media_api_test PRIVATE gufo_http)
  add_test(NAME media_api_test COMMAND media_api_test)
  set_tests_properties(media_api_test PROPERTIES
    LABELS "cpu;server;http;api;correctness" TIMEOUT 60)

  add_executable(media_video_test tests/serving/media/media_video_test.cpp)
  target_link_libraries(media_video_test PRIVATE gufo_http)
  add_test(NAME media_video_test COMMAND media_video_test)
  set_tests_properties(media_video_test PROPERTIES
    LABELS "cpu;server;correctness" TIMEOUT 60 SKIP_RETURN_CODE 77)

  # The decoders, formats, filters and H.264 + AAC encode Gufo runs FFmpeg
  # for; the Nix FFmpeg runs the same script as its install check.
  find_program(GUFO_FFMPEG_CHECK_PROGRAM NAMES "${GUFO_FFMPEG_EXECUTABLE}")
  find_program(GUFO_FFPROBE_CHECK_PROGRAM NAMES "${GUFO_FFPROBE_EXECUTABLE}")
  if (GUFO_FFMPEG_CHECK_PROGRAM AND GUFO_FFPROBE_CHECK_PROGRAM)
    add_test(NAME ffmpeg_capabilities_test COMMAND "${CMAKE_COMMAND}"
      "-DFFMPEG=${GUFO_FFMPEG_CHECK_PROGRAM}"
      "-DFFPROBE=${GUFO_FFPROBE_CHECK_PROGRAM}"
      "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/ffmpeg_capabilities_test"
      -P "${PROJECT_SOURCE_DIR}/cmake/check_ffmpeg.cmake")
    set_tests_properties(ffmpeg_capabilities_test PROPERTIES
      LABELS "cpu;ffmpeg;correctness" TIMEOUT 60)
  endif()

  add_executable(rerank_api_test tests/serving/api/rerank_api_test.cpp)
  target_link_libraries(rerank_api_test PRIVATE gufo_http)
  add_test(NAME rerank_api_test COMMAND rerank_api_test)
  set_tests_properties(rerank_api_test PROPERTIES
    LABELS "cpu;server;http;api;correctness" TIMEOUT 30)

  add_executable(audio_asr_result_test
    tests/serving/api/audio_asr_result_test.cpp)
  target_link_libraries(audio_asr_result_test PRIVATE gufo_http)
  add_test(NAME audio_asr_result_test COMMAND audio_asr_result_test)
  set_tests_properties(audio_asr_result_test PROPERTIES
    LABELS "cpu;server;audio;asr" TIMEOUT 10)

  add_executable(audio_buffer_test tests/serving/audio/audio_buffer_test.cpp)
  target_link_libraries(audio_buffer_test PRIVATE gufo_http)
  add_test(NAME audio_buffer_test COMMAND audio_buffer_test)
  set_tests_properties(audio_buffer_test PROPERTIES
    LABELS "cpu;server;audio;asr" TIMEOUT 15)

  # These HTTP/WebSocket suites drive raw POSIX sockets or fork() directly.
  if (NOT WIN32)
  add_executable(cache_events_api_test tests/serving/api/cache_events_api_test.cpp)
  target_link_libraries(cache_events_api_test PRIVATE gufo_http)
  target_compile_options(cache_events_api_test PRIVATE -UNDEBUG)
  add_test(NAME cache_events_api_test COMMAND cache_events_api_test)
  set_tests_properties(cache_events_api_test PROPERTIES LABELS "cpu;server;http;cache" TIMEOUT 30)

  add_executable(http_server_test tests/serving/api/http_server_test.cpp)
  target_link_libraries(http_server_test PRIVATE gufo_http)
  add_test(NAME http_server_test COMMAND http_server_test)
  set_tests_properties(http_server_test PROPERTIES LABELS "cpu;server;http" TIMEOUT 30)

  add_executable(asr_metrics_test tests/serving/audio/asr_metrics_test.cpp)
  target_link_libraries(asr_metrics_test PRIVATE gufo_http)
  add_test(NAME asr_metrics_test COMMAND asr_metrics_test)
  set_tests_properties(asr_metrics_test PROPERTIES
    LABELS "cpu;server;http;correctness" TIMEOUT 30)

  add_executable(embedding_metrics_test tests/serving/embed/embedding_metrics_test.cpp)
  target_link_libraries(embedding_metrics_test PRIVATE gufo_http)
  add_test(NAME embedding_metrics_test COMMAND embedding_metrics_test)
  set_tests_properties(embedding_metrics_test PROPERTIES
    LABELS "cpu;server;http;correctness" TIMEOUT 30)

  add_executable(metrics_golden_test tests/serving/metrics/metrics_golden_test.cpp)
  target_link_libraries(metrics_golden_test PRIVATE gufo_http)
  target_compile_definitions(metrics_golden_test PRIVATE
    GUFO_METRICS_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures/metrics")
  add_test(NAME metrics_golden_test COMMAND metrics_golden_test)
  set_tests_properties(metrics_golden_test PROPERTIES
    LABELS "cpu;server;http;correctness" TIMEOUT 30)

  add_executable(http_server_signals_test tests/protocol/http_server/http_server_signals_test.cpp)
  target_link_libraries(http_server_signals_test PRIVATE gufo_http)
  add_test(NAME http_server_signals_test COMMAND http_server_signals_test)
  set_tests_properties(http_server_signals_test
    PROPERTIES LABELS "cpu;server;http" TIMEOUT 60)

  add_executable(audio_websocket_test tests/serving/audio/audio_websocket_test.cpp)
  target_link_libraries(audio_websocket_test PRIVATE gufo_http)
  target_compile_definitions(audio_websocket_test PRIVATE
    GUFO_AUDIO_WEBSOCKET_GOLDEN="${PROJECT_SOURCE_DIR}/tests/serving/audio/audio_websocket_golden.jsonl")
  add_test(NAME audio_websocket_test COMMAND audio_websocket_test)
  set_tests_properties(audio_websocket_test PROPERTIES LABELS "cpu;server;audio" TIMEOUT 30)

  add_executable(voice_clear_desync_test
    tests/serving/audio/voice_clear_desync_test.cpp)
  target_link_libraries(voice_clear_desync_test PRIVATE gufo_http)
  add_test(NAME voice_clear_desync_test COMMAND voice_clear_desync_test)
  set_tests_properties(voice_clear_desync_test PROPERTIES
    LABELS "cpu;server;audio" TIMEOUT 120)
  endif()

  add_test(NAME serve_cli_test
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/serve/serve_test.py
      $<TARGET_FILE:gufo>)
  set_tests_properties(serve_cli_test PROPERTIES LABELS "cpu;server;cli" TIMEOUT 30)

  add_test(NAME serve_port_env_test
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/serve/serve_port_env_test.py
      $<TARGET_FILE:gufo>)
  set_tests_properties(serve_port_env_test PROPERTIES LABELS "cpu;server;cli" TIMEOUT 30)

  # Banner glyph choice vs glibc-accepted UTF-8 locale spellings
  # (src/cli/banner.cpp); drives the binary on a pty, so POSIX only.
  if (NOT WIN32)
    add_test(NAME banner_locale_test
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/banner_locale_test.py
        $<TARGET_FILE:gufo>)
    set_tests_properties(banner_locale_test PROPERTIES LABELS "cpu;cli" TIMEOUT 120)
  endif()

  add_test(NAME kernel_resources_parser_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/kernel_resources_test.py)
  set_tests_properties(kernel_resources_parser_test PROPERTIES
    LABELS "cpu;kernels" TIMEOUT 30)

  add_test(NAME device_code_check_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/device_code_test.py)
  set_tests_properties(device_code_check_test PROPERTIES
    LABELS "cpu;repository" TIMEOUT 30)

  add_test(NAME check_extension_isolation_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_extension_isolation_test.py)
  # Language mixing, duplicate C++ file names and the file-size ratchet
  # (tools/ci/source-layout.json).
  add_test(NAME check_source_layout_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_source_layout_test.py)
  set_tests_properties(check_source_layout_test PROPERTIES
    LABELS "cpu;repository" TIMEOUT 60)
  # Every library Gufo opens itself is in src/platform/os/runtime_libraries.json,
  # and packages fail without it (tools/ci/runtime_bundle.py).
  add_test(NAME check_runtime_libraries_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_runtime_libraries_test.py)
  add_test(NAME runtime_bundle_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/runtime_bundle_test.py)
  set_tests_properties(check_runtime_libraries_test runtime_bundle_test PROPERTIES
    LABELS "cpu;repository" TIMEOUT 60)
  # Review guide: risk ranking, include graph, mirrored tests and reviewed checks
  # (tools/ci/review-risk.py, tools/ci/review-checks.json).
  add_test(NAME review_risk_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/review_risk_test.py)
  set_tests_properties(review_risk_test PROPERTIES
    LABELS "cpu;repository" TIMEOUT 60)
  add_test(NAME extension_isolation_report
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/check-extension-isolation.py --mode report
      --json-report "${CMAKE_CURRENT_BINARY_DIR}/extension-isolation.json")
  add_test(NAME extension_layer_rules_gate
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/check-extension-isolation.py
      --inventory "${CMAKE_CURRENT_BINARY_DIR}/extension-isolation.json"
      --fail-on-layer-rules)
  add_test(NAME extension_family_graph_gate
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/check-extension-isolation.py
      --inventory "${CMAKE_CURRENT_BINARY_DIR}/extension-isolation.json"
      --fail-on-family-graph)
  add_test(NAME extension_target_ownership_gate
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/check-extension-isolation.py
      --inventory "${CMAKE_CURRENT_BINARY_DIR}/extension-isolation.json"
      --fail-on-target-ownership)
  # CTest refreshes the snapshot once per invocation, including when a single
  # gate is selected with -R. Gates keep separate names and failure output.
  set_tests_properties(extension_isolation_report PROPERTIES
    FIXTURES_SETUP gufo_extension_inventory)
  set_tests_properties(extension_layer_rules_gate
    extension_family_graph_gate extension_target_ownership_gate PROPERTIES
    FIXTURES_REQUIRED gufo_extension_inventory)
  set_tests_properties(check_extension_isolation_test PROPERTIES
    LABELS "cpu;repository" TIMEOUT 180)
  # The report scans the whole tree: 6 s on Linux, 15-30 s on Windows runners
  # running four tests at once. The gates only read its inventory.
  set_tests_properties(extension_isolation_report PROPERTIES
    LABELS "cpu;repository" TIMEOUT 120)
  set_tests_properties(extension_layer_rules_gate
    extension_family_graph_gate extension_target_ownership_gate
    PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

  add_test(NAME check_docs_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_docs_test.py)
  set_tests_properties(check_docs_test PROPERTIES LABELS "cpu;docs" TIMEOUT 30)

  add_test(NAME benchmarks_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/benchmarks_test.py)
  set_tests_properties(benchmarks_test PROPERTIES LABELS "cpu;docs" TIMEOUT 120)

  add_test(NAME check_pr_title_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_pr_title_test.py)
  set_tests_properties(check_pr_title_test PROPERTIES LABELS "cpu;docs" TIMEOUT 30)

  # Benchmark freshness gate of perf pull requests (tools/ci/check-benchmarks-fresh.py).
  add_test(NAME check_benchmarks_fresh_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_benchmarks_fresh_test.py)
  set_tests_properties(check_benchmarks_fresh_test PROPERTIES
    LABELS "cpu;repository" TIMEOUT 120)

  add_test(NAME cache_growth_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/cache_growth_test.py)
  set_tests_properties(cache_growth_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

  add_test(NAME next_release_version_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/next_release_version_test.py)
  set_tests_properties(next_release_version_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

  add_test(NAME hip_ccache_device_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/hip_ccache_device_test.py)
  set_tests_properties(hip_ccache_device_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

  add_test(NAME prune_caches_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/prune_caches_test.py)
  set_tests_properties(prune_caches_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

  add_test(NAME extension_distribution_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/extension_distribution_test.py)
  set_tests_properties(extension_distribution_test PROPERTIES LABELS "cpu;repository;extensions" TIMEOUT 30)

  add_test(NAME generate_infrastructure_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/generate_infrastructure_test.py)
  set_tests_properties(generate_infrastructure_test PROPERTIES LABELS "cpu;repository" TIMEOUT 30)

  # It reads the gufo binary, which Windows does not build yet.
  if(ENGINE_ENABLE_HIP AND TARGET gufo)
    # A compiler update can make a kernel spill with no source change. Clang 23
    # increased the scratch of the Q8 prefill GEMM from 0 to 480 bytes. This
    # test fails if a kernel uses more scratch than the baseline allows. It
    # reads the code objects in the binary and does not use a GPU.
    get_filename_component(GUFO_HIP_BIN_DIR ${CMAKE_HIP_COMPILER} DIRECTORY)
    add_test(NAME kernel_resources_test
      COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/check-kernel-resources.py
        $<TARGET_FILE:gufo>
        --baseline ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/kernel-resources.json
        --bundler ${GUFO_HIP_BIN_DIR}/clang-offload-bundler)
    set_tests_properties(kernel_resources_test PROPERTIES
      LABELS "cpu;kernels" TIMEOUT 120)
  endif()

  if(TARGET gufo_qwen_qwen4exp_model)
    add_subdirectory(tests/families/qwen/qwen4exp)
  endif()
  if(TARGET gufo_qwen38_flash_next)
    add_subdirectory(tests/models/qwen38_flash_next)
  endif()
  if(TARGET gufo_qwen4_35b_a3b)
    add_subdirectory(tests/models/qwen4_35b_a3b)
  endif()

  if(ENGINE_ENABLE_HIP)
    add_executable(chat_template_hf_token_golden_test
      tests/models/chat_template_hf_token_golden_test.cpp)
    target_link_libraries(chat_template_hf_token_golden_test PRIVATE gufo_core
      gufo_qwen_text)
    target_compile_definitions(chat_template_hf_token_golden_test PRIVATE
      GUFO_CHAT_TEMPLATE_HF_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/chat_template_hf_goldens.json")
    add_test(NAME chat_template_hf_token_golden_test
      COMMAND chat_template_hf_token_golden_test)
    set_tests_properties(chat_template_hf_token_golden_test PROPERTIES
      LABELS "gpu;hip;tokenization;chat_template;qwen;external-model"
      SKIP_RETURN_CODE 77)
  endif()

  add_executable(component_text_cache_test
    tests/serving/text/component_text_cache_test.cpp)
  target_link_libraries(component_text_cache_test PRIVATE gufo_cache_fake
    gufo_serving)
  add_test(NAME component_text_cache_test COMMAND component_text_cache_test)
  # Start the long persistence suite early while other contracts fill the
  # remaining CTest slots. Costs order tests; they do not change timeouts.
  set_tests_properties(component_text_cache_test PROPERTIES
    LABELS "cpu;server;cache;state;lifecycle" COST 70)

  add_executable(text_model_runner_test tests/serving/text/text_model_runner_test.cpp)
  target_link_libraries(text_model_runner_test PRIVATE gufo_cache_fake gufo_serving
    ${GUFO_QWEN_FAMILY_LIBRARIES})
  add_test(NAME text_model_runner_test COMMAND text_model_runner_test)
  set_tests_properties(text_model_runner_test PROPERTIES
    LABELS "cpu;server;runner;cache;state;lifecycle")

  add_executable(layered_prefill_conformance_test
    tests/serving/text/layered_prefill_conformance_test.cpp)
  target_link_libraries(layered_prefill_conformance_test PRIVATE
    gufo_cache_fake gufo_test_support)
  add_test(NAME layered_prefill_conformance_test
    COMMAND layered_prefill_conformance_test)
  set_tests_properties(layered_prefill_conformance_test PROPERTIES
    LABELS "cpu;server;scheduler;runner" TIMEOUT 30)

  # the disk-store suite exercises permission faults with chmod and lstat
  if (NOT WIN32)
  endif()

  add_executable(logit_sampler_test tests/runtime/sampling/logit_sampler_test.cpp)
  target_link_libraries(logit_sampler_test PRIVATE gufo_core)
  add_test(NAME logit_sampler_test COMMAND logit_sampler_test)
  set_tests_properties(logit_sampler_test PROPERTIES
    LABELS "cpu;server;sampling")

  add_executable(text_generation_scheduler_test
    tests/serving/text/text_generation_scheduler_test.cpp)
  target_link_libraries(text_generation_scheduler_test PRIVATE gufo_cache_fake gufo_http gufo_llm_cli
    gufo_serving)
  # Text models load only in HIP builds; the CPU build rejects every load.
  if (ENGINE_ENABLE_HIP)
    add_executable(serve_provider_options_test
      tests/cli/serve_provider_options_test.cpp)
    target_link_libraries(serve_provider_options_test PRIVATE gufo_serving
      gufo_llm_cli)
    add_test(NAME serve_provider_options_test
      COMMAND serve_provider_options_test)
    set_tests_properties(serve_provider_options_test PROPERTIES
      LABELS "gpu;server;cli;extensions")
  endif()

  add_test(NAME text_generation_scheduler_test
    COMMAND text_generation_scheduler_test)
  set_tests_properties(text_generation_scheduler_test PROPERTIES
    LABELS "cpu;server;scheduler;queue;state;lifecycle;cancellation")

  add_executable(prompt_cli_test
    tests/cli/prompt/prompt_test.cpp
    tests/support/cli_command_line.cpp
  )
  target_link_libraries(prompt_cli_test PRIVATE gufo_llm_cli gufo_cli_host)
  gufo_target_extensions(prompt_cli_test EXTENSIONS ${gufo_selected_extensions})

  add_test(NAME prompt_cli_test COMMAND prompt_cli_test)
  set_tests_properties(prompt_cli_test PROPERTIES LABELS "cpu;server;cli")

  # The bench options test also checks Flash-Next's YaRN rule.
  if (TARGET gufo_qwen38_flash_next)
    add_executable(bench_cli_test
      tests/cli/bench/bench_test.cpp
      tests/support/cli_command_line.cpp
    )
    target_link_libraries(bench_cli_test PRIVATE gufo_llm_cli gufo_cli_host
      gufo_qwen38_flash_next)
    gufo_target_extensions(bench_cli_test EXTENSIONS ${gufo_selected_extensions})

    add_test(NAME bench_cli_test COMMAND bench_cli_test)
    set_tests_properties(bench_cli_test PROPERTIES LABELS "cpu;server;cli")
  endif()

  add_executable(text_cli_dispatch_test tests/cli/text_cli_dispatch_test.cpp
    tests/support/cli_command_line.cpp)
  target_link_libraries(text_cli_dispatch_test PRIVATE gufo_llm_cli
    gufo_cli_host)
  foreach(command prompt chat bench)
    add_test(NAME text_cli_dispatch_${command}
      COMMAND text_cli_dispatch_test ${command})
    set_tests_properties(text_cli_dispatch_${command} PROPERTIES LABELS "cpu;cli;extensions")
  endforeach()

  add_executable(extension_diagnostics_test
    tests/cli/extension_diagnostics_test.cpp
    src/cli/extension_diagnostics.cpp)
  target_link_libraries(extension_diagnostics_test PRIVATE gufo_ext_runtime)
  add_test(NAME extension_diagnostics_test COMMAND extension_diagnostics_test)
  set_tests_properties(extension_diagnostics_test PROPERTIES LABELS "cpu;cli;extensions")

  # H3 host contracts share an object with generation. In HIP builds that
  # object references the backend implementations, so tests need both tiers.
  set(gufo_minimax_h3_test_libraries gufo_minimax_h3)
  if (TARGET gufo_minimax_h3_hip)
    list(APPEND gufo_minimax_h3_test_libraries gufo_minimax_h3_hip)
  endif()

  if (TARGET gufo_minimax_h3)
    add_executable(video_cli_test
      tests/cli/video/video_test.cpp
      src/cli/video/video.cpp
    )
    target_link_libraries(video_cli_test PRIVATE gufo_core ${gufo_minimax_h3_test_libraries} gufo_ext_runtime)
    gufo_target_extensions(video_cli_test EXTENSIONS ${gufo_selected_extensions})
    add_test(NAME video_cli_test COMMAND video_cli_test)
    set_tests_properties(video_cli_test PROPERTIES
      LABELS "cpu;server;cli;minimax-h3;quality")

    add_executable(video_jobs_test
      tests/serving/vision/video_jobs_test.cpp
      src/serving/vision/video_jobs/cpp/video_jobs.cpp
    )
    target_link_libraries(video_jobs_test PRIVATE gufo_logging gufo_core
      ${gufo_minimax_h3_test_libraries} gufo_cache gufo_ext_runtime)
    add_test(NAME video_jobs_test COMMAND video_jobs_test)
    set_tests_properties(video_jobs_test PROPERTIES
      LABELS "cpu;server;video;minimax-h3;queue;cancellation;quality")

    # The Rust video job service against the frozen C++ one it replaced.
    add_executable(video_jobs_reference_test
      tests/serving/vision/video_jobs_reference_test.cpp
      tests/serving/vision/video_jobs_reference.cpp
      src/serving/vision/video_jobs/cpp/video_jobs.cpp
    )
    target_link_libraries(video_jobs_reference_test PRIVATE gufo_logging gufo_core
      ${gufo_minimax_h3_test_libraries} gufo_cache gufo_ext_runtime)
    add_test(NAME video_jobs_reference_test COMMAND video_jobs_reference_test)
    set_tests_properties(video_jobs_reference_test PROPERTIES
      LABELS "cpu;server;video;minimax-h3;queue;cancellation;correctness")

    add_executable(video_api_test
      tests/serving/api/video_api_test.cpp
      src/serving/api/video_api.cpp
      src/serving/vision/video_jobs/cpp/video_jobs.cpp
    )
    target_link_libraries(video_api_test PRIVATE gufo_logging gufo_core
      ${gufo_minimax_h3_test_libraries} gufo_cache gufo_ext_runtime)
    add_test(NAME video_api_test COMMAND video_api_test)
    set_tests_properties(video_api_test PROPERTIES
      LABELS "cpu;server;api;video;minimax-h3;quality")

    # The Rust video request decoder against the frozen C++ handler; no
    # sockets, device, model or job storage.
    add_executable(video_request_test
      tests/serving/api/video_request_test.cpp
      tests/serving/api/video_api_reference.cpp
      src/serving/api/multipart.cpp
      src/serving/api/video_api.cpp
      src/serving/vision/video_jobs/cpp/video_jobs.cpp
    )
    target_link_libraries(video_request_test PRIVATE gufo_logging gufo_core
      ${gufo_minimax_h3_test_libraries} gufo_cache gufo_ext_runtime)
    add_test(NAME video_request_test COMMAND video_request_test)
    set_tests_properties(video_request_test PROPERTIES
      LABELS "cpu;server;api;video;minimax-h3;correctness")
  endif()

  add_test(NAME h3_profile_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_profile_test.py)
  set_tests_properties(h3_profile_test PROPERTIES
    LABELS "cpu;profiling;video;minimax-h3;quality;h3-qualification")

  add_test(NAME h3_preset_quality_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_preset_quality_test.py)
  set_tests_properties(h3_preset_quality_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;quality;video;audio;h3-qualification")

  add_test(NAME h3_rng_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_rng_test.py)
  set_tests_properties(h3_rng_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;quality;h3-qualification")

  add_test(NAME h3_latent_quality_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_latent_quality_test.py)
  set_tests_properties(h3_latent_quality_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;quality;h3-qualification")

  add_test(NAME h3_cache_control_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_cache_control_test.py)
  set_tests_properties(h3_cache_control_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;profiling;h3-qualification")

  add_test(NAME h3_profile_report_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_profile_report_test.py)
  set_tests_properties(h3_profile_report_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;profiling;h3-qualification")

  add_test(NAME serving_bench_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/serving_bench_test.py)
  set_tests_properties(serving_bench_test PROPERTIES
    LABELS "cpu;tools;server;benchmarks;statistics;json")

  add_test(NAME serving_bench_null_usage_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/serving_bench_null_usage_test.py)
  set_tests_properties(serving_bench_null_usage_test PROPERTIES
    LABELS "cpu;tools;server;benchmarks;statistics;json")

  add_test(NAME interface_bench_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/interface_bench_test.py)
  set_tests_properties(interface_bench_test PROPERTIES
    LABELS "cpu;tools;server;benchmarks;statistics;json")

  add_test(NAME interface_bench_overhead_retry_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/interface_bench_overhead_retry_test.py)
  set_tests_properties(interface_bench_overhead_retry_test PROPERTIES
    LABELS "cpu;tools;server;benchmarks;statistics;json")

  add_test(NAME mixed_bench_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/mixed_bench_test.py)
  set_tests_properties(mixed_bench_test PROPERTIES
    LABELS "cpu;tools;server;benchmarks")

  add_test(NAME functional_runner_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/test_runner.py)
  set_tests_properties(functional_runner_test PROPERTIES LABELS "cpu;server;functional")
  add_test(NAME cache_workloads_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/test_cache_workloads.py)
  set_tests_properties(cache_workloads_test PROPERTIES LABELS "cpu;server;functional")
  # Unit tests of the functional suites' own checks; no server or model.
  # test_devlab, test_impact and test_report run in checks.yml.
  add_test(NAME functional_harness_test
    COMMAND ${Python3_EXECUTABLE} -m unittest
      test_agent_catalog test_agent_long test_cache_stalls test_long_context
      test_publication_wait test_qwen_recovery test_sampling_defaults
      test_service_http test_steering_batches test_tool_choice
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional)
  set_tests_properties(functional_harness_test PROPERTIES
    LABELS "cpu;functional" TIMEOUT 60)
  # the fault runner needs the Linux-only gate library
  if (NOT WIN32)
  add_test(NAME cache_disk_faults_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/cache_disk_faults_test.py
      $<TARGET_FILE:cache_disk_faults>)
  set_tests_properties(cache_disk_faults_test PROPERTIES LABELS "cpu;server;functional")
  endif()

  add_test(NAME speculative_corpus_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/speculative_corpus_test.py)
  set_tests_properties(speculative_corpus_test PROPERTIES
    LABELS "cpu;tools;benchmarks;speculative;qwen")

  add_test(NAME prof_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/prof_test.py)
  set_tests_properties(prof_test PROPERTIES
    LABELS "cpu;tools;profiling")

  add_executable(gpu_queues_test tests/runtime/diagnostics/gpu_queues_test.cpp)
  target_link_libraries(gpu_queues_test PRIVATE gufo_diagnostics gufo_platform)
  add_test(NAME gpu_queues_test COMMAND gpu_queues_test)
  set_tests_properties(gpu_queues_test PROPERTIES LABELS "cpu;diagnostics;serving")
  add_executable(linux_sysfs_test tests/runtime/diagnostics/linux_sysfs_test.cpp)
  target_link_libraries(linux_sysfs_test PRIVATE gufo_diagnostics gufo_platform)
  add_test(NAME linux_sysfs_test COMMAND linux_sysfs_test)
  # The test describes its GPUs through a fake sysfs. Hide the host's GPUs
  # from HIP builds, which would otherwise merge in HIP device 0.
  set_tests_properties(linux_sysfs_test PROPERTIES LABELS "cpu;diagnostics"
    ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")

  add_executable(bandwidth_test tests/runtime/diagnostics/bandwidth_test.cpp)
  target_compile_definitions(bandwidth_test PRIVATE TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/diagnostics"
    GUFO_TEST_EXPECTED_REVISION="${GUFO_REVISION}"
    GUFO_TEST_EXPECTED_CXX_COMPILER="${GUFO_CXX_COMPILER}")
  target_link_libraries(bandwidth_test PRIVATE gufo_diagnostics)

  add_test(NAME bandwidth_test COMMAND bandwidth_test)
  set_tests_properties(bandwidth_test PROPERTIES LABELS "cpu;diagnostics;bandwidth;bandwidth_schema;bandwidth_correctness")

  add_executable(allocation_benchmark_test
    tests/runtime/diagnostics/allocation_benchmark_test.cpp)
  target_compile_definitions(allocation_benchmark_test PRIVATE
    TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/diagnostics")
  target_link_libraries(allocation_benchmark_test PRIVATE gufo_diagnostics)
  add_test(NAME allocation_benchmark_test COMMAND allocation_benchmark_test)
  set_tests_properties(allocation_benchmark_test PROPERTIES
    LABELS "gpu;hip;rdna35;diagnostics;allocation;opt-c091")

  add_executable(text_lora_test tests/runtime/lora/text_lora_test.cpp)
  target_link_libraries(text_lora_test PRIVATE gufo_core)
  add_test(NAME text_lora_test COMMAND text_lora_test)
  set_tests_properties(text_lora_test PROPERTIES LABELS "cpu;core;gguf")

  add_executable(steering_test tests/runtime/lora/steering_test.cpp)
  target_link_libraries(steering_test PRIVATE gufo_core)
  add_test(NAME steering_test COMMAND steering_test)
  set_tests_properties(steering_test PROPERTIES LABELS "cpu;core;gguf")

  add_executable(gguf_header_test tests/formats/gguf/gguf_header_test.cpp)
  target_link_libraries(gguf_header_test PRIVATE gufo_core)
  add_test(NAME gguf_header_test COMMAND gguf_header_test)
  set_tests_properties(gguf_header_test PROPERTIES
    LABELS "cpu;core;gguf;correctness")

  add_executable(safetensors_header_test tests/formats/safetensors/safetensors_header_test.cpp)
  target_link_libraries(safetensors_header_test PRIVATE gufo_core)
  add_test(NAME safetensors_header_test COMMAND safetensors_header_test)
  set_tests_properties(safetensors_header_test PROPERTIES
    LABELS "cpu;core;safetensors;correctness")

  # the prefetch fixture uses mkstemp and mmap
  if (NOT WIN32)
  add_executable(gguf_reader_test tests/formats/gguf/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE gufo_core)

  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  set_tests_properties(gguf_reader_test PROPERTIES LABELS "cpu;core;gguf;model_config")
  endif()

  # Compares SHA-256 with OpenSSL, the implementation it replaced.
  add_executable(sha256_test tests/platform/crypto/sha256_test.cpp)
  target_link_libraries(sha256_test PRIVATE gufo_core OpenSSL::Crypto)
  add_test(NAME sha256_test COMMAND sha256_test)
  set_tests_properties(sha256_test PROPERTIES LABELS "cpu;core")

  # the digest-cache case restores mtimes with utimensat
  if (NOT WIN32)
  add_executable(gguf_identity_test tests/formats/gguf/gguf_identity_test.cpp)
  target_link_libraries(gguf_identity_test PRIVATE gufo_core)

  add_test(NAME gguf_identity_test COMMAND gguf_identity_test)
  set_tests_properties(gguf_identity_test PROPERTIES LABELS "cpu;core;gguf")
  endif()

  if (TARGET gufo_minimax_h3)
  add_executable(minimax_h3_runtime_test
    tests/models/minimax_h3_runtime_test.cpp)
  target_link_libraries(minimax_h3_runtime_test PRIVATE gufo_core ${gufo_minimax_h3_test_libraries})
  add_test(NAME minimax_h3_runtime_test COMMAND minimax_h3_runtime_test)
  set_tests_properties(minimax_h3_runtime_test PROPERTIES
    LABELS "cpu;models;minimax-h3;safetensors;residency;failure-injection")
  endif()

  if (TARGET gufo_yue2)
  add_executable(yue2_cpu_test tests/models/yue2/cpu_test.cpp)
  target_link_libraries(yue2_cpu_test PRIVATE gufo_yue2)
  add_test(NAME yue2_cpu_test COMMAND yue2_cpu_test)
  set_tests_properties(yue2_cpu_test PROPERTIES
    LABELS "cpu;models;yue2;quality")
  add_test(NAME yue2_tokenizer_test COMMAND yue2_cpu_test --external-model)
  set_tests_properties(yue2_tokenizer_test PROPERTIES
    LABELS "cpu;models;yue2;tokenizer;quality;external-model"
    SKIP_RETURN_CODE 77)
  endif()

  if (TARGET gufo_qwen3_tts)
  add_executable(qwen3_tts_loader_test
    tests/models/qwen3_tts/loader_test.cpp)
  target_link_libraries(qwen3_tts_loader_test PRIVATE gufo_qwen3_tts)
  add_test(NAME qwen3_tts_loader_test COMMAND qwen3_tts_loader_test)
  set_tests_properties(qwen3_tts_loader_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;loader;safetensors"
    SKIP_RETURN_CODE 77)

  add_executable(qwen3_tts_audio_api_test
    tests/models/qwen3_tts/audio_api_test.cpp)
  target_link_libraries(qwen3_tts_audio_api_test PRIVATE gufo_qwen3_tts gufo_test_support)
  add_test(NAME qwen3_tts_audio_api_test COMMAND qwen3_tts_audio_api_test)
  set_tests_properties(qwen3_tts_audio_api_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;server;api;audio;quality")

  # Built everywhere, so check-pr can name it; elsewhere the predictor is a
  # stub whose Supported() is false, and the test skips.
  add_executable(qwen3_tts_predictor_cpu_test
    tests/models/qwen3_tts/predictor_cpu_test.cpp
    src/models/qwen3_tts/npu/predictor_cpu.cpp)
  target_include_directories(qwen3_tts_predictor_cpu_test PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(qwen3_tts_predictor_cpu_test PRIVATE gufo_platform Threads::Threads)
  if(NOT WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set_source_files_properties(src/models/qwen3_tts/npu/predictor_cpu.cpp PROPERTIES COMPILE_OPTIONS
      "-mavx2;-mfma;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni;-O3")
  endif()
  add_test(NAME qwen3_tts_predictor_cpu_test COMMAND qwen3_tts_predictor_cpu_test)
  set_tests_properties(qwen3_tts_predictor_cpu_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;npu"
    SKIP_RETURN_CODE 77)

  add_executable(qwen3_tts_prefix_cache_test
    tests/models/qwen3_tts/prefix_cache_test.cpp)
  target_include_directories(qwen3_tts_prefix_cache_test PRIVATE
    ${PROJECT_SOURCE_DIR})
  add_test(NAME qwen3_tts_prefix_cache_test COMMAND qwen3_tts_prefix_cache_test)
  set_tests_properties(qwen3_tts_prefix_cache_test PROPERTIES
    LABELS "cpu;models;qwen3-tts")

  add_executable(qwen3_tts_audio_test
    tests/models/qwen3_tts/audio_test.cpp)
  target_link_libraries(qwen3_tts_audio_test PRIVATE gufo_qwen3_tts)
  add_test(NAME qwen3_tts_audio_test COMMAND qwen3_tts_audio_test)
  set_tests_properties(qwen3_tts_audio_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;audio;quality;resampling")

  add_executable(qwen3_tts_config_test
    tests/models/qwen3_tts/config_test.cpp)
  target_link_libraries(qwen3_tts_config_test PRIVATE gufo_qwen3_tts)
  add_test(NAME qwen3_tts_config_test COMMAND qwen3_tts_config_test)

  add_executable(qwen3_tts_tokenizer_test
    tests/models/qwen3_tts/tokenizer_test.cpp)
  target_link_libraries(qwen3_tts_tokenizer_test PRIVATE gufo_qwen3_tts)
  add_test(NAME qwen3_tts_tokenizer_test COMMAND qwen3_tts_tokenizer_test)
  set_tests_properties(qwen3_tts_tokenizer_test PROPERTIES
    SKIP_RETURN_CODE 77)
  set_tests_properties(qwen3_tts_config_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;config;quality")

  add_executable(qwen3_tts_prompt_test
    tests/models/qwen3_tts/prompt_test.cpp)
  target_link_libraries(qwen3_tts_prompt_test PRIVATE gufo_qwen3_tts)
  add_test(NAME qwen3_tts_prompt_test COMMAND qwen3_tts_prompt_test)
  set_tests_properties(qwen3_tts_prompt_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;prompt;quality;exact")

  add_test(NAME qwen3_tts_reference_artifacts_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/qwen3_tts/reference/verify_artifacts.py
      --contract
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/qwen3_tts/reference_contract.json
      --artifacts
      ${CMAKE_CURRENT_SOURCE_DIR}/artifacts/qwen3_tts)
  set_tests_properties(qwen3_tts_reference_artifacts_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;reference;quality;exact"
    SKIP_RETURN_CODE 77)
  endif()

  if (TARGET gufo_minimax_h3)
  add_executable(minimax_h3_tokenizer_test
    tests/models/minimax_h3_tokenizer_test.cpp)
  target_link_libraries(minimax_h3_tokenizer_test PRIVATE gufo_core ${gufo_minimax_h3_test_libraries})
  add_test(NAME minimax_h3_tokenizer_test COMMAND minimax_h3_tokenizer_test)
  set_tests_properties(minimax_h3_tokenizer_test PROPERTIES
    LABELS "cpu;models;minimax-h3;tokenizer;quality")
  add_test(NAME minimax_h3_tokenizer_corpus_test
    COMMAND minimax_h3_tokenizer_test --external-model)
  set_tests_properties(minimax_h3_tokenizer_corpus_test PROPERTIES
    LABELS "cpu;models;minimax-h3;tokenizer;quality;external-model"
    SKIP_RETURN_CODE 77)

  add_executable(minimax_h3_sampling_test
    tests/models/minimax_h3_sampling_test.cpp)
  target_link_libraries(minimax_h3_sampling_test PRIVATE gufo_core ${gufo_minimax_h3_test_libraries})
  add_test(NAME minimax_h3_sampling_test COMMAND minimax_h3_sampling_test)
  set_tests_properties(minimax_h3_sampling_test PROPERTIES
    LABELS "cpu;models;minimax-h3;layout;schedule;rng;quality")

  add_executable(minimax_h3_presentation_test
    tests/models/minimax_h3_presentation_test.cpp)
  target_link_libraries(minimax_h3_presentation_test PRIVATE gufo_core ${gufo_minimax_h3_test_libraries})
  add_test(NAME minimax_h3_presentation_test COMMAND minimax_h3_presentation_test)
  set_tests_properties(minimax_h3_presentation_test PROPERTIES
    LABELS "cpu;models;minimax-h3;presentation;tokenizer;external-model"
    SKIP_RETURN_CODE 77)

  add_executable(minimax_h3_generation_test
    tests/models/minimax_h3_generation_test.cpp)
  target_link_libraries(minimax_h3_generation_test PRIVATE gufo_core ${gufo_minimax_h3_test_libraries})
  add_test(NAME minimax_h3_generation_test
    COMMAND minimax_h3_generation_test)
  set_tests_properties(minimax_h3_generation_test PROPERTIES
    LABELS "cpu;models;minimax-h3;generation;cli;quality;cancellation")

  add_executable(minimax_h3_video_vae_test
    tests/models/minimax_h3_video_vae_test.cpp)
  target_link_libraries(minimax_h3_video_vae_test PRIVATE gufo_core ${gufo_minimax_h3_test_libraries})
  add_test(NAME minimax_h3_video_vae_plan
    COMMAND minimax_h3_video_vae_test)
  set_tests_properties(minimax_h3_video_vae_plan PROPERTIES
    LABELS "cpu;models;minimax-h3;video;vae;tiling;chunking")

  add_executable(minimax_h3_media_test
    tests/models/minimax_h3_media_test.cpp)
  target_link_libraries(minimax_h3_media_test PRIVATE gufo_core ${gufo_minimax_h3_test_libraries})
  add_test(NAME minimax_h3_media_test COMMAND minimax_h3_media_test)
  set_tests_properties(minimax_h3_media_test PROPERTIES
    LABELS "cpu;models;minimax-h3;video;audio;ffmpeg;mux;quality"
    SKIP_RETURN_CODE 77)
  endif()

  add_executable(ggml_dequant_test tests/runtime/quant/ggml_dequant_test.cpp)
  target_link_libraries(ggml_dequant_test PRIVATE gufo_core)

  add_test(NAME ggml_dequant_test COMMAND ggml_dequant_test)
  set_tests_properties(ggml_dequant_test PROPERTIES LABELS "cpu;core;quant")

  add_executable(ggml_gemm_parity_test tests/runtime/quant/ggml_gemm_parity_test.cpp)
  target_link_libraries(ggml_gemm_parity_test PRIVATE gufo_core)

  add_test(NAME ggml_gemm_parity_test COMMAND ggml_gemm_parity_test)
  set_tests_properties(ggml_gemm_parity_test PROPERTIES LABELS "cpu;core;quant")

  if (TARGET gufo_qwen27b)
    add_executable(exact_token_test tests/models/qwen/exact_token_test.cpp)
    target_link_libraries(exact_token_test PRIVATE gufo_core ${GUFO_QWEN_LIBRARIES})
    add_test(NAME exact_token_test COMMAND exact_token_test)
    set_tests_properties(exact_token_test PROPERTIES LABELS "cpu;quality;tokens")
  endif()

  add_test(NAME eval_http_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_eval_http.py
      --gufo $<TARGET_FILE:gufo>
      --data ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/eval/antirez-ds4.json)
  set_tests_properties(eval_http_test PROPERTIES
    LABELS "cpu;quality;eval;http;cli;server")

  # The Rust HTTP client against the results of the curl clients it replaced,
  # through local HTTP, HTTPS and proxy fixtures: requests with the settings
  # of the `gufo eval` client and image URLs.
  add_executable(http_client_parity tests/tooling/eval/http_client_parity.cpp)
  target_include_directories(http_client_parity PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(http_client_parity PRIVATE gufo_core Threads::Threads)
  add_test(NAME http_client_parity_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tooling/eval/http_client_parity.py
      --driver $<TARGET_FILE:http_client_parity>
      --fixtures ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tls)
  set_tests_properties(http_client_parity_test PROPERTIES
    LABELS "cpu;quality;eval;http")

  # Model downloads and the registry download against results recorded from
  # the curl implementation they replaced.
  add_executable(model_download_driver
    tests/ext/extension_manager/model_download_driver.cpp)
  target_include_directories(model_download_driver PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(model_download_driver PRIVATE gufo_core Threads::Threads)
  add_test(NAME http_client_golden_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/ext/extension_manager/http_client_golden.py
      --driver $<TARGET_FILE:model_download_driver> --gufo $<TARGET_FILE:gufo>
      --fixtures ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tls
      --expected ${CMAKE_CURRENT_SOURCE_DIR}/tests/ext/extension_manager/http_client_expected.json)
  set_tests_properties(http_client_golden_test PROPERTIES
    LABELS "cpu;quality;http;cli")

  add_executable(kernel_bench_test tests/families/qwen/bench/kernel_bench_test.cpp)
  target_link_libraries(kernel_bench_test PRIVATE gufo_kernel_bench_support)
  add_test(NAME kernel_bench_test COMMAND kernel_bench_test)
  set_tests_properties(kernel_bench_test PROPERTIES
    LABELS "cpu;benchmarks;statistics;json")

  add_library(platform_library_fixture SHARED tests/platform/os/platform_library_fixture.cpp)
  set_target_properties(platform_library_fixture PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/platform/os/fixtures"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/platform/os")
  add_executable(platform_library_test tests/platform/os/platform_library_test.cpp)
  target_link_libraries(platform_library_test PRIVATE gufo_platform)
  add_dependencies(platform_library_test platform_library_fixture)
  add_test(NAME platform_library_test COMMAND platform_library_test
    "$<TARGET_FILE:platform_library_fixture>")
  set_tests_properties(platform_library_test PROPERTIES LABELS "cpu;platform")
  if(NOT WIN32)
    add_test(NAME platform_library_relocated_test COMMAND platform_library_test
      "/gufo-missing-build-path/$<TARGET_FILE_NAME:platform_library_fixture>")
    set_tests_properties(platform_library_relocated_test PROPERTIES
      LABELS "cpu;platform"
      ENVIRONMENT "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:platform_library_fixture>")
  endif()
  add_executable(platform_rdma_test tests/platform/os/platform_rdma_test.cpp)
  target_link_libraries(platform_rdma_test PRIVATE gufo_platform)
  add_test(NAME platform_rdma_test COMMAND platform_rdma_test)
  set_tests_properties(platform_rdma_test PROPERTIES LABELS "cpu;platform")
  if(NOT WIN32)
    # The leaf transcribes the libibverbs ABI; this compares it with
    # rdma-core's header wherever the compiler finds one (the Nix test build
    # and dev shell have it) and skips elsewhere. Found at every configure and
    # passed as a definition, so a compiler cache keys on it: the header comes
    # from the environment, which the cache does not see.
    include(CheckIncludeFileCXX)
    unset(GUFO_RDMA_VERBS_HEADER CACHE)
    check_include_file_cxx(infiniband/verbs.h GUFO_RDMA_VERBS_HEADER)
    add_executable(platform_rdma_abi_test
      tests/platform/os/platform_rdma_abi_test.cpp)
    target_compile_definitions(platform_rdma_abi_test PRIVATE
      GUFO_RDMA_VERBS_HEADER=$<BOOL:${GUFO_RDMA_VERBS_HEADER}>)
    add_test(NAME platform_rdma_abi_test COMMAND platform_rdma_abi_test)
    set_tests_properties(platform_rdma_abi_test PROPERTIES
      LABELS "cpu;platform" SKIP_RETURN_CODE 77)
    # The leaf's event and completion bookkeeping against a fake
    # libibverbs.so.1, current and pre-rdma-core-32, each in a directory only
    # its test puts on LD_LIBRARY_PATH.
    add_executable(platform_rdma_events_test
      tests/platform/os/platform_rdma_events_test.cpp)
    target_link_libraries(platform_rdma_events_test PRIVATE gufo_platform
      ${CMAKE_DL_LIBS})
    add_library(platform_rdma_fake_verbs_current SHARED
      tests/platform/os/platform_rdma_fake_verbs.cpp)
    add_library(platform_rdma_fake_verbs_old SHARED
      tests/platform/os/platform_rdma_fake_verbs.cpp)
    target_compile_definitions(platform_rdma_fake_verbs_old PRIVATE
      GUFO_FAKE_VERBS_OLD)
    foreach(variant current old)
      target_include_directories(platform_rdma_fake_verbs_${variant}
        PRIVATE ${PROJECT_SOURCE_DIR})
      set_target_properties(platform_rdma_fake_verbs_${variant} PROPERTIES
        OUTPUT_NAME ibverbs PREFIX lib SUFFIX .so.1
        LIBRARY_OUTPUT_DIRECTORY
          "${CMAKE_CURRENT_BINARY_DIR}/tests/platform/os/fake-verbs-${variant}")
      add_dependencies(platform_rdma_events_test
        platform_rdma_fake_verbs_${variant})
    endforeach()
    add_test(NAME platform_rdma_events_test
      COMMAND platform_rdma_events_test current)
    set_tests_properties(platform_rdma_events_test PROPERTIES
      LABELS "cpu;platform" TIMEOUT 30 ENVIRONMENT
      "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:platform_rdma_fake_verbs_current>")
    add_test(NAME platform_rdma_events_old_test
      COMMAND platform_rdma_events_test old)
    set_tests_properties(platform_rdma_events_old_test PROPERTIES
      LABELS "cpu;platform" TIMEOUT 30 ENVIRONMENT
      "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:platform_rdma_fake_verbs_old>")
    # The TP communicator's fatal path when the driver stops the link,
    # against the same fake (injected flushed completion and ENOTCONN).
    if(TARGET gufo_distributed_hip)
      add_executable(distributed_rdma_link_stop_test
        tests/runtime/distributed/rdma_link_stop_test.cpp)
      set_source_files_properties(
        tests/runtime/distributed/rdma_link_stop_test.cpp
        PROPERTIES LANGUAGE HIP)
      target_link_libraries(distributed_rdma_link_stop_test PRIVATE
        gufo_distributed_hip hip::host ${CMAKE_DL_LIBS})
      add_dependencies(distributed_rdma_link_stop_test
        platform_rdma_fake_verbs_current)
      add_test(NAME distributed_rdma_link_stop_test
        COMMAND distributed_rdma_link_stop_test)
      set_tests_properties(distributed_rdma_link_stop_test PROPERTIES
        LABELS "distributed;hip;gpu;rdna35" TIMEOUT 60 ENVIRONMENT
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:platform_rdma_fake_verbs_current>")
    endif()
  endif()

  add_library(npu_dispatch_fixture SHARED tests/platform/npu/npu_dispatch_fixture.cpp)
  set_target_properties(npu_dispatch_fixture PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS ON
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/platform/npu"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/platform/npu")
  add_executable(npu_test tests/platform/npu/npu_test.cpp)
  target_include_directories(npu_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(npu_test PRIVATE gufo_npu)
  add_dependencies(npu_test npu_dispatch_fixture)
  add_test(NAME npu_test COMMAND npu_test
    "$<TARGET_FILE:npu_dispatch_fixture>" "${CMAKE_CURRENT_BINARY_DIR}/tests/platform/npu/npu-sysfs")
  set_tests_properties(npu_test PROPERTIES LABELS "cpu;npu")
  add_executable(npu_host_ops_test tests/platform/npu/npu_host_ops_test.cpp)
  target_include_directories(npu_host_ops_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(npu_host_ops_test PRIVATE gufo_npu)
  add_test(NAME npu_host_ops_test COMMAND npu_host_ops_test)
  set_tests_properties(npu_host_ops_test PROPERTIES LABELS "cpu;npu")

  # On-device NPU checks of the in-tree designs (compiled with IRON when
  # available, see gufo_npu_design above) against double references; skipped
  # without an NPU.
  if(GUFO_NPU_DESIGNS_AVAILABLE)
    add_executable(npu_device_test tests/platform/npu/npu_device_test.cpp)
    target_include_directories(npu_device_test PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(npu_device_test PRIVATE gufo_npu)
    add_dependencies(npu_device_test npu_design_q8gemm)
    add_test(NAME npu_device_test COMMAND npu_device_test "${q8gemm_NPU_DIR}")
    set_tests_properties(npu_device_test PROPERTIES LABELS "npu" SKIP_RETURN_CODE 77)
  endif()
  if(GUFO_NPU_DESIGNS_AVAILABLE)
    add_executable(npu_bfp_device_test tests/platform/npu/npu_bfp_device_test.cpp)
    target_include_directories(npu_bfp_device_test PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(npu_bfp_device_test PRIVATE gufo_npu)
    add_dependencies(npu_bfp_device_test npu_design_bfpgemm)
    add_test(NAME npu_bfp_device_test COMMAND npu_bfp_device_test "${bfpgemm_NPU_DIR}")
    set_tests_properties(npu_bfp_device_test PROPERTIES LABELS "npu" SKIP_RETURN_CODE 77)
  endif()

  # the publish suite drives descriptors through dup2
  if (NOT WIN32)
  add_executable(platform_publish_test
    tests/platform/os/platform_publish_test.cpp src/platform/os/publish.cpp)
  target_link_libraries(platform_publish_test PRIVATE Threads::Threads)
  if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(platform_publish_test PRIVATE "-Wl,--wrap=fsync")
  endif()
  add_test(NAME platform_publish_test COMMAND platform_publish_test)
  set_tests_properties(platform_publish_test PROPERTIES LABELS "cpu;platform")
  endif()

  # POSIX checks with mmap, Windows with a file view and QueryWorkingSetEx
  add_executable(platform_prefault_test tests/platform/os/platform_prefault_test.cpp)
  target_link_libraries(platform_prefault_test PRIVATE Threads::Threads)
  add_test(NAME platform_prefault_test COMMAND platform_prefault_test)
  set_tests_properties(platform_prefault_test PROPERTIES LABELS "cpu;platform")

  include(cmake/PlatformTests.cmake)

  add_executable(hipblaslt_plan_cache_test
    tests/runtime/hip/hipblaslt_plan_cache_test.cpp)
  target_link_libraries(hipblaslt_plan_cache_test PRIVATE gufo_core)
  add_test(NAME hipblaslt_plan_cache_test COMMAND hipblaslt_plan_cache_test)
  set_tests_properties(hipblaslt_plan_cache_test PROPERTIES
    LABELS "cpu;hipblaslt;cache")

  if (ENGINE_ENABLE_HIP)
    if (TARGET gufo_qwen3_tts_hip)
    add_executable(qwen3_tts_synthesis_hip_test
      tests/models/qwen3_tts/synthesis_hip_test.cpp)
    target_link_libraries(qwen3_tts_synthesis_hip_test PRIVATE gufo_qwen3_tts gufo_qwen3_tts_hip)
    add_test(NAME qwen3_tts_synthesis_hip_test COMMAND qwen3_tts_synthesis_hip_test)
    set_tests_properties(qwen3_tts_synthesis_hip_test PROPERTIES
      LABELS "hip;gpu;models;qwen3-tts;quality;external-model;slow" SKIP_RETURN_CODE 77)
    add_executable(qwen3_tts_speech_decoder_hip_test
      tests/models/qwen3_tts/speech_decoder_hip_test.cpp)
    target_link_libraries(qwen3_tts_speech_decoder_hip_test PRIVATE
      gufo_qwen3_tts gufo_qwen3_tts_hip hip::host)
    add_test(NAME qwen3_tts_speech_decoder_hip_test
      COMMAND qwen3_tts_speech_decoder_hip_test)
    set_tests_properties(qwen3_tts_speech_decoder_hip_test PROPERTIES
      LABELS "hip;gpu;rdna35;models;qwen3-tts;speech-decoder;audio;quality;external-model;slow;opt-qwen3-tts-device-copy"
      SKIP_RETURN_CODE 77)
    add_executable(qwen3_tts_talker_hip_prefill_test
      tests/models/qwen3_tts/talker_hip_prefill_test.cpp)
    target_link_libraries(qwen3_tts_talker_hip_prefill_test PRIVATE
      gufo_qwen3_tts gufo_qwen3_tts_hip hip::host)
    add_test(NAME qwen3_tts_talker_hip_prefill_test
      COMMAND qwen3_tts_talker_hip_prefill_test)
    set_tests_properties(qwen3_tts_talker_hip_prefill_test PROPERTIES
      LABELS "hip;gpu;rdna35;models;qwen3-tts;talker;prefill;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(qwen3_tts_variant_talker_hip_test
      tests/models/qwen3_tts/variant_talker_hip_test.cpp)
    target_link_libraries(qwen3_tts_variant_talker_hip_test PRIVATE
      gufo_qwen3_tts gufo_qwen3_tts_hip hip::host)
    add_test(NAME qwen3_tts_variant_talker_hip_test
      COMMAND qwen3_tts_variant_talker_hip_test)
    set_tests_properties(qwen3_tts_variant_talker_hip_test PROPERTIES
      LABELS "hip;gpu;rdna35;models;qwen3-tts;talker;voice-design;base;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    # The NPU Base encoders against the GPU ones (needs both; label npu).
    add_executable(qwen3_tts_npu_encoders_hip_test
      tests/models/qwen3_tts/npu_encoders_test.cpp)
    target_include_directories(qwen3_tts_npu_encoders_hip_test PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(qwen3_tts_npu_encoders_hip_test PRIVATE
      gufo_qwen3_tts gufo_qwen3_tts_hip hip::host)
    # Its encoders open the bfpgemm design; build it with the test.
    if (TARGET npu_design_bfpgemm)
      add_dependencies(qwen3_tts_npu_encoders_hip_test npu_design_bfpgemm)
    endif()
    add_test(NAME qwen3_tts_npu_encoders_hip_test
      COMMAND qwen3_tts_npu_encoders_hip_test
        ${PROJECT_SOURCE_DIR}/tests/functional/fixtures/audio/clear-english-voice.wav)
    set_tests_properties(qwen3_tts_npu_encoders_hip_test PROPERTIES
      LABELS "npu;hip;gpu;models;qwen3-tts;base;external-model"
      SKIP_RETURN_CODE 77)
    add_executable(qwen3_tts_base_encoders_hip_test
      tests/models/qwen3_tts/base_encoders_hip_test.cpp)
    target_link_libraries(qwen3_tts_base_encoders_hip_test PRIVATE
      gufo_qwen3_tts gufo_qwen3_tts_hip hip::host)
    add_test(NAME qwen3_tts_base_encoders_hip_test
      COMMAND qwen3_tts_base_encoders_hip_test)
    set_tests_properties(qwen3_tts_base_encoders_hip_test PROPERTIES
      LABELS "hip;gpu;rdna35;models;qwen3-tts;base;speech-encoder;speaker-encoder;quality;external-model;slow"
      SKIP_RETURN_CODE 77)
    endif()

    if (TARGET gufo_yue2_hip)
    add_executable(yue2_hip_oracle_test tests/models/yue2/hip_oracle_test.cpp)
    target_link_libraries(yue2_hip_oracle_test PRIVATE
      gufo_yue2 gufo_yue2_hip hip::host)
    add_test(NAME yue2_hip_oracle_test COMMAND yue2_hip_oracle_test)
    set_tests_properties(yue2_hip_oracle_test PROPERTIES
      LABELS "hip;gpu;gfx1151;models;yue2;quality;external-model;slow"
      SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
    endif()

    if (TARGET gufo_minimax_h3_hip)
    add_executable(minimax_h3_runtime_hip_test
      tests/models/minimax_h3_runtime_hip_test.cpp)
    target_link_libraries(minimax_h3_runtime_hip_test PRIVATE
      gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
    add_test(NAME minimax_h3_runtime_hip_test
      COMMAND minimax_h3_runtime_hip_test)
    set_tests_properties(minimax_h3_runtime_hip_test PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_prompt_encoder_hip_test
      tests/models/minimax_h3_prompt_encoder_hip_test.hip)
    target_compile_definitions(minimax_h3_prompt_encoder_hip_test PRIVATE
      GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
    target_link_libraries(minimax_h3_prompt_encoder_hip_test PRIVATE
      gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
    add_test(NAME minimax_h3_prompt_encoder_analytic
      COMMAND minimax_h3_prompt_encoder_hip_test --analytic)
    set_tests_properties(minimax_h3_prompt_encoder_analytic PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;prompt-encoder;analytic")
    add_test(NAME minimax_h3_prompt_encoder_real
      COMMAND minimax_h3_prompt_encoder_hip_test --real)
    set_tests_properties(minimax_h3_prompt_encoder_real PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;prompt-encoder;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_sampling_hip_test
      tests/models/minimax_h3_sampling_hip_test.hip)
    target_link_libraries(minimax_h3_sampling_hip_test PRIVATE
      gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
    add_test(NAME minimax_h3_sampling_hip_test
      COMMAND minimax_h3_sampling_hip_test)
    set_tests_properties(minimax_h3_sampling_hip_test PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;sampling;euler;analytic")

    add_executable(minimax_h3_dit_hip_test
      tests/models/minimax_h3_dit_hip_test.hip)
    target_compile_definitions(minimax_h3_dit_hip_test PRIVATE
      GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
    target_link_libraries(minimax_h3_dit_hip_test PRIVATE
      gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
    add_test(NAME minimax_h3_dit_analytic
      COMMAND minimax_h3_dit_hip_test --analytic)
    set_tests_properties(minimax_h3_dit_analytic PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;dit;analytic")
    add_test(NAME minimax_h3_dit_block0_real
      COMMAND minimax_h3_dit_hip_test --real)
    set_tests_properties(minimax_h3_dit_block0_real PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;dit;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_denoiser_hip_test
      tests/models/minimax_h3_denoiser_hip_test.hip)
    target_compile_definitions(minimax_h3_denoiser_hip_test PRIVATE
      GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
    target_link_libraries(minimax_h3_denoiser_hip_test PRIVATE
      gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
    add_test(NAME minimax_h3_denoiser_smoke
      COMMAND minimax_h3_denoiser_hip_test --smoke)
    set_tests_properties(minimax_h3_denoiser_smoke PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;dit;denoiser;external-model;slow"
      SKIP_RETURN_CODE 77)
    add_test(NAME minimax_h3_denoiser_oracle
      COMMAND minimax_h3_denoiser_hip_test --oracle-forward)
    set_tests_properties(minimax_h3_denoiser_oracle PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;dit;denoiser;quality;external-model;slow"
      SKIP_RETURN_CODE 77)
    add_test(NAME minimax_h3_denoiser_production_shape_oracle
      COMMAND minimax_h3_denoiser_hip_test --oracle-512-forward)
    set_tests_properties(minimax_h3_denoiser_production_shape_oracle PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;dit;denoiser;quality;external-model;slow"
      SKIP_RETURN_CODE 77)
    add_test(NAME minimax_h3_denoiser_reuse_smoke
      COMMAND minimax_h3_denoiser_hip_test --reuse-smoke)
    set_tests_properties(minimax_h3_denoiser_reuse_smoke PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;dit;denoiser;reuse;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_video_vae_hip_test
      tests/models/minimax_h3_video_vae_hip_test.hip)
    target_compile_definitions(minimax_h3_video_vae_hip_test PRIVATE
      GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
      GUFO_H3_VIDEO_VAE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/minimax_h3/video-vae-oracle-v1.json")
    target_link_libraries(minimax_h3_video_vae_hip_test PRIVATE
      gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
    add_test(NAME minimax_h3_video_vae_real
      COMMAND minimax_h3_video_vae_hip_test)
    set_tests_properties(minimax_h3_video_vae_real PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;video;vae;quality;external-model;very-slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_video_vae_encoder_hip_test
      tests/models/minimax_h3_video_vae_encoder_hip_test.hip)
    target_compile_definitions(minimax_h3_video_vae_encoder_hip_test PRIVATE
      GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
      GUFO_H3_VAE_ENCODER_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/minimax_h3/video-vae-encoder-oracle-v1.json")
    target_link_libraries(minimax_h3_video_vae_encoder_hip_test PRIVATE
      gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
    add_test(NAME minimax_h3_video_vae_encoder_real
      COMMAND minimax_h3_video_vae_encoder_hip_test)
    set_tests_properties(minimax_h3_video_vae_encoder_real PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;video;vae;encoder;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_vision_tower_hip_test
      tests/models/minimax_h3_vision_tower_hip_test.hip)
    target_compile_definitions(minimax_h3_vision_tower_hip_test PRIVATE
      GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
      GUFO_H3_VISION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/minimax_h3/vision-tower-oracle-v1.json")
    target_link_libraries(minimax_h3_vision_tower_hip_test PRIVATE
      gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
    add_test(NAME minimax_h3_vision_tower_real
      COMMAND minimax_h3_vision_tower_hip_test)
    set_tests_properties(minimax_h3_vision_tower_real PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;vision;tower;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_audio_vae_hip_test
      tests/models/minimax_h3_audio_vae_hip_test.hip)
    target_compile_definitions(minimax_h3_audio_vae_hip_test PRIVATE
      GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
      GUFO_H3_AUDIO_VAE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/minimax_h3/audio-vae-oracle-v1.json")
    target_link_libraries(minimax_h3_audio_vae_hip_test PRIVATE
      gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
    add_test(NAME minimax_h3_audio_vae_primitives
      COMMAND minimax_h3_audio_vae_hip_test --primitives)
    set_tests_properties(minimax_h3_audio_vae_primitives PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;audio;vae;analytic")
    add_test(NAME minimax_h3_audio_vae_real
      COMMAND minimax_h3_audio_vae_hip_test --real)
    set_tests_properties(minimax_h3_audio_vae_real PROPERTIES
      LABELS "gpu;hip;rdna35;minimax-h3;audio;vae;quality;external-model;very-slow"
      SKIP_RETURN_CODE 77)
    endif()

    add_executable(hip_memory_visibility_test
      tests/runtime/hip/hip_memory_visibility_test.hip)
    target_link_libraries(hip_memory_visibility_test PRIVATE gufo_core hip::host)
    add_test(NAME hip_memory_visibility_test COMMAND hip_memory_visibility_test)
    add_test(NAME hip_memory_visibility_restricted_test
      COMMAND hip_memory_visibility_test --deny-long-term-pins)
    add_test(NAME hip_memory_visibility_driver_test COMMAND hip_memory_visibility_test)
    set_tests_properties(hip_memory_visibility_test hip_memory_visibility_restricted_test PROPERTIES
      LABELS "gpu;hip;rdna35"
      ENVIRONMENT "HSA_USERPTR_FOR_PAGED_MEM=1")
    set_tests_properties(hip_memory_visibility_driver_test PROPERTIES
      LABELS "gpu;hip;rdna35"
      ENVIRONMENT "HSA_USERPTR_FOR_PAGED_MEM=0")

    add_subdirectory(tests/runtime/lora)

    add_executable(hip_weight_upload_test tests/runtime/hip/hip_weight_upload_test.cpp)
    target_link_libraries(hip_weight_upload_test PRIVATE gufo_core)
    add_test(NAME hip_weight_upload_test COMMAND hip_weight_upload_test)
    set_tests_properties(hip_weight_upload_test PROPERTIES LABELS "hip;gpu;rdna35")

    add_executable(expert_stream_test tests/runtime/hip/expert_stream_test.cpp)
    target_link_libraries(expert_stream_test PRIVATE gufo_expert_stream_hip)
    add_test(NAME expert_stream_test COMMAND expert_stream_test)
    set_tests_properties(expert_stream_test PROPERTIES
      LABELS "hip;gpu;rdna35" SKIP_RETURN_CODE 77)

    add_executable(hipblaslt_runtime_cache_test
      tests/runtime/hip/hipblaslt_runtime_cache_test.cpp)
    target_link_libraries(hipblaslt_runtime_cache_test PRIVATE
      gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host)
    add_test(NAME hipblaslt_runtime_cache_test
      COMMAND hipblaslt_runtime_cache_test)
    set_tests_properties(hipblaslt_runtime_cache_test PROPERTIES
      LABELS "hip;gpu;hipblaslt;cache")

    add_executable(hipblaslt_dispatch_guard_test
      tests/runtime/hip/hipblaslt_dispatch_guard_test.cpp)
    target_link_libraries(hipblaslt_dispatch_guard_test PRIVATE
      gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host)
    add_test(NAME hipblaslt_dispatch_guard_test
      COMMAND hipblaslt_dispatch_guard_test)
    set_tests_properties(hipblaslt_dispatch_guard_test PROPERTIES
      LABELS "hip;gpu;hipblaslt;guard" TIMEOUT 120)

    add_executable(hipblas_gemm_null_operand_test
      tests/runtime/hip/hipblas_gemm_null_operand_test.cpp)
    target_link_libraries(hipblas_gemm_null_operand_test PRIVATE
      gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host)
    add_test(NAME hipblas_gemm_null_operand_test
      COMMAND hipblas_gemm_null_operand_test)
    set_tests_properties(hipblas_gemm_null_operand_test PROPERTIES
      LABELS "hip;gpu;hipblas;route" TIMEOUT 120)

    add_executable(hipblaslt_plan_cache_concurrency_test
      tests/runtime/hip/hipblaslt_plan_cache_concurrency_test.cpp)
    target_link_libraries(hipblaslt_plan_cache_concurrency_test PRIVATE
      gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host
      Threads::Threads)
    add_test(NAME hipblaslt_plan_cache_concurrency_test
      COMMAND hipblaslt_plan_cache_concurrency_test)
    set_tests_properties(hipblaslt_plan_cache_concurrency_test PROPERTIES
      LABELS "hip;gpu;hipblaslt;cache;concurrency" TIMEOUT 120)

    add_executable(hipblaslt_entry_stress_test
      tests/runtime/hip/hipblaslt_entry_stress_test.cpp)
    target_link_libraries(hipblaslt_entry_stress_test PRIVATE
      gufo_core ${GUFO_QWEN_FAMILY_LIBRARIES} gufo_qwen_kernels hip::host
      Threads::Threads)
    add_test(NAME hipblaslt_entry_stress_test
      COMMAND hipblaslt_entry_stress_test)
    set_tests_properties(hipblaslt_entry_stress_test PROPERTIES
      LABELS "hip;gpu;hipblaslt;concurrency" TIMEOUT 120)

    if (TARGET gufo_qwen27b)
      add_executable(persistent_deltanet_test
        tests/families/qwen/persistent_deltanet_test.cpp)
      target_link_libraries(persistent_deltanet_test PRIVATE gufo_core
        ${GUFO_QWEN_LIBRARIES} hip::host)
      add_test(NAME persistent_deltanet_test COMMAND persistent_deltanet_test)
      set_tests_properties(persistent_deltanet_test PROPERTIES
        LABELS "hip;gpu;kernels;deltanet;speculative")
    endif()

    add_executable(rdna35_acceptance_test tests/runtime/hip/rdna35_acceptance_test.cpp)
    target_link_libraries(rdna35_acceptance_test PRIVATE gufo_core hip::host roc::hipblas roc::rocblas)
    add_test(NAME rdna35_acceptance_test COMMAND rdna35_acceptance_test)
    set_tests_properties(rdna35_acceptance_test PROPERTIES LABELS "hip;gpu;benchmarks")

    add_executable(speculative_verification_test tests/runtime/speculative/test_speculative_verification.cpp)
    target_link_libraries(speculative_verification_test PRIVATE gufo_core hip::host roc::hipblas roc::rocblas)
    add_test(NAME speculative_verification_test COMMAND speculative_verification_test)
    set_tests_properties(speculative_verification_test PROPERTIES LABELS "hip;gpu;speculative")
  endif()

  if (ENGINE_ENABLE_HIP)
    add_test(NAME gufo_gpu_probe COMMAND gufo)
    set_tests_properties(gufo_gpu_probe PROPERTIES
      LABELS "platform;probe;hip;gpu")
  else()
    add_test(NAME gufo_cpu_probe COMMAND gufo)
    set_tests_properties(gufo_cpu_probe PROPERTIES
      LABELS "platform;probe;cpu")
  endif()
endif()

include(cmake/TargetGraph.cmake)
if (BUILD_TESTING)
  # Record the real link edges here, where every target
  # is defined, and let `extension_link_graph_gate` judge them.
  gufo_write_link_graph("${CMAKE_BINARY_DIR}/gufo-link-graph.json")
  add_test(NAME extension_link_graph_gate
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/check-target-graph.py
      --report ${CMAKE_BINARY_DIR}/gufo-link-graph.json
      --root ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(extension_link_graph_gate PROPERTIES
    LABELS "cpu;repository" TIMEOUT 60)
  add_test(NAME check_target_graph_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_target_graph_test.py ${CMAKE_BINARY_DIR})
  set_tests_properties(check_target_graph_test PROPERTIES
    LABELS "cpu;repository" TIMEOUT 60)
  add_test(NAME extension_sdk_layout_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/extension_sdk_layout_test.py ${CMAKE_BINARY_DIR})
  set_tests_properties(extension_sdk_layout_test PROPERTIES
    LABELS "cpu;repository" TIMEOUT 60)
endif()

if (BUILD_TESTING)
  include(cmake/Checks.cmake)
endif()
