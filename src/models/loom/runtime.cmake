# The Loom runtime the loom extension loads: libloom_text_embed
# (loom_text_embed.dll on Windows), Loom's text model layer behind the C API in
# embed/. It drives AMD GPUs through Loom's own driver and needs no ROCm.
#
# A `loom-text-embed` pkg-config module is used when one is found (the Nix
# build provides it, .devops/nix/hrx/loom-runtime.nix). Otherwise the library
# is built here from the hrx-system release that loom-fun packages target;
# HRX's configure step downloads its own pinned dependencies.
#
# Sets GUFO_LOOM_LIBRARY (the library as built) and the target
# gufo_loom_runtime, and installs the library where the runner looks for it:
# beside gufo.exe on Windows, <prefix>/lib/gufo elsewhere.

include_guard(GLOBAL)

# hrx-system v0.3.0 (hrx-loom 0.3.0). Keep in step with
# LOOM_TEXT_EMBED_HRX_LOOM in embed/loom_text_embed.h and
# .devops/nix/hrx/loom-runtime.nix.
set(GUFO_LOOM_HRX_VERSION 0.3.0)
set(GUFO_LOOM_HRX_REVISION e2c41a720363911c04606ce0f4417e2d55630352)
set(GUFO_LOOM_HRX_SHA256 3b02486d07d32d03901f41915605a21840211db4e93b040dfa55283d68d27fd8)
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/embed/loom_text_embed.h" _gufo_loom_sdk
  REGEX "^#define LOOM_TEXT_EMBED_HRX_LOOM ")
if(NOT _gufo_loom_sdk STREQUAL "#define LOOM_TEXT_EMBED_HRX_LOOM \"${GUFO_LOOM_HRX_VERSION}\"")
  message(FATAL_ERROR "loom: embed/loom_text_embed.h names another Loom SDK than hrx-system ${GUFO_LOOM_HRX_VERSION}")
endif()

if(WIN32)
  set(_gufo_loom_name loom_text_embed.dll)
  set(_gufo_loom_destination bin)
else()
  set(_gufo_loom_name libloom_text_embed.so)
  set(_gufo_loom_destination lib/gufo)
endif()

find_package(PkgConfig QUIET)
if(PKG_CONFIG_FOUND)
  pkg_check_modules(GUFO_LOOM_PC QUIET loom-text-embed)
endif()

if(GUFO_LOOM_PC_FOUND)
  find_file(GUFO_LOOM_LIBRARY ${_gufo_loom_name}
    HINTS ${GUFO_LOOM_PC_LIBRARY_DIRS} NO_DEFAULT_PATH REQUIRED)
  add_custom_target(gufo_loom_runtime)
  message(STATUS "loom: Loom runtime from pkg-config: ${GUFO_LOOM_LIBRARY}")
else()
  if(CMAKE_VERSION VERSION_LESS 3.26 OR (WIN32 AND CMAKE_VERSION VERSION_LESS 4.2))
    message(FATAL_ERROR
      "loom: building the Loom runtime needs CMake 3.26 or newer (4.2 on Windows). "
      "Upgrade CMake, provide a loom-text-embed pkg-config module, or leave the "
      "extension out with -DGUFO_EXTENSIONS=<list>.")
  endif()
  find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
  include(ExternalProject)
  # Short paths: HRX's deepest build outputs need about 170 characters.
  set(_gufo_loom_root "${CMAKE_BINARY_DIR}/loom")
  set(GUFO_LOOM_LIBRARY "${_gufo_loom_root}/e/${_gufo_loom_name}")
  set(_gufo_loom_upstream_dir "${CMAKE_CURRENT_LIST_DIR}/upstream")
  # The upstream libraries as exported by an earlier build of the same
  # hrx-system revision, toolchain and upstream/ files; CI caches them.
  set(GUFO_LOOM_UPSTREAM "" CACHE PATH "Exported hrx-system libraries (empty: build them)")
  set(_gufo_loom_args
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
    # Loom's static libraries link into the shared embedding library.
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DIREE_ENABLE_POSITION_INDEPENDENT_CODE=ON
    -DIREE_BUILD_TESTS=OFF
    -DIREE_ENABLE_WERROR_FLAG=OFF
    -DLIBHRX_BUILD=OFF
    -DIREE_HAL_DRIVER_AMD_XDNA=OFF
    -DLOOM_TARGET_ALL_AMD_GPU=ON
    # Packages may ship C++ program sources (input format 'cxx').
    -DLOOM_IMPORT_CXX=ON
    -DIREE_CMAKE_TRY_FILE=${_gufo_loom_upstream_dir}/loom_upstream.cmake)
  if(WIN32)
    list(APPEND _gufo_loom_args
      -DCMAKE_PROJECT_INCLUDE=${CMAKE_CURRENT_LIST_DIR}/embed/loom_msvc_stl.cmake)
  endif()
  if(CMAKE_C_COMPILER_LAUNCHER)
    list(APPEND _gufo_loom_args
      -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}
      -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER})
  endif()
  if(GUFO_LOOM_UPSTREAM)
    if(NOT EXISTS "${GUFO_LOOM_UPSTREAM}/loom_upstream.cmake")
      message(FATAL_ERROR "loom: no exported hrx-system libraries in GUFO_LOOM_UPSTREAM=${GUFO_LOOM_UPSTREAM}")
    endif()
    file(STRINGS "${GUFO_LOOM_UPSTREAM}/loom_upstream.cmake" _gufo_loom_exported REGEX "^set\\(LOOM_UPSTREAM_REVISION ")
    if(NOT _gufo_loom_exported STREQUAL "set(LOOM_UPSTREAM_REVISION \"${GUFO_LOOM_HRX_REVISION}\")")
      message(FATAL_ERROR "loom: GUFO_LOOM_UPSTREAM=${GUFO_LOOM_UPSTREAM} was not exported from hrx-system ${GUFO_LOOM_HRX_REVISION}: ${_gufo_loom_exported}")
    endif()
    set(_gufo_loom_prefix "${GUFO_LOOM_UPSTREAM}")
    add_custom_target(gufo_loom_upstream)
  else()
    set(_gufo_loom_prefix "${_gufo_loom_root}/u")
    ExternalProject_Add(gufo_loom_upstream
      URL https://github.com/ROCm/hrx-system/archive/${GUFO_LOOM_HRX_REVISION}.tar.gz
      URL_HASH SHA256=${GUFO_LOOM_HRX_SHA256}
      DOWNLOAD_EXTRACT_TIMESTAMP OFF
      PREFIX "${_gufo_loom_root}"
      SOURCE_DIR "${_gufo_loom_root}/s"
      BINARY_DIR "${_gufo_loom_root}/b"
      CMAKE_GENERATOR Ninja
      CMAKE_ARGS ${_gufo_loom_args}
      # The export reads the link command's response file.
      BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target loom_upstream -- -d keeprsp
      INSTALL_COMMAND ${Python3_EXECUTABLE} ${_gufo_loom_upstream_dir}/export_upstream.py
        <SOURCE_DIR> <BINARY_DIR> ${_gufo_loom_prefix} ${GUFO_LOOM_HRX_REVISION}
      USES_TERMINAL_CONFIGURE ON
      USES_TERMINAL_BUILD ON)
    # Another hrx-system revision starts from an empty build tree: outputs of
    # the previous one would otherwise pass as up to date, or stay behind.
    ExternalProject_Add_Step(gufo_loom_upstream fresh-build-tree
      COMMAND ${CMAKE_COMMAND} -E rm -rf <BINARY_DIR>
      COMMAND ${CMAKE_COMMAND} -E make_directory <BINARY_DIR>
      COMMENT "Emptying the build tree of 'gufo_loom_upstream'"
      DEPENDEES download
      DEPENDERS configure)
    ExternalProject_Add_StepDependencies(gufo_loom_upstream configure
      ${_gufo_loom_upstream_dir}/loom_upstream.cmake
      ${CMAKE_CURRENT_LIST_DIR}/embed/loom_msvc_stl.cmake)
    ExternalProject_Add_StepDependencies(gufo_loom_upstream install
      ${_gufo_loom_upstream_dir}/export_upstream.py)
  endif()
  # The embedding library's sources are this extension's: it builds in its own
  # tree on every change, against the exported libraries.
  ExternalProject_Add(gufo_loom_runtime
    DEPENDS gufo_loom_upstream
    PREFIX "${_gufo_loom_root}/p"
    SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/embed"
    BINARY_DIR "${_gufo_loom_root}/e"
    CMAKE_GENERATOR Ninja
    CMAKE_ARGS
      -DCMAKE_BUILD_TYPE=Release
      -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
      -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
      -DLOOM_UPSTREAM=${_gufo_loom_prefix}
    BUILD_ALWAYS ON
    BUILD_BYPRODUCTS "${GUFO_LOOM_LIBRARY}"
    INSTALL_COMMAND "")
  message(STATUS "loom: building the Loom runtime from hrx-system ${GUFO_LOOM_HRX_REVISION}")
endif()

if(WIN32)
  # Windows finds the library beside gufo.exe, also in the build tree.
  add_custom_command(TARGET gufo_loom_runtime POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${GUFO_LOOM_LIBRARY}" "${CMAKE_BINARY_DIR}"
    VERBATIM)
endif()
install(FILES "${GUFO_LOOM_LIBRARY}" DESTINATION ${_gufo_loom_destination})
if(NOT WIN32)
  # The Release library has no debug info but a full symbol table (about
  # 4 MB) that nothing loading it needs: the C API is in .dynsym. The
  # installed copy drops it, also when the install is not run with --strip;
  # the build tree's copy, which development builds load, keeps it.
  if(NOT CMAKE_STRIP)
    message(FATAL_ERROR "loom: no strip tool (CMAKE_STRIP) for the installed Loom runtime")
  endif()
  install(CODE "
    set(_gufo_loom_installed \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${_gufo_loom_destination}/${_gufo_loom_name}\")
    execute_process(COMMAND \"${CMAKE_STRIP}\" --strip-all \"\${_gufo_loom_installed}\"
      COMMAND_ERROR_IS_FATAL ANY)")
endif()
if(GUFO_LOOM_PC_FOUND)
  set(_gufo_loom_license "${GUFO_LOOM_PC_PREFIX}/share/licenses/loom-runtime/LICENSE")
else()
  set(_gufo_loom_license "${_gufo_loom_prefix}/LICENSE")
endif()
install(FILES "${_gufo_loom_license}" OPTIONAL
  DESTINATION share/licenses/gufo/third-party RENAME LICENSE.hrx-system)
