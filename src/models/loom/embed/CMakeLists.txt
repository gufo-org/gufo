# Builds the embedding shim against the prefix that ../upstream/export_upstream.py
# wrote (-DLOOM_UPSTREAM=<prefix>).
cmake_minimum_required(VERSION 3.26)
project(loom_text_embed C CXX)
# The prefix carries the flags HRX compiles with; add none of CMake's own.
set(CMAKE_C_FLAGS "")
set(CMAKE_C_FLAGS_RELEASE "")
set(CMAKE_MSVC_RUNTIME_LIBRARY "")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
include("${LOOM_UPSTREAM}/loom_upstream.cmake")
include(loom_text_embed.cmake)
