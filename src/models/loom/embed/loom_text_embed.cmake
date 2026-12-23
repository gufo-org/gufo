# libloom_text_embed.so (loom_text_embed.dll on Windows): a Loom package's text model layer behind a C API,
# for serving processes that own their own scheduling and caching. CMakeLists.txt
# includes this file after the exported upstream libraries (../upstream).
add_library(loom_text_embed SHARED "${CMAKE_CURRENT_LIST_DIR}/loom_text_embed.c")
target_include_directories(loom_text_embed PRIVATE "${CMAKE_CURRENT_LIST_DIR}")
target_link_libraries(loom_text_embed PRIVATE loom_upstream_libraries)
# Upstream has C++ objects.
set_target_properties(loom_text_embed PROPERTIES LINKER_LANGUAGE CXX)
set_target_properties(loom_text_embed PROPERTIES
  C_VISIBILITY_PRESET hidden
  OUTPUT_NAME loom_text_embed)
if(WIN32)
  target_sources(loom_text_embed PRIVATE "${CMAKE_CURRENT_LIST_DIR}/exports.def")
else()
  target_link_options(loom_text_embed PRIVATE
    "-Wl,--version-script=${CMAKE_CURRENT_LIST_DIR}/exports.map"
    "-Wl,--no-undefined")
endif()
