add_library(gufo_cache STATIC completion.cpp identity.cpp ledger.cpp checkpoint.cpp prefix_index.cpp slot.cpp retention.cpp disk.cpp disk_catalog.cpp streaming.cpp)
target_include_directories(gufo_cache PUBLIC ${PROJECT_SOURCE_DIR})
# disk.cpp consumes the platform leaves and the Rust manifest codec.
target_link_libraries(gufo_cache PUBLIC Threads::Threads gufo_platform)
target_link_libraries(gufo_cache PRIVATE gufo_rust)
# Rank 1's store of rank 0's checkpoint halves. TP=2 serving is Linux only; on
# Windows only its tests build this.
add_library(gufo_tp_peer_store STATIC EXCLUDE_FROM_ALL tp_peer_store.cpp)
target_link_libraries(gufo_tp_peer_store PUBLIC gufo_cache gufo_logging)
if (BUILD_TESTING)
  target_compile_options(gufo_cache PRIVATE -UNDEBUG)
  target_compile_definitions(gufo_cache PUBLIC GUFO_CACHE_TESTING)
endif()
if (GUFO_BUILD_TOOLS)
  add_executable(cache_ledger_bench ${PROJECT_SOURCE_DIR}/tests/runtime/cache/ledger_bench.cpp)
  target_link_libraries(cache_ledger_bench PRIVATE gufo_cache)
endif()

if (GUFO_BUILD_TOOLS)
  add_executable(cache_prefix_index_bench ${PROJECT_SOURCE_DIR}/tests/runtime/cache/prefix_index_bench.cpp)
  target_link_libraries(cache_prefix_index_bench PRIVATE gufo_cache)
  add_executable(cache_tiered_bench ${PROJECT_SOURCE_DIR}/tests/runtime/cache/tiered_bench.cpp)
  target_link_libraries(cache_tiered_bench PRIVATE gufo_cache)
endif()
