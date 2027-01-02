add_library(gufo_cache_fake STATIC fake_adapter.cpp)
# The backing test injects faults with seccomp and --wrap; Linux only.
if (ENGINE_ENABLE_HIP AND NOT WIN32)
  add_executable(cache_backing_test backing_test.cpp)
  target_link_libraries(cache_backing_test PRIVATE gufo_cache_hip gufo_cache_fake)
  target_compile_options(cache_backing_test PRIVATE -UNDEBUG)
  target_link_options(cache_backing_test PRIVATE
    -Wl,--wrap=madvise
    -Wl,--wrap=hipHostMalloc -Wl,--wrap=hipMalloc
    -Wl,--wrap=hipHostRegister -Wl,--wrap=hipMallocManaged
    -Wl,--wrap=hipMemGetInfo
    -Wl,--wrap=hipStreamCreateWithFlags -Wl,--wrap=hipEventCreateWithFlags
    -Wl,--wrap=hipMemcpyAsync -Wl,--wrap=hipEventRecord
    -Wl,--wrap=hipEventQuery -Wl,--wrap=hipEventSynchronize
    -Wl,--wrap=hipStreamSynchronize)
  add_test(NAME cache_backing_test COMMAND cache_backing_test)
  add_test(NAME cache_backing_restricted_test
    COMMAND cache_backing_test --deny-long-term-pins)
  set_tests_properties(cache_backing_test cache_backing_restricted_test PROPERTIES
    LABELS "hip;gpu;rdna35;cache;core-gpu" TIMEOUT 60)
endif()
target_link_libraries(gufo_cache_fake PUBLIC gufo_cache)
# Exercise production host-side HIP resources with controlled CPU completions.
add_executable(cache_transfer_pool_test transfer_pool_test.cpp
  ${PROJECT_SOURCE_DIR}/src/runtime/hip/component_cache_resources.cpp
  ${PROJECT_SOURCE_DIR}/src/runtime/hip/committed_backing.cpp
  ${PROJECT_SOURCE_DIR}/src/runtime/hip/device_memory.cpp
  ${PROJECT_SOURCE_DIR}/src/runtime/hip/host_allocations.cpp
  ${PROJECT_SOURCE_DIR}/src/runtime/hip/transfer_pool.cpp)
target_include_directories(cache_transfer_pool_test BEFORE PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/fake_hip)
target_link_libraries(cache_transfer_pool_test PRIVATE gufo_cache_fake gufo_mem)
add_test(NAME cache_transfer_pool_test COMMAND cache_transfer_pool_test)
set_tests_properties(cache_transfer_pool_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_adapter_lifecycle_test lifecycle_test.cpp)
target_link_libraries(cache_adapter_lifecycle_test PRIVATE gufo_cache_fake)
add_test(NAME cache_adapter_lifecycle_test COMMAND cache_adapter_lifecycle_test)
set_tests_properties(cache_adapter_lifecycle_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_ledger_test ledger_test.cpp)
target_link_libraries(cache_ledger_test PRIVATE gufo_cache Threads::Threads)
add_test(NAME cache_ledger_test COMMAND cache_ledger_test)
set_tests_properties(cache_ledger_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_checkpoint_test checkpoint_test.cpp)
target_link_libraries(cache_checkpoint_test PRIVATE gufo_cache_fake)
add_test(NAME cache_checkpoint_test COMMAND cache_checkpoint_test)
set_tests_properties(cache_checkpoint_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_prefix_index_test prefix_index_test.cpp)
target_link_libraries(cache_prefix_index_test PRIVATE gufo_cache)
add_test(NAME cache_prefix_index_test COMMAND cache_prefix_index_test)
set_tests_properties(cache_prefix_index_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

if (GUFO_BUILD_TOOLS)
  add_executable(cache_slot_bench slot_bench.cpp)
  target_link_libraries(cache_slot_bench PRIVATE gufo_cache_fake)
endif()

# The event log hashes with gufo_core's SHA-256, which the platform-only
# build does not have.
if (TARGET gufo_core)
  add_executable(cache_checkpoint_events_test checkpoint_events_test.cpp)
  target_link_libraries(cache_checkpoint_events_test PRIVATE gufo_core)
  target_compile_options(cache_checkpoint_events_test PRIVATE -UNDEBUG)
  add_test(NAME cache_checkpoint_events_test COMMAND cache_checkpoint_events_test)
  set_tests_properties(cache_checkpoint_events_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)
endif()

add_executable(cache_retention_test retention_test.cpp)
target_link_libraries(cache_retention_test PRIVATE gufo_cache_fake)
add_test(NAME cache_retention_test COMMAND cache_retention_test)
set_tests_properties(cache_retention_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

if (GUFO_BUILD_TOOLS)
  add_executable(cache_retention_replay retention_replay.cpp)
  target_link_libraries(cache_retention_replay PRIVATE gufo_cache_fake)
endif()

if (GUFO_BUILD_TOOLS)
  add_executable(cache_retention_bench retention_bench.cpp)
  target_link_libraries(cache_retention_bench PRIVATE gufo_cache_fake)
endif()

add_executable(cache_idle_spill_test idle_spill_test.cpp)
target_link_libraries(cache_idle_spill_test PRIVATE gufo_cache_fake)
add_test(NAME cache_idle_spill_test COMMAND cache_idle_spill_test)
set_tests_properties(cache_idle_spill_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

if (GUFO_BUILD_TOOLS)
  add_executable(cache_disk_bench disk_bench.cpp)
  target_link_libraries(cache_disk_bench PRIVATE gufo_cache)
  target_compile_options(cache_disk_bench PRIVATE -UNDEBUG)
endif()

add_executable(cache_disk_manifest_test disk_manifest_test.cpp)
target_link_libraries(cache_disk_manifest_test PRIVATE gufo_cache gufo_rust)
add_test(NAME cache_disk_manifest_test COMMAND cache_disk_manifest_test)
set_tests_properties(cache_disk_manifest_test PROPERTIES
  LABELS "cpu;cache;correctness" TIMEOUT 60)

file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/cache-links-$<CONFIG>.txt CONTENT
  "$<TARGET_GENEX_EVAL:gufo_cache,$<TARGET_PROPERTY:gufo_cache,LINK_LIBRARIES>>\n$<TARGET_GENEX_EVAL:gufo_cache,$<TARGET_PROPERTY:gufo_cache,INTERFACE_LINK_LIBRARIES>>\n")

add_test(NAME cache_boundary_test
  COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/support/package_boundary_test.py
    ${PROJECT_SOURCE_DIR}/src/runtime/cache
    ${CMAKE_CURRENT_BINARY_DIR}/cache-links-$<CONFIG>.txt
    Threads::Threads gufo_platform gufo_rust)
set_tests_properties(cache_boundary_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_slot_test slot_test.cpp)
target_link_libraries(cache_slot_test PRIVATE gufo_cache_fake)
add_test(NAME cache_slot_test COMMAND cache_slot_test)
set_tests_properties(cache_slot_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_streaming_test streaming_test.cpp)
target_link_libraries(cache_streaming_test PRIVATE gufo_cache_fake)
add_test(NAME cache_streaming_test COMMAND cache_streaming_test)
set_tests_properties(cache_streaming_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_tiered_test tiered_test.cpp)
target_link_libraries(cache_tiered_test PRIVATE gufo_cache_fake)
add_test(NAME cache_tiered_test COMMAND cache_tiered_test)
# The token oracle is fsync bound; on its own it overlaps the rest. It runs
# once per store token mode.
add_test(NAME cache_tiered_oracle_test COMMAND cache_tiered_test oracle)
add_test(NAME cache_tiered_oracle_separate_test
  COMMAND cache_tiered_test oracle-separate)
set_tests_properties(cache_tiered_test cache_tiered_oracle_test
  cache_tiered_oracle_separate_test PROPERTIES
  LABELS "cpu;cache" TIMEOUT 120)
if (WIN32)
  # Windows has no syncfs: every published file is flushed on its own, and
  # file opens and stats cost milliseconds on a hosted runner's NTFS. With
  # 14 ms per flush (the oracle tests' Windows times) these two take about
  # 15 and 40 s, against 1 s on Linux; the opens add more.
  set_tests_properties(cache_streaming_test cache_tiered_test PROPERTIES
    TIMEOUT 120)
endif()

# These tests fork or inject faults with --wrap. Windows builds the tests
# above only.
if (NOT WIN32)
  add_executable(cache_adapter_test adapter_test.cpp)
  target_link_libraries(cache_adapter_test PRIVATE gufo_cache_fake)
  add_test(NAME cache_adapter_test COMMAND cache_adapter_test)
  set_tests_properties(cache_adapter_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

  # The missed-guard death check of cache_slot_test, observed from a fork.
  add_executable(cache_slot_posix_test slot_posix_test.cpp)
  target_link_libraries(cache_slot_posix_test PRIVATE gufo_cache_fake)
  add_test(NAME cache_slot_posix_test COMMAND cache_slot_posix_test)
  set_tests_properties(cache_slot_posix_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

  # Decisions, ledger totals and disk bytes of a scripted history, against a
  # recording. The totals are Linux libstdc++ object sizes.
  add_executable(cache_recording_test cache_recording_test.cpp)
  target_link_libraries(cache_recording_test PRIVATE gufo_cache)
  add_test(NAME cache_recording_test COMMAND cache_recording_test
    ${CMAKE_CURRENT_SOURCE_DIR}/cache_recording.txt)
  set_tests_properties(cache_recording_test PROPERTIES
    LABELS "cpu;cache;correctness" TIMEOUT 120
    # Thousands of synchronized files: in memory, where a sync costs nothing.
    ENVIRONMENT "TMPDIR=/dev/shm")

  add_executable(cache_disk_test disk_test.cpp)
  target_link_libraries(cache_disk_test PRIVATE gufo_cache)
  target_link_options(cache_disk_test PRIVATE -Wl,--wrap=read -Wl,--wrap=pread)
  add_test(NAME cache_disk_test COMMAND cache_disk_test)
  set_tests_properties(cache_disk_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

  add_executable(cache_disk_publication_test disk_publication_test.cpp)
  target_link_libraries(cache_disk_publication_test PRIVATE gufo_cache gufo_rust)
  target_link_options(cache_disk_publication_test PRIVATE
    -Wl,--wrap=fsync -Wl,--wrap=syncfs -Wl,--wrap=fstatfs
    -Wl,--wrap=fstatfs64 -Wl,--wrap=write
    -Wl,--wrap=unlinkat -Wl,--wrap=gufo_cache_manifest_encode)
  add_test(NAME cache_disk_publication_test COMMAND cache_disk_publication_test)
  set_tests_properties(cache_disk_publication_test PROPERTIES LABELS "cpu;cache" TIMEOUT 60)
  if (GUFO_BUILD_TOOLS)
    add_executable(cache_disk_publication_bench disk_publication_bench.cpp)
    target_link_libraries(cache_disk_publication_bench PRIVATE gufo_cache)
    target_compile_options(cache_disk_publication_bench PRIVATE -UNDEBUG)
  endif()

  add_executable(cache_disk_perf_test disk_perf_test.cpp)
  target_link_libraries(cache_disk_perf_test PRIVATE gufo_cache)
  target_link_options(cache_disk_perf_test PRIVATE
    -Wl,--wrap=fsync -Wl,--wrap=syncfs)
  target_compile_options(cache_disk_perf_test PRIVATE -UNDEBUG)
  add_test(NAME cache_disk_perf_test COMMAND cache_disk_perf_test)
  # Builds its sparse tiers (96 GiB of apparent bytes) before it measures
  # anything.
  set_tests_properties(cache_disk_perf_test PROPERTIES
    LABELS "cpu;cache;performance" TIMEOUT 300)
endif()

add_executable(cache_device_arch_test device_arch_test.cpp)
target_link_libraries(cache_device_arch_test PRIVATE gufo_cache)
target_compile_options(cache_device_arch_test PRIVATE -UNDEBUG)
add_test(NAME cache_device_arch_test COMMAND cache_device_arch_test)
set_tests_properties(cache_device_arch_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(tp_peer_store_test tp_peer_store_test.cpp)
target_link_libraries(tp_peer_store_test PRIVATE gufo_tp_peer_store)
target_compile_options(tp_peer_store_test PRIVATE -UNDEBUG)
add_test(NAME tp_peer_store_test COMMAND tp_peer_store_test)
set_tests_properties(tp_peer_store_test PROPERTIES LABELS "cpu;tp2;cache"
  TIMEOUT 60)
if (WIN32)
  # Each stored half is flushed twice, one at a time: about 2600 flushes,
  # near 40 s at Windows' 14 ms each, against 3 s on Linux.
  set_tests_properties(tp_peer_store_test PROPERTIES TIMEOUT 120)
endif()

# Failed disk writes, made with RLIMIT_FSIZE.
if (NOT WIN32)
  add_executable(tp_peer_store_posix_test tp_peer_store_posix_test.cpp)
  target_link_libraries(tp_peer_store_posix_test PRIVATE gufo_tp_peer_store)
  target_compile_options(tp_peer_store_posix_test PRIVATE -UNDEBUG)
  add_test(NAME tp_peer_store_posix_test COMMAND tp_peer_store_posix_test)
  set_tests_properties(tp_peer_store_posix_test PROPERTIES
    LABELS "cpu;tp2;cache" TIMEOUT 60)
endif()
