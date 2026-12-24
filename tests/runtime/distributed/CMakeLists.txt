# TP=2 transport tests: RDMA device and GID selection and the exchange
# protocol (HIP-free), the column gather kernel, and the two-host exchange bench.

add_executable(distributed_rdma_gid_test rdma_gid_test.cpp)
target_include_directories(distributed_rdma_gid_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(distributed_rdma_gid_test PRIVATE gufo_distributed_host)
add_test(NAME distributed_rdma_gid_test COMMAND distributed_rdma_gid_test)
set_tests_properties(distributed_rdma_gid_test PROPERTIES LABELS "distributed;cpu")

add_executable(distributed_rdma_cable_test rdma_cable_test.cpp)
target_include_directories(distributed_rdma_cable_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(distributed_rdma_cable_test PRIVATE gufo_distributed_host)
add_test(NAME distributed_rdma_cable_test COMMAND distributed_rdma_cable_test)
set_tests_properties(distributed_rdma_cable_test PROPERTIES LABELS "distributed;cpu")

add_executable(distributed_tp_exchange_protocol_test tp_exchange_protocol_test.cpp)
target_include_directories(distributed_tp_exchange_protocol_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(distributed_tp_exchange_protocol_test PRIVATE gufo_distributed_host)
add_test(NAME distributed_tp_exchange_protocol_test
  COMMAND distributed_tp_exchange_protocol_test)
set_tests_properties(distributed_tp_exchange_protocol_test PROPERTIES
  LABELS "distributed;cpu")

# Two-rank TP=2 RDMA exchange bench (needs two hosts and an RDMA link). It
# pairs over the authenticated TP=2 link, which is Linux only.
if (ENGINE_ENABLE_HIP AND NOT WIN32)
  add_executable(distributed_tp_exchange_bench EXCLUDE_FROM_ALL tp_exchange_bench.hip.cpp)
  set_source_files_properties(tp_exchange_bench.hip.cpp PROPERTIES LANGUAGE HIP)
  target_include_directories(distributed_tp_exchange_bench PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(distributed_tp_exchange_bench PRIVATE gufo_distributed_hip
    gufo_tp_control hip::host)
endif()

if (ENGINE_ENABLE_HIP)
  add_executable(distributed_tp_gather_test tp_gather_test.cpp)
  set_source_files_properties(tp_gather_test.cpp PROPERTIES LANGUAGE HIP)
  target_include_directories(distributed_tp_gather_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(distributed_tp_gather_test PRIVATE gufo_distributed_hip hip::host)
  add_test(NAME distributed_tp_gather_test COMMAND distributed_tp_gather_test)
  set_tests_properties(distributed_tp_gather_test PROPERTIES
    LABELS "distributed;hip;gpu;rdna35;core-gpu" TIMEOUT 120)

  add_executable(distributed_tp_queue_gather_test tp_queue_gather_test.cpp)
  set_source_files_properties(tp_queue_gather_test.cpp PROPERTIES LANGUAGE HIP)
  target_include_directories(distributed_tp_queue_gather_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(distributed_tp_queue_gather_test PRIVATE gufo_distributed_hip hip::host)
  add_test(NAME distributed_tp_queue_gather_test COMMAND distributed_tp_queue_gather_test)
  set_tests_properties(distributed_tp_queue_gather_test PROPERTIES
    LABELS "distributed;hip;gpu;rdna35;core-gpu" TIMEOUT 120)

  if (NOT WIN32)
    add_executable(distributed_tp_ipc_test tp_ipc_test.cpp)
    target_include_directories(distributed_tp_ipc_test PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(distributed_tp_ipc_test PRIVATE gufo_distributed_hip hip::host)
    add_test(NAME distributed_tp_ipc_test COMMAND distributed_tp_ipc_test)
    set_tests_properties(distributed_tp_ipc_test PROPERTIES
      LABELS "distributed;hip;gpu;rdna4;core-gpu" TIMEOUT 120)
  endif()
endif()
