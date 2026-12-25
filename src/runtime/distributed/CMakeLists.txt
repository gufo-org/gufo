# TP=2 tensor transport shared by the models that run as a pair: the RDMA
# communicator over src/platform/os/rdma, its exchange protocol, GID choice
# and the GPU side of queued exchanges.

# HIP-free parts: RDMA device and GID selection and the exchange protocol.
add_library(gufo_distributed_host STATIC EXCLUDE_FROM_ALL
  rdma_cable.cpp
  rdma_gid.cpp
  tp_exchange_protocol.cpp)
set_target_properties(gufo_distributed_host PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
target_include_directories(gufo_distributed_host PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(gufo_distributed_host PUBLIC cxx_std_20)
target_link_libraries(gufo_distributed_host PUBLIC gufo_platform)

if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

add_library(gufo_distributed_hip STATIC EXCLUDE_FROM_ALL
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/ipc_communicator.cpp>"
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/rdma_communicator.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/rdma_communicator_windows.cpp>"
  pair_communicator.cpp
  tp_all_reduce.cpp
  tp_exchange_kernels.hip.cpp)
set_source_files_properties(tp_exchange_kernels.hip.cpp
  TARGET_DIRECTORY gufo_distributed_hip
  PROPERTIES LANGUAGE HIP)
set_target_properties(gufo_distributed_hip PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
target_compile_options(gufo_distributed_hip PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O2>
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
target_include_directories(gufo_distributed_hip PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_distributed_hip PUBLIC
  gufo_distributed_host
  gufo_platform
  hip::host
  Threads::Threads)
