# Tests of the OS leaves, shared by the Linux build and the Windows
# platform-only build (GUFO_PLATFORM_ONLY).
add_executable(platform_mapped_file_test
  tests/platform/os/platform_mapped_file_test.cpp src/platform/os/mapped_file.cpp
  "$<$<NOT:$<PLATFORM_ID:Windows>>:src/platform/os/fs_posix.cpp>"
  "$<$<PLATFORM_ID:Windows>:src/platform/os/fs_windows.cpp>")
add_test(NAME platform_mapped_file_test COMMAND platform_mapped_file_test)
set_tests_properties(platform_mapped_file_test PROPERTIES
  LABELS "cpu;platform")
add_executable(platform_fs_test
  tests/platform/os/platform_fs_test.cpp
  "$<$<NOT:$<PLATFORM_ID:Windows>>:src/platform/os/fs_posix.cpp>"
  "$<$<PLATFORM_ID:Windows>:src/platform/os/fs_windows.cpp>"
  src/platform/os/mapped_file.cpp)
add_test(NAME platform_fs_test COMMAND platform_fs_test)
set_tests_properties(platform_fs_test PROPERTIES LABELS "cpu;platform")
add_executable(platform_executable_path_test
  tests/platform/os/platform_executable_path_test.cpp src/platform/os/os_info.cpp
  src/platform/os/program_path.cpp)
target_link_libraries(platform_executable_path_test PRIVATE
  "$<$<PLATFORM_ID:Windows>:bcrypt;psapi>")
add_test(NAME platform_executable_path_test COMMAND platform_executable_path_test)
set_tests_properties(platform_executable_path_test PROPERTIES
  LABELS "cpu;platform")
add_executable(platform_gpu_runtime_defaults_test
  tests/platform/os/platform_gpu_runtime_defaults_test.cpp
  src/platform/os/gpu_runtime_defaults.cpp src/platform/os/env.cpp)
add_test(NAME platform_gpu_runtime_defaults_test
  COMMAND platform_gpu_runtime_defaults_test)
set_tests_properties(platform_gpu_runtime_defaults_test PROPERTIES
  LABELS "cpu;platform")
add_executable(platform_cpu_topology_test
  tests/platform/os/platform_cpu_topology_test.cpp src/platform/os/cpu_topology.cpp)
add_test(NAME platform_cpu_topology_test COMMAND platform_cpu_topology_test)
set_tests_properties(platform_cpu_topology_test PROPERTIES
  LABELS "cpu;platform" SKIP_RETURN_CODE 77)
add_executable(platform_storage_medium_test
  tests/platform/os/platform_storage_medium_test.cpp
  src/platform/os/storage_medium.cpp src/platform/os/mapped_file.cpp
  "$<$<NOT:$<PLATFORM_ID:Windows>>:src/platform/os/storage_medium_linux.cpp>"
  "$<$<PLATFORM_ID:Windows>:src/platform/os/storage_medium_windows.cpp>"
  "$<$<NOT:$<PLATFORM_ID:Windows>>:src/platform/os/fs_posix.cpp>"
  "$<$<PLATFORM_ID:Windows>:src/platform/os/fs_windows.cpp>")
add_test(NAME platform_storage_medium_test COMMAND platform_storage_medium_test)
set_tests_properties(platform_storage_medium_test PROPERTIES
  LABELS "cpu;platform")
add_executable(platform_utf8_console_test
  tests/platform/os/platform_utf8_console_test.cpp
  "$<$<NOT:$<PLATFORM_ID:Windows>>:src/platform/os/utf8_console_posix.cpp>"
  "$<$<PLATFORM_ID:Windows>:src/platform/os/utf8_console_windows.cpp>")
add_test(NAME platform_utf8_console_test COMMAND platform_utf8_console_test)
set_tests_properties(platform_utf8_console_test PROPERTIES
  LABELS "cpu;platform")
add_executable(platform_pages_test
  tests/platform/os/platform_pages_test.cpp
  "$<$<NOT:$<PLATFORM_ID:Windows>>:src/platform/os/pages_posix.cpp>"
  "$<$<PLATFORM_ID:Windows>:src/platform/os/pages_windows.cpp>"
  "$<$<PLATFORM_ID:Windows>:src/platform/os/page_pin_windows.cpp>")
target_link_libraries(platform_pages_test PRIVATE Threads::Threads)
add_test(NAME platform_pages_test COMMAND platform_pages_test)
set_tests_properties(platform_pages_test PROPERTIES LABELS "cpu;platform")
