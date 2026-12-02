# Kernel benchmark support: statistics and the JSON report shared by the
# gufo-kernel-bench tool (kernel_bench_main.cpp, declared with the other tools
# in the top-level CMakeLists.txt) and kernel_bench_test.
add_library(gufo_kernel_bench_support STATIC kernel_bench.cpp)
target_include_directories(gufo_kernel_bench_support PUBLIC ${PROJECT_SOURCE_DIR})
