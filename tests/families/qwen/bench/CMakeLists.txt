gufo_add_test(kernel_bench_test
  SOURCES kernel_bench_test.cpp
  LIBS gufo_kernel_bench_support
  LABELS cpu benchmarks statistics json)
