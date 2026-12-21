# POSIX checks with mmap, Windows with a file view and QueryWorkingSetEx
gufo_add_test(platform_prefault_test
  SOURCES platform_prefault_test.cpp
  LIBS Threads::Threads
  LABELS cpu platform)
