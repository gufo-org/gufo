# POSIX checks with mmap, Windows with a file view and QueryWorkingSetEx
gufo_add_test(platform_prefault_test
  SOURCES platform_prefault_test.cpp
  LIBS Threads::Threads
  LABELS cpu platform)

# Plays the hanging and disobedient programs itself
gufo_add_test(platform_watched_process_test
  SOURCES platform_watched_process_test.cpp
  LIBS gufo_platform
  LABELS cpu platform
  TIMEOUT 60)
