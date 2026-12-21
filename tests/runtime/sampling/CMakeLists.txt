gufo_add_test(sampling_test
  SOURCES sampling_test.cpp
  LIBS gufo_core
  LABELS cpu sampling)

# The Rust token sampler against the bit patterns recorded from the C++ it
# replaced.
gufo_add_test(sampling_parity_test
  SOURCES sampling_parity_test.cpp
  LIBS gufo_core
  LABELS cpu sampling
  TIMEOUT 120)
# The recorded bits depend on the C runtime's exp and log.
target_include_directories(sampling_parity_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/runtime/sampling/$<IF:$<PLATFORM_ID:Windows>,msvc,glibc>")

gufo_add_test(logit_sampler_test
  SOURCES logit_sampler_test.cpp
  LIBS gufo_core
  LABELS cpu server sampling)
