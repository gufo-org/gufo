gufo_add_test(speculative_verification_test
  SOURCES test_speculative_verification.cpp
  LIBS gufo_core hip::host roc::hipblas roc::rocblas
  LABELS hip gpu speculative core-gpu)
