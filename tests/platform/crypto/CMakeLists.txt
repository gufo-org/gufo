# Compares SHA-256 with OpenSSL, the implementation it replaced.
gufo_add_test(sha256_test
  SOURCES sha256_test.cpp
  LIBS gufo_core OpenSSL::Crypto
  LABELS cpu core)
