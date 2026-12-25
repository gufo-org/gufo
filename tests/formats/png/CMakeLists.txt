gufo_add_test(png_test
  SOURCES png_test.cpp
  LIBS gufo_core
  LABELS cpu image correctness
  DISCOVER)

gufo_add_cargo_test(png_formats_test
  PACKAGE gufo-png MODULE tests::
  LABELS cpu image correctness
  TIMEOUT 60)
