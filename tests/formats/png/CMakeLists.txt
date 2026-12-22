# The test writes its PNG cases itself, with stored deflate blocks.
gufo_add_test(png_test
  SOURCES png_test.cpp
  LIBS gufo_core
  LABELS cpu image correctness)
