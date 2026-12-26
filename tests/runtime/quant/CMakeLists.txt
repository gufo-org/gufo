gufo_add_test(ggml_dequant_test
  SOURCES ggml_dequant_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)

gufo_add_test(ggml_gemm_parity_test
  SOURCES ggml_gemm_parity_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)

gufo_add_test(tensor_format_test
  SOURCES tensor_format_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)
