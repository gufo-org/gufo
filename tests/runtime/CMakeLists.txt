# Every ICU service Gufo calls works with the ICU data it ships with.
gufo_add_test(icu_data_test
  SOURCES icu_data_test.cpp
  LIBS ICU::uc ICU::i18n
  LABELS cpu correctness)
