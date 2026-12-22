gufo_add_test(json_test
  SOURCES json_test.cpp
  LIBS gufo_core
  LABELS cpu json)

gufo_add_test(json_parse_test
  SOURCES json_parse_test.cpp
  LIBS gufo_json
  LABELS cpu json correctness)

# Compares the Rust JSON writer with json::Value::dump; the Rust header
# comes from gufo_rust.
gufo_add_test(json_write_test
  SOURCES json_write_test.cpp
  LIBS gufo_json gufo_rust
  LABELS cpu json correctness)
