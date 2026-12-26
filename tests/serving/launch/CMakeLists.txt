# `gufo serve` usage errors from the serving entry; no model loads.
gufo_add_test(serve_launch_test
  SOURCES serve_launch_test.cpp
  LIBS gufo_serve_launch
  LABELS cpu server cli)

# A `gufo serve` process that loses its device; no model or GPU.
gufo_add_test(device_lost_shutdown_test
  SOURCES device_lost_shutdown_test.cpp
  LIBS gufo_serve_launch gufo_test_text gufo_cache_fake
  LABELS cpu server http correctness
  TIMEOUT 60
  DISCOVER)
gufo_add_test(device_lost_text_test
  SOURCES device_lost_text_test.cpp
  LIBS gufo_serve_launch gufo_cache_fake gufo_test_text
  LABELS cpu server http correctness
  TIMEOUT 60
  DISCOVER)
