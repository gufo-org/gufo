# `gufo serve` usage errors from the serving entry; no model loads.
gufo_add_test(serve_launch_test
  SOURCES serve_launch_test.cpp
  LIBS gufo_serve_launch
  LABELS cpu server cli)
