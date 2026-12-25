# Model downloads and the registry download against results recorded from
# the curl implementation they replaced, http_client_expected.json.
gufo_add_cargo_test(http_client_golden_test
  PACKAGE gufo-extension-manager MODULE transfer::tests::
  LABELS cpu quality http cli
  TIMEOUT 120)
