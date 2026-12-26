# A speech recognition model without weights, which program_test.py installs
# into a private store to run `gufo transcribe`.
gufo_extension_target(NAME transcribe_fixture_registration
  SOURCES registration.cpp LINK_LIBRARIES gufo_ext_runtime)
gufo_extension_target(NAME transcribe_fixture_provider SOURCES provider.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core)
