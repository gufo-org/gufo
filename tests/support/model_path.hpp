#ifndef GUFO_TESTS_SUPPORT_MODEL_PATH_HPP_
#define GUFO_TESTS_SUPPORT_MODEL_PATH_HPP_

// External-model tests find their weights in the store that `gufo model`
// installs: $GUFO_MODELS_DIR/<store id>/<entry>, with the id and entry from
// the model's extension.json ("." names the model directory itself). An
// explicit per-test variable, when set and non-empty, names a file or
// directory outside the store and wins. A wrong override fails the test:
// ModelPath exits with a failure when the override names nothing, so a typo
// never turns into a skip. A store path is returned only when it exists.
// With neither, the result is empty and the test skips: tests never read the
// default user store implicitly.

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <system_error>

namespace gufo::testing {

// ModelPath without the exit: `*missing_override` is set when the override
// is set but names nothing, and the override is returned regardless.
inline std::filesystem::path ResolveModelPath(std::string_view store_path,
                                              const char* override_variable,
                                              bool* missing_override) {
  *missing_override = false;
  std::error_code error;
  if (override_variable != nullptr) {
    const char* value = std::getenv(override_variable);
    if (value != nullptr && *value != '\0') {
      std::filesystem::path path(value);
      *missing_override = !std::filesystem::exists(path, error);
      return path;
    }
  }
  const char* store = std::getenv("GUFO_MODELS_DIR");
  if (store == nullptr || *store == '\0') {
    return {};
  }
  std::filesystem::path path = std::filesystem::path(store) /
                               std::filesystem::path(std::string(store_path));
  if (!std::filesystem::exists(path, error)) {
    return {};
  }
  return path;
}

inline std::filesystem::path ModelPath(
    std::string_view store_path, const char* override_variable = nullptr) {
  bool missing_override = false;
  std::filesystem::path path =
      ResolveModelPath(store_path, override_variable, &missing_override);
  if (missing_override) {
    std::cerr << "FAIL: " << override_variable << "=" << path.string()
              << " does not exist\n";
    std::exit(EXIT_FAILURE);
  }
  return path;
}

}  // namespace gufo::testing

#endif  // GUFO_TESTS_SUPPORT_MODEL_PATH_HPP_
