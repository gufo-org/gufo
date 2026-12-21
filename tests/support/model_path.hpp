#ifndef GUFO_TESTS_SUPPORT_MODEL_PATH_HPP_
#define GUFO_TESTS_SUPPORT_MODEL_PATH_HPP_

// External-model tests find their weights in the store that `gufo model`
// installs: $GUFO_MODELS_DIR/<store id>/<entry>, with the id and entry from
// the model's extension.json ("." names the model directory itself). An
// explicit per-test variable, when set and non-empty, names a file or
// directory outside the store and wins, whether or not it exists, so a wrong
// override fails the test. A store path is returned only when it exists. With
// neither, the result is empty and the test skips: tests never read the
// default user store implicitly.

#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

namespace gufo::testing {

inline std::filesystem::path ModelPath(
    std::string_view store_path, const char* override_variable = nullptr) {
  if (override_variable != nullptr) {
    const char* value = std::getenv(override_variable);
    if (value != nullptr && *value != '\0') {
      return std::filesystem::path(value);
    }
  }
  const char* store = std::getenv("GUFO_MODELS_DIR");
  if (store == nullptr || *store == '\0') {
    return {};
  }
  std::filesystem::path path = std::filesystem::path(store) /
                               std::filesystem::path(std::string(store_path));
  std::error_code error;
  if (!std::filesystem::exists(path, error)) {
    return {};
  }
  return path;
}

}  // namespace gufo::testing

#endif  // GUFO_TESTS_SUPPORT_MODEL_PATH_HPP_
