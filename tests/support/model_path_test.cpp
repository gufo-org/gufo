// ModelPath resolves an external-model test's weights: an explicit per-test
// variable wins, then an existing $GUFO_MODELS_DIR/<store path>, else nothing.
// An override that names nothing is flagged, so ModelPath fails the test.

#include "tests/support/model_path.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

#include "src/platform/os/env.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {

int failures = 0;

void Check(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

constexpr const char* kOverride = "GUFO_MODEL_PATH_TEST_OVERRIDE";
constexpr std::string_view kFile = "qwen27-q4/Qwen3.8-27B-UD-Q4_K_XL.gguf";

}  // namespace

int main() {
  using gufo::testing::ModelPath;
  using gufo::testing::ResolveModelPath;
  namespace fs = std::filesystem;

  const TemporaryDirectory store("gufo-model-path-test");
  fs::create_directories(store.path() / "qwen3-tts");
  fs::create_directories(store.path() / "qwen27-q4");
  std::ofstream(store.path() / kFile) << "GGUF";

  gufo::platform::UnsetEnv("GUFO_MODELS_DIR");
  gufo::platform::UnsetEnv(kOverride);
  Check(ModelPath("qwen3-tts").empty(), "no store and no override: empty");
  Check(ModelPath("qwen3-tts", kOverride).empty(),
        "an unset override without a store: empty");

  Check(gufo::platform::SetEnv("GUFO_MODELS_DIR", store.path().string()),
        "set store");
  Check(ModelPath("qwen3-tts") == store.path() / "qwen3-tts",
        "a store directory entry");
  Check(ModelPath(kFile, kOverride) == store.path() / std::string(kFile),
        "a store file entry when the override is unset");
  Check(ModelPath("qwen3-asr").empty(), "a model the store lacks: empty");
  Check(ModelPath("qwen27-q4/missing.gguf").empty(),
        "a file the store lacks: empty");

  const fs::path elsewhere = store.path() / "elsewhere.gguf";
  std::ofstream(elsewhere) << "GGUF";
  Check(gufo::platform::SetEnv(kOverride, elsewhere.string()), "set override");
  Check(ModelPath(kFile, kOverride) == elsewhere,
        "an existing override wins over the store");
  Check(ModelPath("qwen3-tts") == store.path() / "qwen3-tts",
        "no override named: the store");

  // A wrong override is reported, never resolved to the store or a skip.
  const fs::path missing = store.path() / "missing.gguf";
  Check(gufo::platform::SetEnv(kOverride, missing.string()),
        "set a missing override");
  bool missing_override = false;
  Check(ResolveModelPath(kFile, kOverride, &missing_override) == missing &&
            missing_override,
        "a missing override is returned and flagged");

  gufo::platform::UnsetEnv("GUFO_MODELS_DIR");
  Check(
      ResolveModelPath("qwen3-tts", kOverride, &missing_override) == missing &&
          missing_override,
      "a missing override without a store is flagged");
  Check(gufo::platform::SetEnv(kOverride, elsewhere.string()),
        "reset override");
  Check(ModelPath("qwen3-tts", kOverride) == elsewhere,
        "the override without a store");
  gufo::platform::UnsetEnv(kOverride);

  if (failures != 0) {
    return EXIT_FAILURE;
  }
  std::cout << "model_path_test: ok\n";
  return EXIT_SUCCESS;
}
