// Control-vector loader: accepted directions, normalization and rejections.
#include "src/runtime/lora/steering.hpp"

#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "tests/fixtures/gguf_builder.hpp"
#include "tests/support/temporary_directory.hpp"

using namespace gufo;
using core::GgmlType;
using lora::SteeringMode;

namespace {
constexpr std::uint64_t kHidden = 8;
constexpr std::uint32_t kLayers = 4;

struct Direction {
  std::string name;
  std::vector<float> values;
  GgmlType type{GgmlType::kF32};
};

std::filesystem::path Write(const std::string& file,
                            const std::vector<Direction>& directions,
                            const char* architecture = "controlvector",
                            const char* hint = "qwen4exp") {
  test_fixture::GgufBuilder builder;
  builder.AddMetadataString("general.architecture", architecture);
  if (hint)
    builder.AddMetadataString("controlvector.model_hint", hint);
  builder.AddMetadataUint32("controlvector.layer_count", kLayers);
  std::vector<std::uint8_t> payload;
  for (const auto& d : directions) {
    const auto offset = (payload.size() + 31) / 32 * 32;
    builder.AddTensor(d.name, {d.values.size()}, d.type, offset);
    payload.resize(offset + d.values.size() * sizeof(float));
    std::memcpy(payload.data() + offset, d.values.data(),
                d.values.size() * sizeof(float));
  }
  auto bytes = builder.Build(payload.size());
  std::copy(payload.begin(), payload.end(),
            bytes.end() - static_cast<std::ptrdiff_t>(payload.size()));
  // One unique directory per process, removed at exit: concurrent ctest
  // runs from several build trees never share files.
  static const TemporaryDirectory dir("gufo-steering-test");
  const auto path = dir.path() / file;
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  return path;
}

std::vector<float> Ramp(float scale) {
  std::vector<float> v(kHidden);
  for (std::size_t i = 0; i < v.size(); ++i)
    v[i] = scale * static_cast<float>(i + 1) * (i % 2 ? -1.0F : 1.0F);
  return v;
}

void Rejects(const std::filesystem::path& path, const std::string& needle,
             SteeringMode mode = SteeringMode::kAblation) {
  try {
    (void)lora::ReadSteeringVector(path, "qwen4exp", kHidden, kLayers, mode);
  } catch (const std::invalid_argument& e) {
    if (std::string(e.what()).find(needle) == std::string::npos) {
      std::fprintf(stderr, "unexpected error: %s (wanted %s)\n", e.what(),
                   needle.c_str());
      std::abort();
    }
    std::filesystem::remove(path);
    return;
  }
  std::fprintf(stderr, "accepted %s (wanted %s)\n", path.c_str(),
               needle.c_str());
  std::abort();
}

void CheckAccepted() {
  const auto path =
      Write("ok.gguf", {{"direction.3", Ramp(3.0F)},
                        {"direction.1", Ramp(0.5F)},
                        {"direction.2", std::vector<float>(kHidden, 0.0F)}});
  const auto ablation = lora::ReadSteeringVector(
      path, "qwen4exp", kHidden, kLayers, SteeringMode::kAblation);
  const auto addition = lora::ReadSteeringVector(
      path, "qwen4exp", kHidden, kLayers, SteeringMode::kAddition);
  // Ascending layers, the all-zero direction left out with a warning.
  assert(ablation.layers.size() == 2 && ablation.layers[0].layer == 1 &&
         ablation.layers[1].layer == 3);
  assert(ablation.warnings.size() == 1 &&
         ablation.warnings[0].find("direction.2") != std::string::npos);
  for (const auto& d : ablation.layers) {
    double square = 0;
    for (float v : d.values)
      square += double(v) * v;
    assert(std::abs(square - 1.0) < 1e-6);
  }
  // Addition keeps the file's values.
  assert(addition.layers[1].values == Ramp(3.0F));
  // The kind is part of the fingerprint.
  assert(ablation.fingerprint.size() == 64 &&
         ablation.fingerprint != addition.fingerprint);
  const auto again = lora::ReadSteeringVector(path, "qwen4exp", kHidden,
                                              kLayers, SteeringMode::kAblation);
  assert(again.fingerprint == ablation.fingerprint);
  // A mismatched hint loads with a warning.
  const auto other = lora::ReadSteeringVector(path, "inkling2", kHidden,
                                              kLayers, SteeringMode::kAddition);
  assert(other.layers.size() == 2 && other.warnings.size() == 2);
  std::filesystem::remove(path);
  // Subnormal directions normalize to finite unit vectors.
  std::vector<float> tiny(kHidden, std::numeric_limits<float>::denorm_min());
  const auto small = Write("tiny.gguf", {{"direction.0", tiny}});
  const auto unit = lora::ReadSteeringVector(small, "qwen4exp", kHidden,
                                             kLayers, SteeringMode::kAblation);
  for (float v : unit.layers[0].values)
    assert(std::isfinite(v) && std::abs(v - 1 / std::sqrt(8.0F)) < 1e-6F);
  std::filesystem::remove(small);
}

void CheckRejected() {
  Rejects(Write("arch.gguf", {{"direction.1", Ramp(1)}}, "qwen4exp"),
          "general.architecture must be controlvector");
  Rejects(Write("width.gguf", {{"direction.1", std::vector<float>(7, 1.0F)}}),
          "hidden width 8");
  Rejects(Write("layer.gguf", {{"direction.4", Ramp(1)}}), "exceeds the model");
  Rejects(Write("name.gguf", {{"direction.01", Ramp(1)}}), "direction.N");
  Rejects(Write("other.gguf", {{"steer.1", Ramp(1)}}), "direction.N");
  auto bad = Ramp(1);
  bad[3] = std::numeric_limits<float>::quiet_NaN();
  Rejects(Write("nan.gguf", {{"direction.1", bad}}), "nonfinite");
  bad[3] = std::numeric_limits<float>::infinity();
  Rejects(Write("inf.gguf", {{"direction.1", bad}}), "nonfinite",
          SteeringMode::kAddition);
  Rejects(Write("zero.gguf", {{"direction.1", std::vector<float>(kHidden)}}),
          "no nonzero direction");
  Rejects(Write("f16.gguf", {{"direction.1", Ramp(1), GgmlType::kF16}}),
          "must be F32");
  // Addition keeps the vector, so its norm must stay in float32 range.
  Rejects(
      Write("huge.gguf",
            {{"direction.1",
              std::vector<float>(kHidden, std::numeric_limits<float>::max())}}),
      "norm exceeds float32", SteeringMode::kAddition);
}
}  // namespace

int main() {
  CheckAccepted();
  CheckRejected();
  std::puts("steering_test: ok");
  return 0;
}
