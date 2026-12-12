#pragma once

#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::lora {

enum class SteeringMode : std::uint8_t { kAblation, kAddition };

// One layer's direction. Ablation keeps the unit direction; addition keeps the
// file's vector unchanged, as llama.cpp adds it.
struct SteeringDirection {
  std::uint32_t layer;
  std::vector<float> values;
};

struct SteeringVector {
  // Lowercase SHA-256 hex of the mode and the file's GGUF identity.
  std::string fingerprint;
  // Ascending layers; all-zero tensors are left out.
  std::vector<SteeringDirection> layers;
  // Nonfatal findings for the host log (a mismatched model hint, skipped
  // tensors).
  std::vector<std::string> warnings;
};

// Reads a llama.cpp control-vector GGUF (`general.architecture` =
// "controlvector", `direction.N` F32 tensors of the hidden width). Direction N
// steers the residual writes of layer N, so N must be below `layers`. Rejects
// a wrong type or width, nonfinite values and a direction whose norm overflows
// float32; warns on a `controlvector.model_hint` other than `architecture`.
SteeringVector ReadSteeringVector(
    const std::filesystem::path& path, std::string_view architecture,
    std::uint64_t hidden, std::uint32_t layers, SteeringMode mode,
    std::size_t staging_budget = std::numeric_limits<std::size_t>::max());

}  // namespace gufo::lora
