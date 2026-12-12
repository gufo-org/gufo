#include "src/runtime/lora/steering.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <utility>

#include "src/formats/gguf/cpp/gguf_identity.hpp"
#include "src/platform/crypto/sha256.hpp"

namespace gufo::lora {
namespace {
// "direction.N" with a canonical decimal N, or nullopt.
std::optional<std::uint32_t> DirectionLayer(std::string_view name) {
  constexpr std::string_view prefix = "direction.";
  if (!name.starts_with(prefix))
    return std::nullopt;
  const auto digits = name.substr(prefix.size());
  if (digits.empty() || (digits.size() > 1 && digits.front() == '0'))
    return std::nullopt;
  std::uint32_t layer = 0;
  const auto [end, ec] =
      std::from_chars(digits.data(), digits.data() + digits.size(), layer);
  if (ec != std::errc{} || end != digits.data() + digits.size())
    return std::nullopt;
  return layer;
}
}  // namespace

SteeringVector ReadSteeringVector(const std::filesystem::path& path,
                                  std::string_view architecture,
                                  std::uint64_t hidden, std::uint32_t layers,
                                  SteeringMode mode,
                                  std::size_t staging_budget) try {
  std::string error;
  // Hashing and the copied directions observe the same bytes.
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const std::streamoff size = file.tellg();
  if (size < 0 || !std::in_range<std::size_t>(size) ||
      !std::in_range<std::streamsize>(size))
    throw std::invalid_argument("cannot read steering vector file size");
  if (static_cast<std::size_t>(size) > staging_budget)
    throw std::invalid_argument(
        "file exceeds available registration staging memory");
  staging_budget -= static_cast<std::size_t>(size);
  const auto bytes =
      std::make_unique_for_overwrite<char[]>(static_cast<std::size_t>(size));
  if (!file.seekg(0) || !file.read(bytes.get(), size))
    throw std::invalid_argument("cannot read complete steering vector file");
  auto reader = core::GgufReader::OpenMemory(
      bytes.get(), static_cast<std::size_t>(size), &error,
      {.single_file = true, .descriptor_allowance = &staging_budget});
  if (!reader)
    throw std::invalid_argument(error);
  if (reader->GetMetadataString("general.architecture") != "controlvector")
    throw std::invalid_argument("general.architecture must be controlvector");
  SteeringVector result;
  if (const auto hint = reader->GetMetadataString("controlvector.model_hint");
      hint && *hint != architecture)
    result.warnings.push_back("controlvector.model_hint " + std::string(*hint) +
                              " differs from " + std::string(architecture));
  std::vector<bool> seen(layers);
  for (const auto& info : reader->GetTensors()) {
    const std::string name(info.name);
    const auto layer = DirectionLayer(info.name);
    if (!layer)
      throw std::invalid_argument(name + " is not a direction.N tensor");
    if (*layer >= layers)
      throw std::invalid_argument(name + " exceeds the model's " +
                                  std::to_string(layers) + " layers");
    if (seen[*layer])
      throw std::invalid_argument(name + " is duplicated");
    seen[*layer] = true;
    if (info.type != core::GgmlType::kF32)
      throw std::invalid_argument(name + " must be F32");
    if (info.dimensions.size() != 1 || info.dimensions[0] != hidden)
      throw std::invalid_argument(name + " must hold the hidden width " +
                                  std::to_string(hidden));
    if (!info.sized || !info.data || info.size_bytes != hidden * sizeof(float))
      throw std::invalid_argument(name + " has an invalid byte extent");
    if (hidden > staging_budget / sizeof(float))
      throw std::invalid_argument(name +
                                  " exceeds available FP32 staging memory");
    staging_budget -= static_cast<std::size_t>(hidden) * sizeof(float);
    std::vector<float> values(hidden);
    // Tensor alignment is the file's: copy before reading floats.
    std::memcpy(values.data(), info.data, values.size() * sizeof(float));
    double square = 0;
    for (float v : values) {
      if (!std::isfinite(v))
        throw std::invalid_argument(name + " contains a nonfinite value");
      square += double(v) * v;
    }
    if (square == 0) {
      result.warnings.push_back(name + " is all zero and steers nothing");
      continue;
    }
    if (mode == SteeringMode::kAblation) {
      // Divide in double so subnormal directions normalize to finite values.
      const double norm = std::sqrt(square);
      for (auto& v : values)
        v = static_cast<float>(double(v) / norm);
    } else if (!(std::sqrt(square) <= std::numeric_limits<float>::max())) {
      throw std::invalid_argument(name + " norm exceeds float32 range");
    }
    result.layers.push_back({*layer, std::move(values)});
  }
  if (result.layers.empty())
    throw std::invalid_argument("no nonzero direction.N tensor");
  std::ranges::sort(result.layers, {}, &SteeringDirection::layer);
  crypto::Sha256Hasher hasher;
  const std::string tag = mode == SteeringMode::kAblation
                              ? "gufo-steering-ablation-v1:"
                              : "gufo-steering-addition-v1:";
  const auto identity = tag + core::GgufIdentityHex(*reader);
  hasher.Update({reinterpret_cast<const std::uint8_t*>(identity.data()),
                 identity.size()});
  result.fingerprint = hasher.FinishHex();
  return result;
} catch (const std::invalid_argument& e) {
  throw std::invalid_argument(path.string() + ": " + e.what());
}

}  // namespace gufo::lora
