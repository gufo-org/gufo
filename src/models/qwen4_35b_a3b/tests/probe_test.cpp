// The Qwen4-35B-A3B provider claims only its own `qwen4exp` geometry: a
// 2560-wide Qwen3.8 Flash-Next GGUF of the same architecture stays with that
// model's extension, whatever the provider order.
#include "src/models/qwen4_35b_a3b/probe.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tests/support/model_path.hpp"

namespace {

using gufo::core::GgmlType;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

// A metadata-only fixture plus one trunk expert tensor of `type`.
std::vector<std::uint8_t> Gguf(std::uint32_t width, GgmlType type,
                               const std::string& architecture = "qwen4exp") {
  std::vector<std::uint8_t> bytes;
  const auto pod = [&]<class T>(T value) {
    const auto offset = bytes.size();
    bytes.resize(offset + sizeof(value));
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
  };
  const auto text = [&](const std::string& value) {
    pod(std::uint64_t{value.size()});
    bytes.insert(bytes.end(), value.begin(), value.end());
  };
  pod(std::uint32_t{0x46554747});
  pod(std::uint32_t{3});
  pod(std::uint64_t{1});
  pod(std::uint64_t{4});
  text("general.architecture");
  pod(std::uint32_t{8});
  text(architecture);
  for (const auto& [key, value] :
       {std::pair<std::string, std::uint32_t>{"qwen4exp.block_count", 41},
        {"qwen4exp.nextn_predict_layers", 1},
        {"qwen4exp.embedding_length", width}}) {
    text(key);
    pod(std::uint32_t{4});
    pod(value);
  }
  text("blk.39.ffn_down_exps.weight");
  pod(std::uint32_t{1});
  pod(std::uint64_t{256});
  pod(static_cast<std::uint32_t>(type));
  pod(std::uint64_t{0});
  bytes.resize((bytes.size() + 31) / 32 * 32 + 2048);
  return bytes;
}

struct Claims {
  bool qwen4;
};

Claims Probe(std::uint32_t width, GgmlType type,
             const std::string& architecture = "qwen4exp") {
  const auto bytes = Gguf(width, type, architecture);
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  Require(reader != nullptr, error.c_str());
  return {gufo::models::qwen4_35b_a3b::ProbeQwen4Gguf(*reader)};
}

}  // namespace

int main() {
  try {
    for (const auto type : {GgmlType::kQ5_K, GgmlType::kQ6_K}) {
      const auto qwen4 = Probe(2048, type);
      Require(qwen4.qwen4, "the 2048-wide geometry is claimed");
      Require(!Probe(2560, type).qwen4,
              "Flash-Next's 2560-wide geometry is left to its extension");
    }
    // Unsloth's low-bit files (UD-IQ2_XXS and neighbours) route their
    // experts in these formats.
    for (const auto type :
         {GgmlType::kIQ2_XXS, GgmlType::kIQ2_XS, GgmlType::kIQ2_S,
          GgmlType::kIQ3_XXS, GgmlType::kIQ3_S, GgmlType::kIQ4_XS}) {
      Require(Probe(2048, type).qwen4, "IQ2/IQ3/IQ4_XS experts are claimed");
    }
    // Expert formats the engine cannot load are not claimed.
    for (const auto type :
         {GgmlType::kQ2_K, GgmlType::kIQ1_S, GgmlType::kIQ1_M}) {
      Require(!Probe(2048, type).qwen4,
              "an expert format the engine cannot load is not claimed");
    }
    if (const std::filesystem::path path = gufo::testing::ModelPath(
            "qwen4-35b-a3b-q4/UD-Q4_K_XL/"
            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "GUFO_QWEN4_GGUF");
        !path.empty()) {
      std::string error;
      const auto reader =
          gufo::core::GgufReader::OpenFile(path.string(), &error);
      Require(reader != nullptr, error.c_str());
      Require(gufo::models::qwen4_35b_a3b::ProbeQwen4Gguf(*reader),
              "the Qwen4-35B-A3B GGUF is claimed");
    }
    const auto other = Probe(2048, GgmlType::kQ5_K, "qwen35");
    Require(!other.qwen4, "another architecture is not claimed");
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "Qwen4-35B-A3B probe checks passed.\n";
  return 0;
}
