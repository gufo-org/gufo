#ifndef GUFO_MODELS_MINIMAX_H3_TESTS_LORA_FILE_HPP_
#define GUFO_MODELS_MINIMAX_H3_TESTS_LORA_FILE_HPP_

// Writes small LoRA files for the tests.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace gufo::minimax_h3::test {

struct LoraTensor {
  std::string name;
  std::vector<int> shape;
  // The value of element `index`, in row-major order.
  std::function<float(std::size_t index)> value;
};

inline void WriteLora(const std::filesystem::path& path,
                      const std::vector<LoraTensor>& tensors) {
  std::string header = "{";
  std::vector<float> payload;
  for (const LoraTensor& tensor : tensors) {
    std::size_t elements = 1;
    std::string shape;
    for (const int size : tensor.shape) {
      elements *= static_cast<std::size_t>(size);
      shape += (shape.empty() ? "" : ",") + std::to_string(size);
    }
    const std::size_t begin = payload.size() * sizeof(float);
    for (std::size_t index = 0; index < elements; ++index) {
      payload.push_back(tensor.value(index));
    }
    header += std::string(header.size() > 1 ? "," : "") + "\"" + tensor.name +
              "\":{\"dtype\":\"F32\",\"shape\":[" + shape +
              "],\"data_offsets\":[" + std::to_string(begin) + "," +
              std::to_string(payload.size() * sizeof(float)) + "]}";
  }
  header += "}";
  const std::uint64_t size = header.size();
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(&size), sizeof(size));
  file << header;
  file.write(reinterpret_cast<const char*>(payload.data()),
             static_cast<std::streamsize>(payload.size() * sizeof(float)));
}

}  // namespace gufo::minimax_h3::test

#endif  // GUFO_MODELS_MINIMAX_H3_TESTS_LORA_FILE_HPP_
