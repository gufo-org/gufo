#include <hip/hip_runtime.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "src/models/minimax_h3/h3_lora.hpp"
#include "src/models/minimax_h3/h3_lora_fold.hpp"
#include "src/models/minimax_h3/tests/lora_file.hpp"
#include "src/runtime/hip/arch.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {

using gufo::minimax_h3::kDitAttentionHeads;
using gufo::minimax_h3::kDitAttentionWidth;
using gufo::minimax_h3::kDitFeedForwardSize;
using gufo::minimax_h3::kDitHeadDimension;
using gufo::minimax_h3::kDitHiddenSize;
using gufo::minimax_h3::LoraFile;
using gufo::minimax_h3::LoraFold;
using gufo::minimax_h3::LoraSet;
using gufo::minimax_h3::test::WriteLora;

// The factors are small integers, so FP32 holds every sum exactly and the
// result does not depend on the order of the additions.
float Up(std::size_t row, std::size_t column, int seed) {
  return static_cast<float>(
      static_cast<int>((row * 7U + column * 3U + seed) % 11U) - 5);
}

float Down(std::size_t row, std::size_t column, int seed) {
  return static_cast<float>(
      static_cast<int>((row * 5U + column * 13U + seed) % 17U) - 8);
}

float Weight(std::size_t row, std::size_t column) {
  return static_cast<float>(
      static_cast<int>((row * 31U + column * 17U) % 253U) - 126);
}

struct Update {
  int rank{1};
  int seed{0};
  float alpha{1.0F};
  float strength{1.0F};
};

struct Tensor {
  std::string module;
  std::size_t rows{0};
  std::size_t columns{0};
};

std::uint16_t Bf16(float value) {
  // Round to nearest, ties to even.
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >>
                                    16U);
}

// Checkpoint row of row `row` of the update. ComfyUI stores the query, key and
// value rows as three blocks, the checkpoint one head after another.
std::vector<std::size_t> CheckpointRows(const Tensor& tensor) {
  std::vector<std::size_t> rows;
  rows.reserve(tensor.rows);
  if (tensor.rows != kDitAttentionWidth * 3U) {
    for (std::size_t row = 0; row < tensor.rows; ++row) {
      rows.push_back(row);
    }
    return rows;
  }
  for (std::size_t part = 0; part < 3U; ++part) {
    for (std::size_t head = 0; head < kDitAttentionHeads; ++head) {
      for (std::size_t row = 0; row < kDitHeadDimension; ++row) {
        rows.push_back((head * 3U + part) * kDitHeadDimension + row);
      }
    }
  }
  return rows;
}

bool CheckFold(const std::filesystem::path& directory, const Tensor& tensor,
               const std::vector<Update>& updates) {
  std::vector<LoraFile> files;
  for (const Update& update : updates) {
    const auto rank = static_cast<std::size_t>(update.rank);
    const auto path =
        directory / ("lora-" + std::to_string(files.size()) + ".safetensors");
    WriteLora(path, {{tensor.module + ".lora_down.weight",
                      {update.rank, static_cast<int>(tensor.columns)},
                      [&](std::size_t index) {
                        return Down(index / tensor.columns,
                                    index % tensor.columns, update.seed);
                      }},
                     {tensor.module + ".lora_up.weight",
                      {static_cast<int>(tensor.rows), update.rank},
                      [&](std::size_t index) {
                        return Up(index / rank, index % rank, update.seed);
                      }},
                     {tensor.module + ".alpha", {1}, [&](std::size_t) {
                        return update.alpha;
                      }}});
    files.push_back({path, update.strength});
  }

  std::vector<std::uint16_t> weight(tensor.rows * tensor.columns);
  std::vector<std::uint16_t> expected(weight.size());
  const std::vector<std::size_t> target_rows = CheckpointRows(tensor);
  std::vector<float> sums(tensor.columns);
  for (std::size_t row = 0; row < tensor.rows; ++row) {
    const std::size_t target = target_rows[row];
    for (std::size_t column = 0; column < tensor.columns; ++column) {
      sums[column] = Weight(target, column);
      weight[target * tensor.columns + column] = Bf16(sums[column]);
    }
    for (const Update& update : updates) {
      const float scale =
          update.strength * (update.alpha / static_cast<float>(update.rank));
      for (int inner = 0; inner < update.rank; ++inner) {
        const float up = scale * Up(row, inner, update.seed);
        for (std::size_t column = 0; column < tensor.columns; ++column) {
          sums[column] += up * Down(inner, column, update.seed);
        }
      }
    }
    for (std::size_t column = 0; column < tensor.columns; ++column) {
      expected[target * tensor.columns + column] = Bf16(sums[column]);
    }
  }

  std::string error;
  const auto loras = LoraSet::Load(files, &error);
  const auto fold = loras ? LoraFold::Create(*loras, &error) : nullptr;
  if (fold == nullptr) {
    std::cerr << tensor.module << ": " << error << '\n';
    return false;
  }
  const std::size_t bytes = weight.size() * sizeof(std::uint16_t);
  std::uint16_t* device = nullptr;
  if (hipMalloc(&device, bytes) != hipSuccess) {
    std::cerr << "allocate " << tensor.module << '\n';
    return false;
  }
  std::vector<std::uint16_t> untouched(weight.size());
  std::vector<std::uint16_t> folded(weight.size());
  const bool ran =
      hipMemcpy(device, weight.data(), bytes, hipMemcpyHostToDevice) ==
          hipSuccess &&
      fold->Apply("blocks.9.mlp.fc1.weight", device, &error) &&
      hipMemcpy(untouched.data(), device, bytes, hipMemcpyDeviceToHost) ==
          hipSuccess &&
      fold->Apply(tensor.module.substr(std::string("diffusion_model.").size()) +
                      ".weight",
                  device, &error) &&
      hipMemcpy(folded.data(), device, bytes, hipMemcpyDeviceToHost) ==
          hipSuccess;
  (void)hipFree(device);
  if (!ran) {
    std::cerr << tensor.module << ": " << error << '\n';
    return false;
  }
  if (untouched != weight) {
    std::cerr << tensor.module << ": a tensor without updates changed\n";
    return false;
  }
  for (std::size_t index = 0; index < folded.size(); ++index) {
    if (folded[index] != expected[index]) {
      std::cerr << tensor.module << ": row " << index / tensor.columns
                << " column " << index % tensor.columns << " is "
                << folded[index] << ", expected " << expected[index] << '\n';
      return false;
    }
  }
  std::cout << tensor.module << " with " << updates.size() << " updates: ok\n";
  return true;
}

bool CheckTarget() {
  int device = 0;
  hipDeviceProp_t properties{};
  return hipGetDevice(&device) == hipSuccess &&
         hipGetDeviceProperties(&properties, device) == hipSuccess &&
         gufo::hip::IsRdna35(properties.gcnArchName) &&
         properties.integrated != 0;
}

}  // namespace

int main() {
  if (!CheckTarget()) {
    std::cerr << "an integrated RDNA 3.5 GPU is required\n";
    return 1;
  }
  const TemporaryDirectory directory("gufo-h3-lora-fold");
  const Tensor qkv = {"diffusion_model.blocks.3.attn.qkv_proj",
                      kDitAttentionWidth * 3U, kDitHiddenSize};
  const Tensor out = {"diffusion_model.blocks.3.attn.out_proj", kDitHiddenSize,
                      kDitAttentionWidth};
  const Tensor narrow = {"diffusion_model.blocks.3.mlp.fc2", kDitHiddenSize,
                         kDitFeedForwardSize};
  const Tensor modulation = {"diffusion_model.final_layer.adaln_proj.linear",
                             2U * kDitHiddenSize, 2688U};
  const bool ok =
      CheckFold(directory.path(), qkv, {{.rank = 4, .alpha = 2.0F}}) &&
      CheckFold(directory.path(), out,
                {{.rank = 1, .alpha = 1.0F, .strength = -0.5F}}) &&
      // The larger rank comes second, so the buffers have to grow.
      CheckFold(directory.path(), narrow,
                {{.rank = 2, .seed = 1, .alpha = 2.0F, .strength = 0.25F},
                 {.rank = 16, .seed = 4, .alpha = 8.0F, .strength = 1.0F}}) &&
      CheckFold(directory.path(), modulation,
                {{.rank = 8, .alpha = 8.0F, .strength = 0.0F}});
  return ok ? 0 : 1;
}
