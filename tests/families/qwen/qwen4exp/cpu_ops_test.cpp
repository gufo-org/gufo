// The CPU reference decodes every routed expert format the binder accepts:
// a row of each low-bit IQ format (the UD-IQ2_XXS and UD-Q2_K_XL experts) must
// come back as ggml's reference decoder writes it, not as zeros. CPU-only.
#include "src/families/qwen/qwen4exp_model/cpu_ops.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"

namespace {

namespace q = gufo::models::qwen4exp;
using gufo::core::GgmlType;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

struct Format {
  GgmlType type;
  const char* name;
  std::size_t block_bytes;
  void (*reference)(const void*, float*, std::size_t);
};

}  // namespace

int main() {
  constexpr std::size_t kCols = 512;  // two 256-element super-blocks
  const Format formats[] = {
      {GgmlType::kIQ2_XXS, "IQ2_XXS", 66, gufo::quant::DequantizeIQ2_XXS},
      {GgmlType::kIQ2_XS, "IQ2_XS", 74, gufo::quant::DequantizeIQ2_XS},
      {GgmlType::kIQ2_S, "IQ2_S", 82, gufo::quant::DequantizeIQ2_S},
      {GgmlType::kIQ3_XXS, "IQ3_XXS", 98, gufo::quant::DequantizeIQ3_XXS},
      {GgmlType::kIQ3_S, "IQ3_S", 110, gufo::quant::DequantizeIQ3_S},
      {GgmlType::kIQ4_XS, "IQ4_XS", 136, gufo::quant::DequantizeIQ4_XS},
  };
  for (const Format& f : formats) {
    // Two experts of one row each; every byte pattern is a valid grid and
    // sign index, and the fp16 scale 0x2000 (2^-7) keeps values finite.
    const std::size_t row_bytes = kCols / 256 * f.block_bytes;
    std::vector<std::uint8_t> data(2 * row_bytes);
    std::uint32_t state = 12345;
    for (auto& b : data) {
      state = state * 1664525U + 1013904223U;
      b = static_cast<std::uint8_t>(state >> 24);
    }
    for (std::size_t blk = 0; blk < data.size() / f.block_bytes; ++blk) {
      data[blk * f.block_bytes] = 0x00;
      data[blk * f.block_bytes + 1] = 0x20;
    }
    q::TensorRef t;
    t.data = data.data();
    t.type = f.type;
    t.cols = kCols;
    t.rows = 1;
    t.experts = 2;
    Expect(t.RowBytes() == row_bytes,
           std::string(f.name) + " row bytes match the GGML block size");
    std::vector<float> got(kCols, -1.0F), want(kCols, 0.0F);
    q::cpu::DequantizeRow(t, 1, 0, got.data());
    f.reference(data.data() + row_bytes, want.data(), kCols);
    bool nonzero = false;
    for (std::size_t i = 0; i < kCols; ++i) {
      nonzero = nonzero || want[i] != 0.0F;
      Expect(got[i] == want[i], std::string(f.name) + " value " +
                                    std::to_string(i) + " matches ggml: got " +
                                    std::to_string(got[i]) + ", want " +
                                    std::to_string(want[i]));
    }
    Expect(nonzero, std::string(f.name) + " fixture decodes to nonzero values");
  }
  std::cout << "qwen4exp cpu_ops: PASS\n";
  return 0;
}
