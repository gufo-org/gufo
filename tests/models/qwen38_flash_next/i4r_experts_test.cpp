#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/models/qwen38_flash_next/reference.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"
#include "src/runtime/quant/i4r_rotation.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace {

namespace fn = gufo::models::qwen38_flash_next;
using gufo::core::GgmlType;

constexpr std::uint64_t kHidden = 256;
constexpr std::uint64_t kFf = 128;

void Expect(bool ok, std::string_view message) {
  if (!ok) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

void TestBind() {
  const char* names[] = {
      "blk.0.ffn_experts_rot.su", "blk.0.ffn_gate_exps_rot.sv",
      "blk.0.ffn_up_exps_rot.sv", "blk.0.ffn_down_exps_rot.su",
      "blk.0.ffn_down_exps_rot.sv"};
  const std::uint64_t sizes[] = {kHidden, kFf, kFf, kFf, kHidden};
  enum Change { kNone, kNoMarker, kMixed, kNoVector };
  for (Change change : {kNone, kNoMarker, kMixed, kNoVector}) {
    gufo::test_fixture::GgufBuilder builder;
    if (change != kNoMarker)
      builder.AddMetadataString(fn::kRotationMarkerKey, "hadamard128");
    for (int i = 0; i < (change == kNoVector ? 4 : 5); ++i)
      builder.AddTensor(names[i], {sizes[i]}, GgmlType::kF16, i * 1024);
    auto binary = builder.Build();
    std::string error;
    auto reader = gufo::core::GgufReader::OpenMemory(binary.data(),
                                                     binary.size(), &error);
    Expect(reader != nullptr, error);
    fn::LayerWeights l;
    l.ffn_gate_exps.type = l.ffn_up_exps.type = GgmlType::kI4R128;
    l.ffn_down_exps.type =
        change == kMixed ? GgmlType::kQ8_0 : GgmlType::kI4R128;
    const bool ok = fn::BindExpertRotation(*reader, 0, kHidden, kFf, l, &error);
    Expect(ok == (change == kNone) && l.rotation.rotated == ok,
           "rotation binding, case " + std::to_string(change));
  }
}

std::uint32_t Hash(std::size_t i, std::uint32_t seed) {
  return static_cast<std::uint32_t>((i + 1) * 2654435761U ^ seed * 40503U) >> 7;
}

fn::TensorRef Ref(const void* data, GgmlType type, std::uint64_t cols,
                  std::uint64_t rows = 1) {
  fn::TensorRef t;
  t.data = data;
  t.type = type;
  t.cols = cols;
  t.rows = rows;
  return t;
}

// The CPU reference applies each sign vector where the format puts it.
void TestReferenceMoe() {
  std::vector<float> m[3], s[5], x(kHidden);
  std::vector<std::uint8_t> packed[3];
  std::vector<std::uint16_t> half[5];
  for (int k = 0; k < 3; ++k) {
    m[k].resize(kHidden * kFf);
    for (std::size_t i = 0; i < m[k].size(); i += 128) {
      for (std::size_t j = 0; j < 128; ++j)
        m[k][i + j] = static_cast<float>(Hash(i + j, k) % 16) - 8.0F;
      for (std::size_t j = 0; j < 64; ++j)
        packed[k].push_back(static_cast<std::uint8_t>(
            static_cast<int>(m[k][i + j] + 8) |
            static_cast<int>(m[k][i + 64 + j] + 8) << 4));
      packed[k].insert(packed[k].end(), {0x00, 0x3C});  // scale 1.0
    }
  }
  for (int k = 0; k < 5; ++k) {
    for (std::size_t i = 0; i < (k == 0 || k == 4 ? kHidden : kFf); ++i) {
      s[k].push_back(Hash(i, 3 + k) % 2 ? -1.0F : 1.0F);
      half[k].push_back(s[k].back() < 0 ? 0xBC00 : 0x3C00);
    }
  }
  for (std::size_t i = 0; i < kHidden; ++i)
    x[i] = static_cast<float>(Hash(i, 8) % 64) * 0.002F - 0.064F;

  // y = W_down silu(W_gate x) W_up x, one expert, no shared expert.
  std::vector<float> g(kFf), u(kFf), want(kHidden), got(kHidden);
  gufo::quant::RotatedGemv(m[0].data(), kFf, kHidden, x.data(), s[0].data(),
                           s[1].data(), g.data());
  gufo::quant::RotatedGemv(m[1].data(), kFf, kHidden, x.data(), s[0].data(),
                           s[2].data(), u.data());
  for (std::size_t i = 0; i < kFf; ++i)
    g[i] = g[i] / (1.0F + std::exp(-g[i])) * u[i];
  gufo::quant::RotatedGemv(m[2].data(), kHidden, kFf, g.data(), s[3].data(),
                           s[4].data(), want.data());

  fn::ModelWeights w;
  w.config.hidden_size = kHidden;
  w.config.expert_ff = w.config.shared_expert_ff = kFf;
  w.config.num_experts = w.config.num_experts_used = 1;
  const std::vector<float> zeros(kHidden * kFf, 0.0F);
  fn::LayerWeights l;
  l.router = l.shexp_gate_inp = Ref(zeros.data(), GgmlType::kF32, kHidden);
  l.shexp_gate = l.shexp_up = Ref(zeros.data(), GgmlType::kF32, kHidden, kFf);
  l.shexp_down = Ref(zeros.data(), GgmlType::kF32, kFf, kHidden);
  l.ffn_gate_exps = Ref(packed[0].data(), GgmlType::kI4R128, kHidden, kFf);
  l.ffn_up_exps = Ref(packed[1].data(), GgmlType::kI4R128, kHidden, kFf);
  l.ffn_down_exps = Ref(packed[2].data(), GgmlType::kI4R128, kFf, kHidden);
  l.rotation = {true,
                Ref(half[0].data(), GgmlType::kF16, kHidden),
                Ref(half[1].data(), GgmlType::kF16, kFf),
                Ref(half[2].data(), GgmlType::kF16, kFf),
                Ref(half[3].data(), GgmlType::kF16, kFf),
                Ref(half[4].data(), GgmlType::kF16, kHidden)};
  fn::ReferenceModel(w, nullptr, 1).Moe(l, x, got);
  for (std::size_t i = 0; i < kHidden; ++i)
    Expect(std::abs(got[i] - want[i]) < 1.0e-3F * (1.0F + std::abs(want[i])),
           "rotated experts in the CPU reference");
}

}  // namespace

int main() {
  TestBind();
  TestReferenceMoe();
  return 0;
}
