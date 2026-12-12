// Writes the rank-1 LoRA that weight-orthogonalizes a model against a
// control-vector GGUF: for each layer N with unit direction v and each listed
// write projection W ([out][in], per expert for stacks), B = v and
// A = -v^T W, so W + B A = (I - v v^T) W, the abliterated weight. Serving it
// with --lora is the merged-checkpoint reference that steering ablation at
// the same writes must reproduce (docs/internal/steering.md).
//
//   orthogonal_lora MODEL.gguf DIRECTIONS.gguf OUT.gguf SITE[,SITE...]
//
// SITE names a tensor suffix such as attn_output, ssm_out, ffn_down,
// ffn_down_shexp or ffn_down_exps.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/lora/steering.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"
#include "tests/fixtures/gguf_builder.hpp"

using namespace gufo;

namespace {
// ggml type 40 (NVFP4, Inkling 2 experts), which core does not size: 64
// values per 36-byte block, four E4M3 sub-block scales then e2m1 nibbles
// (ggml_ue4m3_to_fp32 includes the 0.5 of the doubled e2m1 table).
constexpr auto kNvfp4 = static_cast<core::GgmlType>(40);
float Ue4m3(unsigned x) {
  if (x == 0 || x == 0x7F)
    return 0.0F;
  const int e = (x >> 3) & 0xF, m = x & 0x7;
  const float raw = e == 0 ? std::ldexp(static_cast<float>(m), -9)
                           : std::ldexp(1.0F + m / 8.0F, e - 7);
  return raw * 0.5F;
}
void DequantizeNvfp4(const std::uint8_t* row, float* out, std::uint64_t n) {
  static constexpr int kFp4[16] = {0, 1,  2,  3,  4,  6,  8,  12,
                                   0, -1, -2, -3, -4, -6, -8, -12};
  for (std::uint64_t b = 0; b < n / 64; ++b, row += 36)
    for (int sub = 0; sub < 4; ++sub) {
      const float d = Ue4m3(row[sub]);
      const std::uint8_t* qs = row + 4 + sub * 8;
      float* w = out + b * 64 + sub * 16;
      for (int j = 0; j < 8; ++j) {
        w[j] = kFp4[qs[j] & 0xF] * d;
        w[j + 8] = kFp4[qs[j] >> 4] * d;
      }
    }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::fprintf(stderr,
                 "usage: %s MODEL.gguf DIRECTIONS.gguf OUT.gguf SITE[,SITE]\n",
                 argv[0]);
    return 2;
  }
  std::string error;
  auto model = core::GgufReader::OpenFile(argv[1], &error,
                                          {.allow_unsized_tensors = true});
  if (!model) {
    std::fprintf(stderr, "%s: %s\n", argv[1], error.c_str());
    return 1;
  }
  const std::string arch(
      model->GetMetadataString("general.architecture").value_or(""));
  const auto hidden =
      model->GetMetadataUint32(arch + ".embedding_length").value_or(0);
  const auto layers =
      model->GetMetadataUint32(arch + ".block_count").value_or(0);
  std::vector<std::string> sites;
  std::stringstream list(argv[4]);
  for (std::string site; std::getline(list, site, ',');)
    sites.push_back(site);
  const auto directions = lora::ReadSteeringVector(
      argv[2], arch, hidden, layers, lora::SteeringMode::kAblation);
  struct Tensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::vector<float> values;
  };
  std::vector<Tensor> out;
  for (const auto& d : directions.layers) {
    for (const auto& site : sites) {
      const auto name =
          "blk." + std::to_string(d.layer) + "." + site + ".weight";
      const auto* w = model->FindTensor(name);
      if (!w)
        continue;
      const auto in = w->dimensions[0], rows = w->dimensions[1];
      const auto experts = w->dimensions.size() > 2 ? w->dimensions[2] : 1;
      if (rows != hidden) {
        std::fprintf(stderr, "%s: output width is not %u\n", name.c_str(),
                     hidden);
        return 1;
      }
      const bool nvfp4 = w->type == kNvfp4;
      const auto row_bytes =
          nvfp4 ? in / 64 * 36 : w->size_bytes / (rows * experts);
      // A per-expert multiplier the kernels apply to the whole stack row.
      const auto* scale = model->FindTensor("blk." + std::to_string(d.layer) +
                                            "." + site + ".scale");
      std::vector<float> a(in * experts), row(in);
      for (std::uint64_t e = 0; e < experts; ++e) {
        std::vector<double> acc(in);
        for (std::uint64_t o = 0; o < rows; ++o) {
          const auto* src = static_cast<const std::uint8_t*>(w->data) +
                            (e * rows + o) * row_bytes;
          if (nvfp4)
            DequantizeNvfp4(src, row.data(), in);
          else if (!quant::DequantizeRow(w->type, src, row.data(), in)) {
            std::fprintf(stderr, "%s: unsupported type\n", name.c_str());
            return 1;
          }
          for (std::uint64_t i = 0; i < in; ++i)
            acc[i] += double(d.values[o]) * row[i];
        }
        const double multiplier =
            scale ? static_cast<const float*>(scale->data)[e] : 1.0;
        for (std::uint64_t i = 0; i < in; ++i)
          a[e * in + i] = static_cast<float>(-acc[i] * multiplier);
      }
      std::vector<float> b(hidden * experts);
      for (std::uint64_t e = 0; e < experts; ++e)
        std::memcpy(b.data() + e * hidden, d.values.data(),
                    hidden * sizeof(float));
      std::vector<std::uint64_t> adims{in, 1}, bdims{1, hidden};
      if (experts > 1) {
        adims.push_back(experts);
        bdims.push_back(experts);
      }
      out.push_back({name + ".lora_a", adims, std::move(a)});
      out.push_back({name + ".lora_b", bdims, std::move(b)});
    }
  }
  test_fixture::GgufBuilder builder;
  builder.AddMetadataString("general.type", "adapter");
  builder.AddMetadataString("general.architecture", arch);
  builder.AddMetadataString("adapter.type", "lora");
  builder.AddMetadataFloat32("adapter.lora.alpha", 1.0F);
  std::size_t payload = 0;
  for (const auto& t : out) {
    payload = (payload + 31) / 32 * 32;
    builder.AddTensor(t.name, t.dims, core::GgmlType::kF32, payload);
    payload += t.values.size() * sizeof(float);
  }
  auto bytes = builder.Build(payload);
  auto* base = bytes.data() + bytes.size() - payload;
  std::size_t offset = 0;
  for (const auto& t : out) {
    offset = (offset + 31) / 32 * 32;
    std::memcpy(base + offset, t.values.data(),
                t.values.size() * sizeof(float));
    offset += t.values.size() * sizeof(float);
  }
  std::ofstream file(argv[3], std::ios::binary);
  file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  std::printf("%zu factor pairs, %zu bytes\n", out.size() / 2, bytes.size());
  return file ? 0 : 1;
}
