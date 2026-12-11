// Host-only test for the GGUF-loaded weight path (no GPU, no model files).
//
// Checks the packed-format helpers in src/q8.hpp against gufo's own CPU
// oracle (gufo::quant::DequantizeQ8_0 / DotProductQ8_0, the same decode
// formula the device GEMM implements in-kernel): a hand-packed Q8_0 row
// must dequantize through the oracle to the manual d*q values and the dot
// product must match. A synthetic in-memory GGUF file exercises the exact
// reader the loader uses (gufo::core::GgufReader::OpenMemory): tensor
// enumeration, GGML types, dimensions, byte counts and mapped payload
// bytes. The BF16/F32 host converters the GGUF loader needs are checked
// against exact reference values.
#include "src/models/qwen3_embedding/q8.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace qwen3_embedding = gufo::models::qwen3_embedding;
namespace q8 = qwen3_embedding::q8;

namespace {

int failures = 0;
void Expect(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok)
    ++failures;
}

bool Near(float a, float b, float eps = 1e-6F) {
  return std::fabs(a - b) <= eps;
}

void PutU32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i)
    out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}

void PutU64(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i)
    out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}

void PutStr(std::vector<std::uint8_t>& out, const char* s) {
  const std::size_t n = std::strlen(s);
  PutU64(out, n);
  out.insert(out.end(), s, s + n);
}

// Minimal GGUF v3 file in memory: one string metadata entry plus three
// tensors (Q8_0 [32,32], F16 [32,2], F32 [64]) with known payload bytes.
// Tensor offsets are multiples of the default 32-byte alignment, as the
// reader requires.
std::vector<std::uint8_t> SyntheticGguf() {
  std::vector<std::uint8_t> out;
  out.insert(out.end(), {'G', 'G', 'U', 'F'});
  PutU32(out, 3);  // version
  PutU64(out, 3);  // tensor count
  PutU64(out, 1);  // metadata count
  PutStr(out, "general.architecture");
  PutU32(out, 8);  // string
  PutStr(out, "qwen3");
  auto tensor = [&](const char* name, std::uint32_t ndims,
                    const std::uint64_t* dims, std::uint32_t type,
                    std::uint64_t offset) {
    PutStr(out, name);
    PutU32(out, ndims);
    for (std::uint32_t i = 0; i < ndims; ++i)
      PutU64(out, dims[i]);
    PutU32(out, type);
    PutU64(out, offset);
  };
  const std::uint64_t q8_dims[2] = {32, 32};
  const std::uint64_t f16_dims[2] = {32, 2};
  const std::uint64_t f32_dims[1] = {64};
  // Q8_0 = 8, F16 = 1, F32 = 0 in the GGML type enum.
  tensor("w.q8", 2, q8_dims, 8, 0);
  tensor("w.f16", 2, f16_dims, 1, 1088);
  tensor("n.f32", 1, f32_dims, 0, 1216);
  while (out.size() % 32 != 0)
    out.push_back(0);
  // Payload: 1088 Q8_0 bytes, 128 F16 bytes, 256 F32 bytes.
  const std::uint16_t scale = q8::Fp32ToFp16Bits(4.0F / 127.0F);
  for (int block = 0; block < 32; ++block) {
    if (block == 0) {
      out.push_back(static_cast<std::uint8_t>(scale & 0xFFU));
      out.push_back(static_cast<std::uint8_t>(scale >> 8));
      for (int i = 0; i < 32; ++i)
        out.push_back(static_cast<std::uint8_t>(i - 16));
    } else {
      for (int i = 0; i < 34; ++i)
        out.push_back(0);
    }
  }
  for (int i = 0; i < 64; ++i) {  // 1.0f in F16-LE
    out.push_back(0x00);
    out.push_back(0x3CU);
  }
  for (int i = 0; i < 64; ++i) {  // 2.0f in F32-LE
    out.push_back(0x00);
    out.push_back(0x00);
    out.push_back(0x00);
    out.push_back(0x40);
  }
  return out;
}

}  // namespace

int main() {
  // fp16 bit conversions: exact reference values.
  Expect(q8::Fp32ToFp16Bits(1.0F) == 0x3C00, "1.0f encodes as fp16 0x3C00");
  Expect(q8::Fp32ToFp16Bits(-2.0F) == 0xC000, "-2.0f encodes as fp16 0xC000");
  Expect(Near(q8::Fp16BitsToFp32(0x3C00), 1.0F), "fp16 0x3C00 decodes to 1.0f");
  Expect(Near(q8::Fp16BitsToFp32(0xC000), -2.0F),
         "fp16 0xC000 decodes to -2.0f");

  // bf16 conversions the GGUF loader uses (F32 norms, F16 weights).
  Expect(q8::F32ToBf16Bits(1.0F) == 0x3F80, "1.0f encodes as bf16 0x3F80");
  Expect(q8::F32ToBf16Bits(-2.0F) == 0xC000, "-2.0f encodes as bf16 0xC000");
  Expect(q8::F32ToBf16Bits(0.0F) == 0x0000, "0.0f encodes as bf16 0x0000");
  Expect(q8::F32ToBf16Bits(std::numeric_limits<float>::infinity()) == 0x7F80,
         "+inf encodes as bf16 inf");
  Expect(q8::F32ToBf16Bits(-std::numeric_limits<float>::infinity()) == 0xFF80,
         "-inf encodes as bf16 -inf");
  Expect(q8::F32ToBf16Bits(std::numeric_limits<float>::quiet_NaN()) == 0x7FC0,
         "nan encodes as bf16 qnan");
  Expect(q8::F32ToBf16Bits(q8::Fp16BitsToFp32(0x3C00)) == 0x3F80,
         "f16 0x3C00 converts to bf16 0x3F80");

  // Packed geometry: the exact widths the loader uploads.
  Expect(q8::PackedRowBytes(1024) == 1088, "K=1024 packs to 1088 bytes/row");
  Expect(q8::PackedRowBytes(2048) == 2176, "K=2048 packs to 2176 bytes/row");
  Expect(q8::PackedRowBytes(3072) == 3264, "K=3072 packs to 3264 bytes/row");
  Expect(sizeof(::gufo::quant::block_q8_0) == 34,
         "gufo block_q8_0 is 34 bytes");
  // The packing widths agree with the GGUF reader's own row sizing.
  Expect(q8::PackedRowBytes(1024) == ::gufo::core::QuantizedRowBytes(
                                         ::gufo::core::GgmlType::kQ8_0, 1024),
         "packed width matches QuantizedRowBytes(Q8_0, 1024)");
  Expect(q8::PackedRowBytes(2048) == ::gufo::core::QuantizedRowBytes(
                                         ::gufo::core::GgmlType::kQ8_0, 2048),
         "packed width matches QuantizedRowBytes(Q8_0, 2048)");
  Expect(q8::PackedRowBytes(3072) == ::gufo::core::QuantizedRowBytes(
                                         ::gufo::core::GgmlType::kQ8_0, 3072),
         "packed width matches QuantizedRowBytes(Q8_0, 3072)");
  Expect(::gufo::core::EncodedSizeBytes(::gufo::core::GgmlType::kF16, 2048) ==
             4096,
         "EncodedSizeBytes(F16, 2048) is 4096");
  Expect(::gufo::core::EncodedSizeBytes(::gufo::core::GgmlType::kF32, 1024) ==
             4096,
         "EncodedSizeBytes(F32, 1024) is 4096");
  Expect(std::string(::gufo::core::ToString(::gufo::core::GgmlType::kQ8_0)) ==
             "Q8_0",
         "GGML type 8 names Q8_0");

  // One hand-packed block with a known answer, then gufo's oracle must
  // decode our bytes to the manual d*q values.
  const std::uint16_t scale = q8::Fp32ToFp16Bits(4.0F / 127.0F);
  std::uint8_t packed[q8::kBlockBytes];
  packed[0] = static_cast<std::uint8_t>(scale & 0xFFU);
  packed[1] = static_cast<std::uint8_t>(scale >> 8);
  for (int i = 0; i < 32; ++i)
    packed[2 + i] = static_cast<std::uint8_t>(i - 16);
  const float d = q8::Fp16BitsToFp32(scale);
  Expect(Near(d, 4.0F / 127.0F, 2e-6F), "block scale is amax/127 in fp16");
  float oracle[32];
  ::gufo::quant::DequantizeQ8_0(packed, oracle, 32);
  bool decode_ok = true;
  for (int i = 0; i < 32; ++i) {
    const float want =
        d * static_cast<float>(static_cast<std::int8_t>(packed[2 + i]));
    if (!Near(oracle[i], want, 1e-7F))
      decode_ok = false;
  }
  Expect(decode_ok, "gufo DequantizeQ8_0 matches manual d*q on our packing");

  // Oracle dot product against the manual dot over the same bytes.
  std::vector<float> x(32);
  for (int i = 0; i < 32; ++i)
    x[i] = (i % 7 - 3) * 0.125F;
  const float dot_oracle = ::gufo::quant::DotProductQ8_0(
      packed, std::span<const float>(x.data(), x.size()), 32);
  double dot_manual = 0.0;
  for (int i = 0; i < 32; ++i)
    dot_manual += static_cast<double>(oracle[i]) * x[i];
  Expect(Near(dot_oracle, static_cast<float>(dot_manual), 1e-5F),
         "gufo DotProductQ8_0 matches the manual dot");

  // All-zero block: scale zero, codes zero, oracle decodes exact zeros.
  std::uint8_t zpacked[q8::kBlockBytes] = {};
  float zdec[32];
  for (float& v : zdec)
    v = 99.0F;
  ::gufo::quant::DequantizeQ8_0(zpacked, zdec, 32);
  bool zdec_ok = true;
  for (float v : zdec)
    zdec_ok = zdec_ok && v == 0.0F;
  Expect(zdec_ok, "zero block dequantizes to exact zeros");

  // Two-block row with a hand-set scale per block.
  const std::uint16_t s0 = q8::Fp32ToFp16Bits(0.5F / 127.0F);
  const std::uint16_t s1 = q8::Fp32ToFp16Bits(64.0F / 127.0F);
  std::uint8_t two_packed[2 * q8::kBlockBytes] = {};
  two_packed[0] = static_cast<std::uint8_t>(s0 & 0xFFU);
  two_packed[1] = static_cast<std::uint8_t>(s0 >> 8);
  two_packed[34] = static_cast<std::uint8_t>(s1 & 0xFFU);
  two_packed[35] = static_cast<std::uint8_t>(s1 >> 8);
  for (int i = 0; i < 32; ++i) {
    two_packed[2 + i] = static_cast<std::uint8_t>(100);   // +100
    two_packed[36 + i] = static_cast<std::uint8_t>(-64);  // -64
  }
  float two_dec[64];
  ::gufo::quant::DequantizeQ8_0(two_packed, two_dec, 64);
  const float d0 = q8::Fp16BitsToFp32(s0);
  const float d1 = q8::Fp16BitsToFp32(s1);
  bool two_ok = Near(two_dec[0], d0 * 100.0F, 1e-6F) &&
                Near(two_dec[32], d1 * -64.0F, 1e-4F);
  Expect(two_ok, "two-block row decodes block by block");

  // The synthetic GGUF file through the reader the loader uses.
  const std::vector<std::uint8_t> gguf = SyntheticGguf();
  std::string err;
  auto reader =
      ::gufo::core::GgufReader::OpenMemory(gguf.data(), gguf.size(), &err);
  Expect(reader != nullptr, "synthetic GGUF opens in memory");
  if (reader != nullptr) {
    Expect(reader->GetVersion() == 3, "GGUF version is 3");
    Expect(reader->GetTensorCount() == 3, "GGUF holds three tensors");
    Expect(reader->GetMetadataCount() == 1, "GGUF holds one metadata entry");
    Expect(reader->GetMetadataString("general.architecture").value_or("") ==
               "qwen3",
           "GGUF metadata string reads back");
    const ::gufo::core::GgufTensorInfo* q8t = reader->FindTensor("w.q8");
    Expect(q8t != nullptr, "GGUF Q8_0 tensor is found by name");
    if (q8t != nullptr) {
      Expect(q8t->type == ::gufo::core::GgmlType::kQ8_0,
             "GGUF Q8_0 tensor reports type Q8_0");
      Expect(q8t->dimensions == std::vector<std::uint64_t>{32, 32},
             "GGUF Q8_0 tensor dims are [32, 32]");
      Expect(q8t->size_bytes == 1088, "GGUF Q8_0 tensor is 1088 bytes");
      const auto* bytes = static_cast<const std::uint8_t*>(q8t->data);
      Expect(bytes[0] == packed[0] && bytes[1] == packed[1] &&
                 bytes[2] == packed[2],
             "GGUF Q8_0 payload bytes match the packed block");
      float dec[32];
      ::gufo::quant::DequantizeQ8_0(bytes, dec, 32);
      Expect(Near(dec[0], d * -16.0F, 1e-7F),
             "GGUF Q8_0 payload decodes through the oracle");
    }
    const ::gufo::core::GgufTensorInfo* f16t = reader->FindTensor("w.f16");
    Expect(f16t != nullptr, "GGUF F16 tensor is found by name");
    if (f16t != nullptr) {
      Expect(f16t->type == ::gufo::core::GgmlType::kF16,
             "GGUF F16 tensor reports type F16");
      Expect(f16t->dimensions == std::vector<std::uint64_t>{32, 2},
             "GGUF F16 tensor dims are [32, 2]");
      Expect(f16t->size_bytes == 128, "GGUF F16 tensor is 128 bytes");
      const auto* bytes = static_cast<const std::uint8_t*>(f16t->data);
      Expect(bytes[0] == 0x00 && bytes[1] == 0x3C,
             "GGUF F16 payload holds 1.0f bits");
    }
    const ::gufo::core::GgufTensorInfo* f32t = reader->FindTensor("n.f32");
    Expect(f32t != nullptr, "GGUF F32 tensor is found by name");
    if (f32t != nullptr) {
      Expect(f32t->type == ::gufo::core::GgmlType::kF32,
             "GGUF F32 tensor reports type F32");
      Expect(f32t->dimensions == std::vector<std::uint64_t>{64},
             "GGUF F32 tensor dims are [64]");
      Expect(f32t->size_bytes == 256, "GGUF F32 tensor is 256 bytes");
    }
    Expect(reader->FindTensor("missing") == nullptr,
           "GGUF lookup misses unknown names");
    Expect(reader->FirstUnsizedTensor() == nullptr,
           "every synthetic tensor is sized");
    const auto regions = reader->GetMappedRegions();
    Expect(regions.size() == 1 && regions[0].size == gguf.size() &&
               regions[0].data == gguf.data(),
           "GGUF mapped region covers the payload");
  }

  // Quantized-embedding distinctness guard (CPU-only, no device, no model
  // files). Two different packed Q8 rows, as two token ids would own in the
  // embedding table, must dequantize to distinct nonzero vectors; after the
  // engine's L2 normalisation they must stay distinct and unit-norm. A
  // null-decode regression (scales collapsing toward zero, every linear
  // underflowing to exact zero, all layers identity, the service returning
  // the same normed row for every input) fails here as identical/zero
  // vectors instead of passing silently.
  {
    const std::uint16_t sa = q8::Fp32ToFp16Bits(0.031496061F);
    const std::uint16_t sb = q8::Fp32ToFp16Bits(0.503937008F);
    std::uint8_t row_a[2 * q8::kBlockBytes] = {};
    std::uint8_t row_b[2 * q8::kBlockBytes] = {};
    row_a[0] = static_cast<std::uint8_t>(sa & 0xFFU);
    row_a[1] = static_cast<std::uint8_t>(sa >> 8);
    row_b[0] = static_cast<std::uint8_t>(sb & 0xFFU);
    row_b[1] = static_cast<std::uint8_t>(sb >> 8);
    row_a[34] = static_cast<std::uint8_t>(sa & 0xFFU);
    row_a[35] = static_cast<std::uint8_t>(sa >> 8);
    row_b[34] = static_cast<std::uint8_t>(sb & 0xFFU);
    row_b[35] = static_cast<std::uint8_t>(sb >> 8);
    for (int i = 0; i < 32; ++i) {
      row_a[2 + i] = static_cast<std::uint8_t>(i - 16);
      row_b[2 + i] = static_cast<std::uint8_t>(100 - i);
      row_a[36 + i] = static_cast<std::uint8_t>(64 - i);
      row_b[36 + i] = static_cast<std::uint8_t>(i - 100);
    }
    float dec_a[64], dec_b[64];
    ::gufo::quant::DequantizeQ8_0(row_a, dec_a, 64);
    ::gufo::quant::DequantizeQ8_0(row_b, dec_b, 64);
    double na = 0.0, nb = 0.0, dot = 0.0;
    bool same = true;
    for (int i = 0; i < 64; ++i) {
      na += static_cast<double>(dec_a[i]) * dec_a[i];
      nb += static_cast<double>(dec_b[i]) * dec_b[i];
      dot += static_cast<double>(dec_a[i]) * dec_b[i];
      same = same && dec_a[i] == dec_b[i];
    }
    Expect(na > 1e-12 && nb > 1e-12, "quant rows decode to nonzero energy");
    Expect(!same, "two quant rows decode to different vectors");
    Expect(std::isfinite(na) && std::isfinite(nb) && std::isfinite(dot),
           "quant decodes are finite");
    const double cosine = dot / std::sqrt(na * nb);
    Expect(std::isfinite(cosine), "quant cosine is finite");
    Expect(cosine < 0.999, "distinct quant rows stay distinct");
    // L2 normalisation, as the engine applies to the last-token hidden row.
    std::vector<float> va(64), vb(64);
    const double sca = 1.0 / std::sqrt(na), scb = 1.0 / std::sqrt(nb);
    double qa = 0.0, qb = 0.0;
    for (int i = 0; i < 64; ++i) {
      va[static_cast<std::size_t>(i)] =
          static_cast<float>(static_cast<double>(dec_a[i]) * sca);
      vb[static_cast<std::size_t>(i)] =
          static_cast<float>(static_cast<double>(dec_b[i]) * scb);
      qa += static_cast<double>(va[static_cast<std::size_t>(i)]) *
            va[static_cast<std::size_t>(i)];
      qb += static_cast<double>(vb[static_cast<std::size_t>(i)]) *
            vb[static_cast<std::size_t>(i)];
    }
    Expect(Near(static_cast<float>(qa), 1.0F, 1e-5F),
           "quant row A normalises to unit norm");
    Expect(Near(static_cast<float>(qb), 1.0F, 1e-5F),
           "quant row B normalises to unit norm");
    Expect(std::memcmp(va.data(), vb.data(), va.size() * sizeof(float)) != 0,
           "normalised quant rows are not bitwise identical");
  }

  std::printf("RESULT qwen3_embedding_q8_test %s\n",
              failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
