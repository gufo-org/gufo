// Storage formats the qwen4exp binder accepts, and the host re-encoding the
// upload performs for the formats the packed kernels do not decode. Q4_0
// appears in third-party conversions of the built-in MTP block, so its rows
// must bind and reach the device unchanged in value.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_model/cpu_ops.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"

namespace q = gufo::models::qwen4exp;

namespace {

constexpr std::size_t kQ4_0Block = 32;
constexpr std::size_t kQ4_0Bytes = 18;
constexpr std::size_t kQ8_0Bytes = 34;

int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

/// Dequantizes `cols` elements of a Q4_0 row and of the same row re-encoded as
/// Q8_0, and requires the two to hold identical values.
void CheckExactRow(const std::uint8_t* q4, std::size_t cols, const char* what) {
  std::vector<std::uint8_t> q8(cols / kQ4_0Block * kQ8_0Bytes);
  q::EncodeQ4_0RowAsQ8_0(q4, q8.data(), cols);
  std::vector<float> from_q4(cols);
  std::vector<float> from_q8(cols);
  const q::TensorRef row{
      .data = q4, .type = gufo::core::GgmlType::kQ4_0, .cols = cols};
  q::cpu::DequantizeRow(row, 0, 0, from_q4.data());
  gufo::quant::DequantizeQ8_0(q8.data(), from_q8.data(), cols);
  Check(std::memcmp(from_q4.data(), from_q8.data(), cols * sizeof(float)) == 0,
        what);
  // The scale is carried over verbatim, not re-derived.
  bool scales_match = true;
  for (std::size_t b = 0; b < cols / kQ4_0Block; ++b) {
    scales_match =
        scales_match &&
        std::memcmp(q4 + b * kQ4_0Bytes, q8.data() + b * kQ8_0Bytes, 2) == 0;
  }
  Check(scales_match, "Q4_0 scales survive the re-encoding");
}

/// Every nibble value through a spread of F16 scales: zero, the smallest
/// subnormal, negative and the largest finite one. A re-encoding that rescaled
/// the codes instead of copying them would move the values under every scale
/// but zero, so the scales cover both.
void TestExactReencode() {
  constexpr std::size_t kBlocks = 5;
  constexpr std::size_t kCols = kBlocks * kQ4_0Block;
  const std::uint16_t scales[kBlocks] = {0x0000, 0x3C00, 0x0001, 0xBC00,
                                         0x7BFF};
  std::vector<std::uint8_t> q4(kCols / kQ4_0Block * kQ4_0Bytes);
  for (std::size_t b = 0; b < kBlocks; ++b) {
    std::memcpy(q4.data() + b * kQ4_0Bytes, &scales[b], 2);
    for (std::size_t j = 0; j < 16; ++j) {
      // Two nibbles per byte: element j (low) and element j + 16 (high).
      const std::uint8_t low = static_cast<std::uint8_t>(j % 16);
      const std::uint8_t high = static_cast<std::uint8_t>(15 - (j % 16));
      q4[b * kQ4_0Bytes + 2 + j] = static_cast<std::uint8_t>(low | (high << 4));
    }
  }
  CheckExactRow(q4.data(), kCols, "Q4_0 rows re-encode to Q8_0 exactly");

  // A pseudo-random pass over many blocks, so every code appears next to
  // scales the fixed set does not cover.
  constexpr std::size_t kRandomBlocks = 512;
  constexpr std::size_t kRandomCols = kRandomBlocks * kQ4_0Block;
  std::uint32_t state = 0x9E3779B9U;
  const auto next = [&state]() {
    state = (state * 1664525U) + 1013904223U;
    return state >> 16U;
  };
  std::vector<std::uint8_t> random(kRandomCols / kQ4_0Block * kQ4_0Bytes);
  for (std::size_t b = 0; b < kRandomBlocks; ++b) {
    const std::uint16_t scale = static_cast<std::uint16_t>(next());
    std::memcpy(random.data() + b * kQ4_0Bytes, &scale, 2);
    for (std::size_t j = 0; j < 16; ++j) {
      random[b * kQ4_0Bytes + 2 + j] =
          static_cast<std::uint8_t>((next() & 0x0F) | ((next() & 0x0F) << 4));
    }
  }
  CheckExactRow(random.data(), kRandomCols,
                "random Q4_0 rows re-encode to Q8_0 exactly");
}

/// The geometry the binder validates and `Binder::Slice` steps by.
void TestRowBytes() {
  q::TensorRef t;
  t.type = gufo::core::GgmlType::kQ4_0;
  t.cols = 8192;
  t.rows = 260;
  Check(t.RowBytes() == 8192 / kQ4_0Block * kQ4_0Bytes, "Q4_0 row bytes");
  Check(t.SizeBytes() == t.RowBytes() * 260, "Q4_0 tensor bytes");
}

/// Binds a real artifact when GUFO_QWEN4_Q4_0_GGUF names one, and re-encodes
/// rows of every Q4_0 tensor it holds. Set it to the first shard of a
/// conversion with Q4_0 tensors in its built-in MTP block.
void TestArtifact() {
  const char* path = std::getenv("GUFO_QWEN4_Q4_0_GGUF");
  if (path == nullptr || *path == '\0') {
    std::printf("SKIP artifact bind: set GUFO_QWEN4_Q4_0_GGUF\n");
    return;
  }
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(path, &error);
  if (reader == nullptr) {
    std::fprintf(stderr, "FAIL: open artifact: %s\n", error.c_str());
    ++failures;
    return;
  }
  const auto trunk = q::ModelWeights::Bind(*reader, &error);
  if (!trunk.has_value()) {
    std::fprintf(stderr, "FAIL: bind trunk: %s\n", error.c_str());
    ++failures;
    return;
  }
  if (!reader->HasMtpTensors()) {
    Check(false, "artifact has no MTP block");
    return;
  }
  const auto mtp = q::MtpWeights::Bind(*reader, trunk->config, &error);
  if (!mtp.has_value()) {
    std::fprintf(stderr, "FAIL: bind MTP block: %s\n", error.c_str());
    ++failures;
    return;
  }

  const std::string mtp_prefix =
      "blk." + std::to_string(trunk->config.num_layers) + ".";
  std::size_t q4_0_tensors = 0;
  std::size_t q4_0_mtp_tensors = 0;
  for (const auto& tensor : reader->GetTensors()) {
    if (tensor.type != gufo::core::GgmlType::kQ4_0 ||
        tensor.dimensions.empty()) {
      continue;
    }
    ++q4_0_tensors;
    q4_0_mtp_tensors += tensor.name.starts_with(mtp_prefix);
    const std::size_t cols = tensor.dimensions[0];
    std::uint64_t rows = 1;
    for (std::size_t d = 1; d < tensor.dimensions.size(); ++d) {
      rows *= tensor.dimensions[d];
    }
    if (cols % kQ4_0Block != 0 || rows == 0) {
      std::fprintf(stderr, "FAIL: %.*s has an unaligned shape\n",
                   static_cast<int>(tensor.name.size()), tensor.name.data());
      ++failures;
      continue;
    }
    const auto* rows_bytes = static_cast<const std::uint8_t*>(tensor.data);
    const std::size_t row_bytes = cols / kQ4_0Block * kQ4_0Bytes;
    CheckExactRow(rows_bytes, cols, "artifact Q4_0 first row re-encodes");
    CheckExactRow(rows_bytes + (rows - 1) * row_bytes, cols,
                  "artifact Q4_0 last row re-encodes");
  }
  Check(q4_0_mtp_tensors != 0, "artifact MTP block has no Q4_0 tensors");
  std::printf("artifact Q4_0 tensors: %zu\n", q4_0_tensors);
}

}  // namespace

int main() {
  TestRowBytes();
  TestExactReencode();
  TestArtifact();
  if (failures != 0) {
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
