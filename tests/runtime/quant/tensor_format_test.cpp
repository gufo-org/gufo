#include "src/runtime/quant/tensor_format.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace {

using gufo::core::GgmlType;
using gufo::core::GgufReader;
using gufo::quant::TensorFormat;
using gufo::quant::TensorFormatMatrix;
using gufo::test_fixture::GgufBuilder;

int failures = 0;

void Expect(bool ok, std::string_view what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

// A made-up format: per 4 weights, a byte e and four 4-bit codes c, which stand
// for (c - 8) * 2^e. An e of 255 is not valid.
bool DecodeNibbles(const TensorFormatMatrix& m, std::uint64_t first_row,
                   std::uint64_t rows, float* out) noexcept {
  const std::uint8_t* block = m.data + first_row * (m.cols / 4) * 3;
  for (std::uint64_t b = 0; b < rows * (m.cols / 4); ++b, block += 3) {
    if (block[0] == 0xFF)
      return false;
    for (std::uint64_t i = 0; i < 4; ++i)
      *out++ = std::ldexp(
          static_cast<float>((block[1 + i / 2] >> (i % 2 * 4)) & 0xF) - 8.0F,
          block[0]);
  }
  return true;
}

TensorFormat Nibbles() {
  return {.id = 200,
          .name = "nibbles",
          .block_cols = 4,
          .block_bytes = 3,
          .decode = DecodeNibbles};
}

std::vector<std::uint8_t> File(std::string_view declared) {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "custom");
  if (!declared.empty())
    builder.AddMetadataString("gufo.format.200", declared);
  // 9 bytes at 0 with a tensor after a gap: a sized tensor keeps its extent.
  builder.AddTensor("a.weight", {4, 3}, static_cast<GgmlType>(200), 0);
  builder.AddTensor("b.weight", {8}, GgmlType::kF32, 64);
  return builder.Build(96);
}

void TestRegistration() {
  const auto rejects = [](auto change, std::string_view what) {
    auto format = Nibbles();
    change(format);
    try {
      gufo::quant::RegisterTensorFormat(format);
      Expect(false, what);
    } catch (const std::invalid_argument&) {
    }
  };
  rejects([](auto& f) { f.name.clear(); }, "a format needs a name");
  rejects([](auto& f) { f.id = 8; }, "a core type cannot be replaced");
  rejects([](auto& f) { f.id = 65536; }, "an id must fit GGUF's 16 bits");
  rejects([](auto& f) { f.block_bytes = 0; }, "a format needs a block size");
  rejects([](auto& f) { f.decode = nullptr; }, "a format needs a decoder");
}

void TestReader() {
  const auto declared = File("nibbles");
  std::string error;
  Expect(!GgufReader::OpenMemory(declared.data(), declared.size(), &error),
         "an unregistered format is unsized");
  gufo::quant::RegisterTensorFormat(Nibbles());
  auto other = Nibbles();
  other.id = 201;
  gufo::quant::RegisterTensorFormat(other);
  // Every registry instance repeats its registrations.
  gufo::quant::RegisterTensorFormat(Nibbles());

  const auto reader =
      GgufReader::OpenMemory(declared.data(), declared.size(), &error);
  Expect(reader != nullptr, "a declared format opens: " + error);
  if (reader) {
    const auto* a = reader->FindTensor("a.weight");
    Expect(a && a->sized && a->size_bytes == 9, "it has its exact size");
    const auto* format = gufo::quant::FindTensorFormat(*reader, 200);
    Expect(format && format->name == "nibbles", "its format is found");
    Expect(gufo::quant::FindTensorFormat(*reader, 201) != nullptr,
           "a registered format the file does not name is found");
  }
  const auto unnamed = File("");
  const auto unnamed_reader =
      GgufReader::OpenMemory(unnamed.data(), unnamed.size(), &error);
  Expect(unnamed_reader != nullptr,
         "the id alone selects a registered format: " + error);
  const auto misnamed = File("other");
  Expect(!GgufReader::OpenMemory(misnamed.data(), misnamed.size(), &error),
         "a file naming another format is refused");
}

void TestSizes() {
  const auto nibbles = Nibbles();
  using gufo::quant::TensorFormatBytes;
  Expect(TensorFormatBytes(nibbles, 24, 8) == 18, "whole blocks are sized");
  Expect(TensorFormatBytes(nibbles, 18, 6) == 0, "a row is whole blocks");
  Expect(TensorFormatBytes(nibbles, 12, 8) == 0, "a tensor is whole rows");
  Expect(TensorFormatBytes(nibbles, 0, 4) == 0, "an empty tensor has no size");
  auto wide = nibbles;
  wide.block_bytes = 8;
  Expect(TensorFormatBytes(wide, ~std::uint64_t{0} - 3, 4) == 0,
         "a size past the address space is refused");
}

std::vector<float> Floats(const std::vector<std::uint8_t>& bytes) {
  std::vector<float> values(bytes.size() / sizeof(float));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

// Two matrices of 100 rows of 32 weights.
void TestConversion() {
  using gufo::quant::ConvertRows;
  constexpr std::size_t kCols = 32;
  constexpr std::size_t kRows = 100;
  constexpr std::size_t kBytes = 2 * kRows * kCols / 4 * 3;
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "custom");
  builder.AddMetadataString("gufo.format.200", "nibbles");
  builder.AddTensor("n", {kCols, kRows, 2}, static_cast<GgmlType>(200), 0);
  builder.AddTensor("plain", {kCols}, GgmlType::kF32, kBytes);
  auto bytes = builder.Build(kBytes + kCols * sizeof(float));
  std::uint8_t* payload =
      bytes.data() + bytes.size() - kBytes - kCols * sizeof(float);
  std::vector<float> expected;
  for (std::size_t i = 0; i < kBytes; ++i)
    payload[i] =
        static_cast<std::uint8_t>(i % 3 == 0 ? i / 3 % 5 : i * 37 + i / 251);
  for (std::size_t i = 0; i < 2 * kRows * kCols; ++i) {
    const std::uint8_t* block = payload + i / 4 * 3;
    const int code = (block[1 + i % 4 / 2] >> (i % 2 * 4)) & 0xF;
    expected.push_back(static_cast<float>((code - 8) * (1 << block[0])));
  }

  std::string error;
  const auto reader =
      GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  Expect(reader != nullptr, "the converted file opens: " + error);
  if (!reader)
    return;
  const auto bind = [&](std::string_view name) {
    return gufo::quant::BindFormattedTensor(*reader, *reader->FindTensor(name),
                                            error);
  };
  Expect(!bind("plain") && error.empty(), "a core type is left alone");
  const auto tensor = bind("n");
  Expect(tensor != nullptr, "a formatted tensor binds: " + error);
  if (!tensor)
    return;
  // All rows, then a run that starts in one matrix and ends in the other.
  for (const auto& [first, rows] :
       {std::pair<std::size_t, std::size_t>{0, 2 * kRows}, {70, 90}}) {
    for (const std::size_t threads : {1, 5}) {
      std::vector<std::uint8_t> f32(rows * kCols * sizeof(float));
      Expect(ConvertRows(*tensor, GgmlType::kF32, first, rows, f32.data(),
                         threads, error),
             "rows convert to F32: " + error);
      const auto begin = expected.begin() + first * kCols;
      Expect(Floats(f32) == std::vector<float>(begin, begin + rows * kCols),
             "F32 rows are the decoded values");
      std::vector<std::uint8_t> q8(rows * 34);
      std::vector<std::uint8_t> direct(rows * 34);
      Expect(ConvertRows(*tensor, GgmlType::kQ8_0, first, rows, q8.data(),
                         threads, error),
             "rows convert to Q8_0: " + error);
      gufo::quant::EncodeQ8_0(&*begin, direct.data(), rows * kCols);
      Expect(q8 == direct, "Q8_0 rows encode the decoded values");
    }
  }
  std::vector<std::uint8_t> out(2 * kRows * kCols * sizeof(float));
  Expect(
      !ConvertRows(*tensor, GgmlType::kF32, 2 * kRows, 1, out.data(), 1, error),
      "rows past the tensor are refused");
  Expect(!ConvertRows(*tensor, GgmlType::kQ6_K, 0, 1, out.data(), 1, error),
         "only Q8_0 and F32 are targets");

  auto* first = const_cast<std::uint8_t*>(tensor->data.data());
  first[0] = 100;  // values F32 holds and Q8_0 does not
  Expect(!ConvertRows(*tensor, GgmlType::kQ8_0, 0, 2 * kRows, out.data(), 3,
                      error) &&
             error.find("Q8_0 cannot hold") != std::string::npos,
         "a value Q8_0 cannot hold is refused");
  first[0] = 0xFF;
  Expect(!ConvertRows(*tensor, GgmlType::kF32, 0, 1, out.data(), 1, error) &&
             error.find("not valid nibbles data") != std::string::npos,
         "invalid data is refused");
}

// Q6_K needs no registration and no key, and its rows convert to the bytes that
// decoding and encoding them by hand gives.
void TestQ6K() {
  constexpr std::size_t kCols = 512;
  constexpr std::size_t kRows = 5;
  constexpr std::size_t kRowBytes = kCols / 256 * 210;
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "custom");
  builder.AddTensor("a", {kCols, kRows}, GgmlType::kQ6_K, 0);
  auto bytes = builder.Build(kRows * kRowBytes);
  std::uint8_t* data = bytes.data() + bytes.size() - kRows * kRowBytes;
  for (std::size_t i = 0; i < kRows * kRowBytes; ++i)
    data[i] = static_cast<std::uint8_t>((i + 1) * 2654435761U >> 13);
  for (std::size_t block = 0; block < kRows * 2; ++block)
    data[block * 210 + 209] = 0x1C;  // a small, finite scale
  std::string error;
  const auto reader =
      GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  const auto tensor = reader ? gufo::quant::BindFormattedTensor(
                                   *reader, *reader->FindTensor("a"), error)
                             : nullptr;
  Expect(tensor != nullptr, "a Q6_K tensor binds: " + error);
  if (!tensor)
    return;
  std::vector<float> values(kRows * kCols);
  std::vector<std::uint8_t> want(kRows * kCols / 32 * 34);
  std::vector<std::uint8_t> got(want.size());
  gufo::quant::DequantizeQ6_K(data, values.data(), values.size());
  gufo::quant::EncodeQ8_0(values.data(), want.data(), values.size());
  Expect(gufo::quant::ConvertRows(*tensor, GgmlType::kQ8_0, 0, kRows,
                                  got.data(), 2, error) &&
             got == want,
         "Q6_K rows convert to Q8_0: " + error);
}

}  // namespace

int main() {
  TestRegistration();
  TestSizes();
  TestReader();
  TestConversion();
  TestQ6K();
  return failures == 0 ? 0 : 1;
}
