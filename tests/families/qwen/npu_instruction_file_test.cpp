// ReadCompressedInstructions: the qwen3pre instruction streams are stored
// gzip-compressed. Without arguments, checks the loader's errors on small
// files. With a qwen3pre design directory, checks that each variant's stream
// inflates to the SHA-256 qwen3pre.py recorded from IRON's uncompressed
// output.

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/npu/instruction_file.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/npu/npu.hpp"

namespace {

namespace fs = std::filesystem;
using gufo::npu::ReadCompressedInstructions;

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

// gzip.compress(bytes(range(16)), 9, mtime=0): four words.
constexpr std::array<std::uint8_t, 36> kFourWords = {
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0x63, 0x60,
    0x64, 0x62, 0x66, 0x61, 0x65, 0x63, 0xe7, 0xe0, 0xe4, 0xe2, 0xe6, 0xe1,
    0xe5, 0xe3, 0x07, 0x00, 0x88, 0xe2, 0xce, 0xce, 0x10, 0x00, 0x00, 0x00};

void Write(const fs::path& file, std::span<const std::uint8_t> bytes) {
  std::ofstream out(file, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

// The loader must throw an Error naming the file and containing `reason`.
void ExpectError(const fs::path& file, const std::string& reason) {
  try {
    (void)ReadCompressedInstructions(file);
    Expect(false, file.string() + ": loaded, expected '" + reason + "'");
  } catch (const gufo::npu::Error& error) {
    const std::string message = error.what();
    Expect(message.find(file.string()) != std::string::npos,
           "error does not name the file: " + message);
    Expect(message.find(reason) != std::string::npos,
           "error lacks '" + reason + "': " + message);
  }
}

void CheckErrors() {
  const fs::path dir =
      fs::temp_directory_path() / "gufo_npu_instruction_file_test";
  fs::create_directories(dir);
  std::vector<std::uint8_t> bytes(kFourWords.begin(), kFourWords.end());

  const auto good = dir / "good.bin.gz";
  Write(good, bytes);
  const auto words = ReadCompressedInstructions(good);
  Expect(words.size() == 4, "four words decoded");
  Expect(
      words.size() == 4 && words[0] == 0x03020100u && words[3] == 0x0f0e0d0cu,
      "little-endian words");
  auto counting = gufo::npu::Device::Counting();
  const auto program = gufo::npu::Program::Load(counting, dir / "none.xclbin");
  Expect(gufo::npu::LoadCompressedInstructions(counting, program, good)
                 .capacity() == words.size(),
         "a counting device takes the recorded size");

  ExpectError(dir / "missing.bin.gz", "cannot open");

  const auto truncated = dir / "truncated.bin.gz";
  Write(truncated, std::span(bytes).first(bytes.size() - 6));
  ExpectError(truncated, "truncated or corrupt gzip data");
  // Cut inside the deflate data, the trailer kept: the decoder sees the end.
  const auto cut = dir / "cut.bin.gz";
  auto short_body = bytes;
  short_body.erase(short_body.begin() + 14, short_body.begin() + 20);
  Write(cut, short_body);
  ExpectError(cut, "gzip data");

  const auto crc = dir / "crc.bin.gz";
  auto bad_crc = bytes;
  bad_crc[bad_crc.size() - 8] ^= 1;
  Write(crc, bad_crc);
  ExpectError(crc, "corrupt gzip data");

  const auto plain = dir / "plain.bin.gz";
  Write(plain, std::span(bytes).subspan(10));  // no gzip header
  ExpectError(plain, "not a gzip-compressed instruction stream");

  const auto partial = dir / "partial.bin.gz";
  auto bad_size = bytes;
  bad_size[bad_size.size() - 4] = 15;  // ISIZE 15: not whole words
  Write(partial, bad_size);
  ExpectError(partial, "not a stream of 32-bit words");

  const auto empty = dir / "empty.bin.gz";
  Write(empty, {});
  ExpectError(empty, "not a gzip-compressed instruction stream");

  const auto trailing = dir / "trailing.bin.gz";
  auto extra = bytes;
  // Four more bytes that again read as ISIZE 16, so only the decoder sees them.
  extra.insert(extra.end(), {0x10, 0x00, 0x00, 0x00});
  Write(trailing, extra);
  ExpectError(trailing, "bytes after the gzip member");

  std::error_code ec;
  fs::remove_all(dir, ec);
}

void CheckDesign(const fs::path& dir) {
  for (const int m : {256, 512, 1024}) {
    const auto stem = dir / ("qwen3pre_" + std::to_string(m));
    const auto stream = fs::path(stem.string() + ".bin.gz");
    const auto recorded = fs::path(stem.string() + ".bin.sha256");
    std::ifstream in(recorded);
    std::string expected;
    in >> expected;
    Expect(expected.size() == 64, recorded.string() + ": no SHA-256");
    try {
      const auto start = std::chrono::steady_clock::now();
      const auto words = ReadCompressedInstructions(stream);
      const std::chrono::duration<double, std::milli> took =
          std::chrono::steady_clock::now() - start;
      const auto bytes = std::as_bytes(std::span(words));
      const std::string actual = gufo::crypto::Sha256Hex(
          {reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
      Expect(actual == expected, stream.string() + ": inflates to " + actual +
                                     ", recorded " + expected);
      std::printf(
          "qwen3pre_%d: %zu bytes compressed, %zu inflated in %.2f ms, "
          "sha256 %s\n",
          m, static_cast<std::size_t>(fs::file_size(stream)), bytes.size(),
          took.count(), actual.c_str());
    } catch (const std::exception& error) {
      Expect(false, error.what());
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1)
    CheckDesign(argv[1]);
  else
    CheckErrors();
  if (failures != 0)
    return 1;
  std::printf("PASS\n");
  return 0;
}
