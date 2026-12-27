#include "src/families/qwen/npu/instruction_file.hpp"

#include <cstddef>
#include <fstream>
#include <iterator>
#include <span>
#include <string>

#include "src/formats/gzip/cpp/gzip.hpp"
#include "src/platform/npu/npu.hpp"

namespace gufo::npu {
namespace {

// Far above any design's stream (qwen3pre_1024: 8.8 MB); a damaged length
// field must not size a huge allocation.
constexpr std::size_t kMaxStreamBytes = std::size_t{256} << 20;

}  // namespace

std::vector<std::uint32_t> ReadCompressedInstructions(
    const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in)
    throw Error("cannot open NPU instruction stream " + file.string());
  const std::vector<char> text((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
  if (in.bad())
    throw Error("cannot read NPU instruction stream " + file.string());
  const auto bytes = std::as_bytes(std::span(text));
  const auto size = core::GzipRecordedSize(bytes);
  if (!size)
    throw Error(file.string() + ": not a gzip-compressed instruction stream");
  if (*size == 0 || *size % 4 != 0 || *size > kMaxStreamBytes)
    throw Error(file.string() +
                ": truncated or corrupt gzip data (its trailer records " +
                std::to_string(*size) +
                " bytes, not a stream of 32-bit words)");
  std::vector<std::uint32_t> words(*size / 4);
  const auto status =
      core::DecodeGzip(bytes, std::as_writable_bytes(std::span(words)));
  if (status != core::GzipStatus::kOk)
    throw Error(file.string() + ": " +
                std::string(core::GzipStatusText(status)));
  return words;
}

Instructions LoadCompressedInstructions(const Device& device,
                                        const Program& program,
                                        const std::filesystem::path& file) {
  if (device.counting()) {
    // The last four bytes; what is wrong with the file is the load's to say.
    std::uint8_t size[4]{};
    std::ifstream in(file, std::ios::binary);
    in.seekg(-4, std::ios::end);
    if (!in.read(reinterpret_cast<char*>(size), 4))
      throw Error("cannot read NPU instruction stream " + file.string());
    const std::size_t bytes = std::size_t{size[0]} | std::size_t{size[1]} << 8 |
                              std::size_t{size[2]} << 16 |
                              std::size_t{size[3]} << 24;
    return program.AllocateInstructions(bytes / 4);
  }
  const auto words = ReadCompressedInstructions(file);
  Instructions out = program.AllocateInstructions(words.size());
  out.Assign(words);
  return out;
}

}  // namespace gufo::npu
