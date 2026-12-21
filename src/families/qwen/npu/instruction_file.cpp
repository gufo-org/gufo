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

}  // namespace gufo::npu
