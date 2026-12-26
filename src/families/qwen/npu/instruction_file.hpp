#ifndef GUFO_FAMILIES_QWEN_NPU_INSTRUCTION_FILE_HPP_
#define GUFO_FAMILIES_QWEN_NPU_INSTRUCTION_FILE_HPP_

#include <cstdint>
#include <filesystem>
#include <vector>

#include "src/platform/npu/npu.hpp"

namespace gufo::npu {

// The words of a gzip-compressed mlir-aie instruction stream (`.bin.gz`:
// the `.bin` of little-endian 32-bit words, compressed when the design is
// built). Throws Error naming the file when it is missing, truncated,
// corrupt or not a whole number of words.
[[nodiscard]] std::vector<std::uint32_t> ReadCompressedInstructions(
    const std::filesystem::path& file);

// A stream of `program`, on `device`, with those words. On a counting device
// it only has their size, which the file records.
[[nodiscard]] Instructions LoadCompressedInstructions(
    const Device& device, const Program& program,
    const std::filesystem::path& file);

}  // namespace gufo::npu

#endif  // GUFO_FAMILIES_QWEN_NPU_INSTRUCTION_FILE_HPP_
