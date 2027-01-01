#ifndef GUFO_MODELS_EMBEDDING_GEMMA2_TESTS_INSTRUCTION_SPACE_HPP_
#define GUFO_MODELS_EMBEDDING_GEMMA2_TESTS_INSTRUCTION_SPACE_HPP_

#include <cstddef>
#include <filesystem>
#include <vector>

#include "gufo/ext/experimental/npu.hpp"

namespace gufo::testing {

/// Takes what the NPU driver has for the instruction streams of this process
/// but for 64 MiB, all there is up to Linux 7.1.
class LittleInstructionSpace {
public:
  LittleInstructionSpace(npu::Device& device,
                         const std::filesystem::path& xclbin)
      : program_(npu::Program::Load(device, xclbin)) {
    // Everything, in ever smaller blocks, then one of 64 MiB back. An older
    // driver has no room for such a block: there all of it goes back.
    std::size_t large = 0;
    for (std::size_t bytes = kLeft; bytes >= 4096; bytes /= 2) {
      try {
        for (;;)
          taken_.push_back(program_.AllocateInstructions(bytes / 4));
      } catch (const npu::InstructionSpaceError&) {
      }
      if (bytes == kLeft)
        large = taken_.size();
    }
    if (large > 0)
      taken_.erase(taken_.begin());
    else
      taken_.clear();
  }

private:
  static constexpr std::size_t kLeft = std::size_t{64} << 20;
  npu::Program program_;
  std::vector<npu::Instructions> taken_;
};

}  // namespace gufo::testing

#endif  // GUFO_MODELS_EMBEDDING_GEMMA2_TESTS_INSTRUCTION_SPACE_HPP_
