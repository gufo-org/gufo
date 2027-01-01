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
    constexpr std::size_t kWords = (std::size_t{64} << 20) / 4;
    try {
      for (;;)
        taken_.push_back(program_.AllocateInstructions(kWords));
    } catch (const npu::InstructionSpaceError&) {
      if (!taken_.empty())
        taken_.pop_back();
    }
  }

private:
  npu::Program program_;
  std::vector<npu::Instructions> taken_;
};

}  // namespace gufo::testing

#endif  // GUFO_MODELS_EMBEDDING_GEMMA2_TESTS_INSTRUCTION_SPACE_HPP_
