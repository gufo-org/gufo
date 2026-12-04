#include "src/models/qwen38_flash_next/runner.hpp"

#include <utility>

#include "src/families/qwen/qwen4exp_engine/stages.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/model_ops.hpp"
#include "src/models/qwen38_flash_next/traits.hpp"

namespace gufo::models::qwen38_flash_next {

std::shared_ptr<ext::TextModelRunner> CreateQwenFlashNextTextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  return qwen4exp::CreateQwen4expTextRunner(Traits(), rocm::Ops(), options,
                                            error);
}

std::shared_ptr<ext::TextModelRunner> CreateQwenFlashNextTextRunner(
    const ext::TextRunnerOptions& options,
    std::unique_ptr<ext::qwen::qwen4exp::Stages> stages,
    std::unique_ptr<ext::qwen::qwen4exp::WeightSource> weights,
    std::string* error) {
  return qwen4exp::CreateQwen4expTextRunner(Traits(), rocm::Ops(), options,
                                            std::move(stages),
                                            std::move(weights), error);
}

}  // namespace gufo::models::qwen38_flash_next
