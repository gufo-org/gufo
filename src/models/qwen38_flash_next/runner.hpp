#pragma once

// Qwen3.8-Flash-Next's serving runner: the shared qwen4exp engine
// (src/families/qwen/qwen4exp_engine/runner.hpp) bound to this model's
// ModelTraits and operator table. Extensions serving another Flash-Next
// artifact format call the weight-source overload.

#include <memory>
#include <string>

#include "gufo/ext/text.hpp"
#include "src/families/qwen/qwen4exp_engine/runner.hpp"

namespace gufo::models::qwen38_flash_next {

#if defined(ENGINE_ENABLE_HIP)
std::shared_ptr<ext::TextModelRunner> CreateQwenFlashNextTextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

/// The serving runner over a non-GGUF artifact: `weights` (required) reads
/// `options.model_path` and `stages` (null: GGUF defaults) runs its tensors
/// (qwen4exp::CreateQwen4expTextRunner).
std::shared_ptr<ext::TextModelRunner> CreateQwenFlashNextTextRunner(
    const ext::TextRunnerOptions& options,
    std::unique_ptr<ext::qwen::qwen4exp::Stages> stages,
    std::unique_ptr<ext::qwen::qwen4exp::WeightSource> weights,
    std::string* error);
#endif

}  // namespace gufo::models::qwen38_flash_next
