#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNNER_HPP_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNNER_HPP_

#include <gufo/ext/experimental/text_tp.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace gufo::models::deepseek_v41_flash {

std::shared_ptr<ext::TextModelRunner> CreateDeepSeekTextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

/// One rank of a TP2 pair (`gufo serve llm --tp-world-size 2`): each rank
/// holds half the rows of the split weights (ds41_tp_split) and the pair
/// gathers every split output, so both ranks produce the tokens one GPU
/// would.
std::shared_ptr<ext::TextModelRunner> CreateDeepSeekTpTextRunner(
    const ext::TextRunnerOptions& options,
    const ext::experimental::TpPair& pair, std::string* error);

}  // namespace gufo::models::deepseek_v41_flash

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNNER_HPP_
