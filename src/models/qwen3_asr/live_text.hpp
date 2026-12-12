#ifndef GUFO_MODELS_QWEN3_ASR_LIVE_TEXT_HPP_
#define GUFO_MODELS_QWEN3_ASR_LIVE_TEXT_HPP_

#include <string>
#include <string_view>

namespace gufo::models::qwen3_asr {

/// Returns the longest UTF-8-aligned stable prefix shared by two consecutive
/// live hypotheses (LocalAgreement-2), stopping before the word that touches
/// the audio frontier. Holds back a prefix of one unfinished ASCII word.
[[nodiscard]] std::string_view StableLivePrefix(std::string_view previous,
                                                std::string_view current);

/// Returns the text to send after `emitted` so the final transcript of a live
/// piece reads as `final_text` without revising sent text. Where the final
/// text differs, it resumes after as many words (or CJK characters) as were
/// sent, so a revised word stays as sent and the next one follows it.
[[nodiscard]] std::string LiveFinalSuffix(std::string_view emitted,
                                          std::string_view final_text);

}  // namespace gufo::models::qwen3_asr

#endif  // GUFO_MODELS_QWEN3_ASR_LIVE_TEXT_HPP_
