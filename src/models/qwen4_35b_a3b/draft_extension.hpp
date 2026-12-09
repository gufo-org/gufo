#ifndef GUFO_MODELS_QWEN4_35B_A3B_DRAFT_EXTENSION_HPP_
#define GUFO_MODELS_QWEN4_35B_A3B_DRAFT_EXTENSION_HPP_

#include <cstdint>

#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

namespace gufo::models::qwen4_35b_a3b {

/// Tokens above the draft prefix that an MTP draft table takes on demand
/// (draft_vocab.hpp, DraftVocab::CatchUp with an extension). The prefix is the
/// vocabulary's early merges, which cover English and code, but Czech words
/// mostly lie above it: in Qwen4's own Czech output about one token in six
/// did, nearly every sentence brought a new one, and so 86-98% of Czech draft
/// steps fell back to the full 400 MB head instead of the 160 MB prefix.
///
/// `ids` is every non-special token above the prefix whose text holds a Czech
/// or Slovak accented letter, plus the most frequent unaccented tokens above
/// the prefix in Qwen4's own Czech prose, chat and reasoning (kCzechTokens).
/// `triggers` are the ones that move a request's table to the extension: the
/// tokens holding a letter Czech and Slovak use but Spanish, French,
/// Portuguese, Polish and German do not (č, ě, ř, ů, ž and the like). Text in
/// those languages shares the acute vowels and some word pieces, but under
/// seeded sampling it decoded no faster with the Czech rows, so it keeps its
/// 1,024-row table; so does English that uses the list's markdown or emoji.
/// Tokens are matched by their text, so a vocabulary without them just gets
/// a smaller extension.
///
/// Only proposals change: the target verifies every drafted token over the
/// full vocabulary, so greedy output is unchanged.
[[nodiscard]] qwen4exp::DraftExtensionTokens DraftExtension(
    const tokenization::QwenTokenizer& tokenizer, std::uint32_t prefix,
    std::uint32_t vocab);

}  // namespace gufo::models::qwen4_35b_a3b

#endif
