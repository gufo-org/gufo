// OpenAI request bodies for a package's chat program, and the canonical
// tool-call markup Gufo's parsers read.
#ifndef GUFO_LOOM_CHAT_HPP_
#define GUFO_LOOM_CHAT_HPP_

#include <cstdint>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <span>
#include <string>
#include <string_view>

namespace gufo::loom {

const char* RoleName(ext::ChatRole role);
json::Value ParseOr(const std::string& text, json::Value fallback);
std::string Base64(std::span<const std::uint8_t> bytes);
std::string_view MediaType(std::span<const std::uint8_t> bytes);
json::Value ContentParts(const ext::ChatMessage& message);
// The request's reasoning in the terms the package declares ("chat" of its
// llm_config.json). An effort it has no instruction for becomes the next
// higher one it has, else its highest. A package that always thinks gets its
// lowest effort when the request turns thinking off.
ReasoningOptions PackageReasoning(const json::Value& chat,
                                  ReasoningOptions reasoning);
// `chat`: the package's dialect, when it has one, for PackageReasoning.
std::string ChatBody(const std::string& model, const ext::ChatRequest& request,
                     bool with_effort = true,
                     const json::Value* chat = nullptr);
// `logits` adds the package's documented request key ("logits": true), which
// makes the row's selecting spans leave their full logit row.
// `min_p` sends that control too, for packages whose sampler has it.
std::string SamplingBody(const std::string& model,
                         const sampling::SamplingConfig& config,
                         bool logits = false, bool min_p = false);
std::string ToolMarkup(std::string_view calls_json, bool qwen = false);

}  // namespace gufo::loom

#endif  // GUFO_LOOM_CHAT_HPP_
