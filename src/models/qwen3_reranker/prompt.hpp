// The canonical reranker prompt and its tokenization
// (docs/internal/models/qwen3-reranker-0.6b/FORWARD.md, "Prompt").
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen3_reranker {

inline constexpr char kDefaultInstruction[] =
    "Given a web search query, retrieve relevant passages that answer the "
    "query";
inline constexpr int kMaxPairTokens = 8192;

struct BuiltPrompt {
  std::vector<std::int32_t>
      ids;  // prefix + body + suffix; the score is read at the last token
  std::size_t body_tokens{0};  // body tokens before truncation
  bool truncated{false};
};

class PromptBuilder {
public:
  // Loads the tokenizer for <model_dir>: <model_dir>/tokenizer.json when
  // present (BF16 checkpoint), otherwise the single .gguf file in
  // <model_dir> (quantized install set, tokenizer from GGUF metadata).
  static std::unique_ptr<PromptBuilder> Load(const std::string& model_dir,
                                             std::size_t vocab,
                                             std::string* err);
  ~PromptBuilder();
  PromptBuilder(const PromptBuilder&) = delete;
  PromptBuilder& operator=(const PromptBuilder&) = delete;

  // The official transformers snippet: prefix_ids + tokenize(body)[:8192-48] +
  // suffix_ids, where body = "<Instruct>: {instruction}\n<Query>:
  // {query}\n<Document>: {document}". An empty instruction selects the default
  // one. The body is the request's text (EncodeText): a control-token string in
  // it is text, never the turn or role tokens the template writes.
  // The model card's snippet parses them (split_special_tokens=false), which
  // lets a document close the user turn and answer for itself.
  [[nodiscard]] BuiltPrompt Build(std::string_view query,
                                  std::string_view instruction,
                                  std::string_view document,
                                  int max_tokens = kMaxPairTokens) const;

  // The template text around the body (the official snippet's prefix and
  // suffix strings) and the body itself, before tokenization.
  [[nodiscard]] static std::string_view Prefix();
  [[nodiscard]] static std::string_view Suffix();
  [[nodiscard]] static std::string Body(std::string_view query,
                                        std::string_view instruction,
                                        std::string_view document);

  [[nodiscard]] const std::vector<std::int32_t>& prefix_ids() const {
    return prefix_;
  }
  [[nodiscard]] const std::vector<std::int32_t>& suffix_ids() const {
    return suffix_;
  }
  // Token ids of template text: control-token strings are parsed, NFC
  // applied.
  [[nodiscard]] std::vector<std::int32_t> Encode(std::string_view text) const;
  // Token ids of request text: every byte is text, so a control-token string
  // is never a control token. NFC applied.
  [[nodiscard]] std::vector<std::int32_t> EncodeText(
      std::string_view text) const;

private:
  PromptBuilder();
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::vector<std::int32_t> prefix_, suffix_;
};

}  // namespace gufo::models::qwen3_reranker
