#include "src/models/qwen3_reranker/prompt.hpp"

#include <filesystem>
#include <fstream>
#include <gufo/ext/families/qwen/control_tokens/control_tokens.hpp>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <sstream>

#include "src/models/qwen3_reranker/config.hpp"

namespace gufo::models::qwen3_reranker {
namespace {

using tokenization::ConcatControlText;
using tokenization::kImEnd;
using tokenization::kImStart;

// The model card's template: a system turn, the user turn that holds the body,
// and an assistant turn with an empty thought, after which the model would
// answer "yes" or "no".
constexpr std::string_view kSystemTurn =
    "system\nJudge whether the Document meets the requirements based on the "
    "Query and the Instruct provided. Note that the answer can only be "
    "\"yes\" or \"no\".";
constexpr std::string_view kNewline = "\n";
constexpr std::string_view kUserRole = "user\n";
constexpr std::string_view kAssistantTurn =
    "assistant\n<think>\n\n</think>\n\n";
constexpr auto kPrefixText = ConcatControlText<kImStart, kSystemTurn, kImEnd,
                                               kNewline, kImStart, kUserRole>();
constexpr auto kSuffixText =
    ConcatControlText<kImEnd, kNewline, kImStart, kAssistantTurn>();

}  // namespace

std::string_view PromptBuilder::Prefix() {
  return {kPrefixText.data(), kPrefixText.size()};
}

std::string_view PromptBuilder::Suffix() {
  return {kSuffixText.data(), kSuffixText.size()};
}

std::string PromptBuilder::Body(std::string_view query,
                                std::string_view instruction,
                                std::string_view document) {
  std::string body;
  body.reserve(document.size() + query.size() + 96);
  body += "<Instruct>: ";
  body +=
      instruction.empty() ? std::string_view(kDefaultInstruction) : instruction;
  body += "\n<Query>: ";
  body += query;
  body += "\n<Document>: ";
  body += document;
  return body;
}

struct PromptBuilder::Impl {
  std::unique_ptr<gufo::tokenization::QwenTokenizer> tok;
};

PromptBuilder::PromptBuilder() : impl_(std::make_unique<Impl>()) {}
PromptBuilder::~PromptBuilder() = default;

std::unique_ptr<PromptBuilder> PromptBuilder::Load(const std::string& model_dir,
                                                   std::size_t vocab,
                                                   std::string* err) {
  std::unique_ptr<gufo::tokenization::QwenTokenizer> tok;
  std::string msg;
  if (std::filesystem::exists(std::filesystem::path(model_dir) /
                              "tokenizer.json")) {
    std::ifstream f(model_dir + "/tokenizer.json", std::ios::binary);
    if (!f) {
      if (err)
        *err = "cannot read " + model_dir + "/tokenizer.json";
      return nullptr;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string json = ss.str();
    tok = gufo::tokenization::QwenTokenizer::CreateFromTokenizerJson(
        json, vocab, &msg);
    if (!tok) {
      if (err)
        *err = "tokenizer.json: " + msg;
      return nullptr;
    }
  } else {
    // Quantized install set: the single .gguf file carries the same
    // vocabulary and merges (proven identical on the committed fixtures).
    // GGUF metadata does not encode the NFC normalizer or the plain
    // byte-level stages; the loader assumes them, matching the official
    // checkpoint. The rerank template marker guards against an embedding
    // GGUF, whose vocabulary is identical.
    std::string gguf_path;
    if (!FindSingleGguf(model_dir, &gguf_path, &msg)) {
      if (err)
        *err = msg;
      return nullptr;
    }
    auto reader = gufo::core::GgufReader::OpenFile(gguf_path, &msg);
    if (!reader) {
      if (err)
        *err = "cannot open " + gguf_path + ": " + msg;
      return nullptr;
    }
    const auto rerank =
        reader->GetMetadataString("tokenizer.chat_template.rerank");
    const bool has_rerank =
        (rerank.has_value() &&
         rerank->find("Judge whether the Document meets the requirements") !=
             std::string_view::npos) ||
        !reader->GetMetadataStringArray("tokenizer.chat_templates").empty();
    if (!has_rerank) {
      if (err)
        *err = gguf_path + ": missing rerank chat template";
      return nullptr;
    }
    tok = gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &msg);
    if (!tok) {
      if (err)
        *err = gguf_path + ": " + msg;
      return nullptr;
    }
  }
  std::unique_ptr<PromptBuilder> b(new PromptBuilder());
  b->impl_->tok = std::move(tok);
  b->prefix_ = b->Encode(Prefix());
  b->suffix_ = b->Encode(Suffix());
  if (b->prefix_.size() != 39 || b->suffix_.size() != 9) {
    if (err)
      *err = "unexpected template token counts (" +
             std::to_string(b->prefix_.size()) + "/" +
             std::to_string(b->suffix_.size()) +
             "); the tokenizer does not match the reference";
    return nullptr;
  }
  return b;
}

namespace {
std::vector<std::int32_t> EncodeWith(
    const gufo::tokenization::QwenTokenizer& tok, std::string_view text,
    bool control_tokens) {
  gufo::tokenization::TokenizerOptions o;
  o.add_bos = false;
  o.add_eos = false;
  o.parse_special_tokens = control_tokens;
  const auto ids = tok.Encode(text, o);
  return std::vector<std::int32_t>(ids.begin(), ids.end());
}
}  // namespace

std::vector<std::int32_t> PromptBuilder::Encode(std::string_view text) const {
  return EncodeWith(*impl_->tok, text, true);
}

std::vector<std::int32_t> PromptBuilder::EncodeText(
    std::string_view text) const {
  return EncodeWith(*impl_->tok, text, false);
}

BuiltPrompt PromptBuilder::Build(std::string_view query,
                                 std::string_view instruction,
                                 std::string_view document,
                                 int max_tokens) const {
  std::vector<std::int32_t> b = EncodeText(Body(query, instruction, document));
  BuiltPrompt out;
  out.body_tokens = b.size();
  const std::size_t cap =
      static_cast<std::size_t>(max_tokens) - prefix_.size() - suffix_.size();
  if (b.size() > cap) {
    b.resize(
        cap);  // the document's tail is cut; prefix and suffix are always kept
    out.truncated = true;
  }
  out.ids.reserve(prefix_.size() + b.size() + suffix_.size());
  out.ids.insert(out.ids.end(), prefix_.begin(), prefix_.end());
  out.ids.insert(out.ids.end(), b.begin(), b.end());
  out.ids.insert(out.ids.end(), suffix_.begin(), suffix_.end());
  return out;
}

}  // namespace gufo::models::qwen3_reranker
