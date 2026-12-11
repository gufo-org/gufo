#include "src/models/qwen3_embedding/runner.hpp"

#include <atomic>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/families/qwen/control_tokens/control_tokens.hpp>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen3_embedding/config.hpp"
#include "src/models/qwen3_embedding/engine.hpp"

namespace gufo::models::qwen3_embedding {
namespace {

#if defined(ENGINE_ENABLE_HIP)
// Qwen3-Embedding reads text only: the parts of an input are joined, and a
// non-text part is refused with the status the embedding service maps to its
// HTTP error. The service already prefixes the request's prompt (the
// sentence-transformers `query` template, or nothing for documents), so the
// runner joins the parts verbatim: the full text is `{prompt}{input}`, which
// matches the checkpoint README's `Instruct: {task}\nQuery:{query}` form.
bool JoinText(const gufo::ext::EmbeddingInput& input, std::string* text,
              gufo::ext::EmbeddingStatus* status, std::string* error) {
  using gufo::ext::EmbeddingStatus;
  for (const auto& part : input.content) {
    if (part.type == gufo::ext::EmbeddingPart::Type::kText) {
      *text += part.value;
      continue;
    }
    if (error != nullptr) {
      const char* kind = part.type == gufo::ext::EmbeddingPart::Type::kImage
                             ? "an image"
                         : part.type == gufo::ext::EmbeddingPart::Type::kVideo
                             ? "a video"
                             : "an audio clip";
      *error = std::string("Qwen3-Embedding encodes text only; input has ") +
               kind + " part";
    }
    *status = part.type == gufo::ext::EmbeddingPart::Type::kAudio
                  ? EmbeddingStatus::kInvalidAudioInput
              : part.type == gufo::ext::EmbeddingPart::Type::kVideo
                  ? EmbeddingStatus::kInvalidVideoInput
                  : EmbeddingStatus::kInvalidInput;
    return false;
  }
  return true;
}

class Runner final : public gufo::ext::EmbeddingRunner {
public:
  Runner(std::unique_ptr<Engine> engine,
         std::unique_ptr<gufo::tokenization::QwenTokenizer> tokenizer)
      : engine_(std::move(engine)), tokenizer_(std::move(tokenizer)) {}

  gufo::ext::EmbeddingStatus EmbedInputs(
      const std::vector<gufo::ext::EmbeddingInput>& inputs,
      const std::function<bool()>& is_cancelled,
      gufo::ext::EmbeddingBatch* batch, std::string* error,
      const gufo::ext::EmbeddingRequestOptions& request) override {
    using gufo::ext::EmbeddingStatus;
    batch->embeddings.clear();
    batch->token_counts.clear();
    batch->failed_index = 0;
    if (inputs.empty())
      return EmbeddingStatus::kOk;
    if (lost_.load()) {
      if (error != nullptr)
        *error =
            "the device was lost after an earlier error; restart the service";
      return EmbeddingStatus::kDeviceLost;
    }

    constexpr std::size_t kMaxTokens = gufo::ext::kMaxInputTokens;
    // The checkpoint pools the post-processor EOS: tokenizer.json appends
    // <|endoftext|> (151643) to every single sequence (TemplateProcessing),
    // and 1_Pooling pools that last token. Encode without specials, then
    // append it, reserving one slot so truncate keeps head + EOS like the
    // reference truncation. Never use GetEosTokenId here: it prefers
    // <|im_end|> (151645), which is the wrong pooling position.
    const std::string kEosName(gufo::tokenization::kEndOfText);
    const auto eos_opt = tokenizer_->FindSpecialToken(kEosName);
    if (!eos_opt) {
      if (error != nullptr)
        *error = "tokenizer.json is missing " + kEosName;
      return EmbeddingStatus::kFailed;
    }
    const std::uint32_t eos = *eos_opt;
    std::vector<std::vector<std::int32_t>> seqs;
    seqs.reserve(inputs.size());
    try {
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (is_cancelled && is_cancelled())
          return EmbeddingStatus::kCancelled;
        std::string text;
        EmbeddingStatus unsupported = EmbeddingStatus::kOk;
        if (!JoinText(inputs[i], &text, &unsupported, error))
          return unsupported;
        gufo::tokenization::TokenizerOptions opts;
        opts.add_bos = false;
        opts.add_eos = false;
        opts.parse_special_tokens = false;
        std::vector<std::uint32_t> ids = tokenizer_->Encode(text, opts);
        if (ids.empty()) {
          if (error != nullptr)
            *error = "input " + std::to_string(i) + " has no tokens";
          return EmbeddingStatus::kInvalidInput;
        }
        // The checkpoint's context is 32k, but the service window is 8,192
        // tokens including the pooled EOS: over-length input returns the
        // service's context error rather than truncating silently.
        // `truncate:true` keeps the head, like the checkpoint README's
        // `truncation=True` tokenization which reserves room for EOS.
        if (ids.size() + 1 > kMaxTokens && !request.truncate) {
          batch->failed_index = i;
          if (error != nullptr)
            *error = "input " + std::to_string(i) + " exceeds " +
                     std::to_string(kMaxTokens) +
                     " tokens; set truncate to keep its head";
          return EmbeddingStatus::kInputTooLong;
        }
        if (ids.size() + 1 > kMaxTokens)
          ids.resize(kMaxTokens - 1);
        ids.push_back(eos);
        batch->token_counts.push_back(ids.size());
        std::vector<std::int32_t> s;
        s.reserve(ids.size());
        for (const auto id : ids)
          s.push_back(static_cast<std::int32_t>(id));
        seqs.push_back(std::move(s));
      }
    } catch (const std::exception& e) {
      if (error != nullptr)
        *error = std::string("tokenizing the request failed: ") + e.what();
      return EmbeddingStatus::kFailed;
    } catch (...) {
      if (error != nullptr)
        *error = "tokenizing the request failed";
      return EmbeddingStatus::kFailed;
    }

    if (is_cancelled && is_cancelled())
      return EmbeddingStatus::kCancelled;
    std::vector<std::vector<float>> vectors;
    std::string err;
    Status st;
    {
      // One request on the device at a time.
      std::lock_guard<std::mutex> lock(device_mutex_);
      st = engine_->Embed(seqs, is_cancelled, &vectors, &err);
    }
    switch (st) {
      case Status::kOk:
        break;
      case Status::kCancelled:
        return EmbeddingStatus::kCancelled;
      case Status::kInvalid:
        if (error != nullptr)
          *error = err;
        return EmbeddingStatus::kInvalidInput;
      case Status::kFailed:
        if (error != nullptr)
          *error = err;
        return EmbeddingStatus::kFailed;
      case Status::kDeviceLost:
        lost_.store(true);
        if (error != nullptr)
          *error = err;
        return EmbeddingStatus::kDeviceLost;
    }
    batch->embeddings = std::move(vectors);
    return EmbeddingStatus::kOk;
  }

  bool device_lost() const noexcept override { return lost_.load(); }

private:
  std::unique_ptr<Engine> engine_;
  std::unique_ptr<gufo::tokenization::QwenTokenizer> tokenizer_;
  std::mutex device_mutex_;
  std::atomic<bool> lost_{false};
};
#endif

}  // namespace

std::unique_ptr<gufo::ext::EmbeddingRunner> CreateRunner(
    const gufo::ext::EmbeddingRunnerOptions& options, std::string* error) {
#if !defined(ENGINE_ENABLE_HIP)
  if (error != nullptr)
    *error = "qwen3-embedding requires the HIP backend";
  return nullptr;
#else
  auto engine = Engine::Create(options.model_root, EngineOptions{}, error);
  if (!engine)
    return nullptr;
  // BF16 checkpoint: tokenizer.json on disk. Quantized install set: the
  // single .gguf file carries the same vocabulary and merges (proven
  // identical on the committed fixtures), so no second component is needed.
  // GGUF metadata does not encode the NFC normalizer or the plain
  // byte-level stages; the loader assumes them, matching both official
  // checkpoints.
  std::unique_ptr<gufo::tokenization::QwenTokenizer> tokenizer;
  std::string msg;
  if (std::filesystem::exists(std::filesystem::path(options.model_root) /
                              "tokenizer.json")) {
    std::ifstream tok(options.model_root + "/tokenizer.json", std::ios::binary);
    if (!tok) {
      if (error != nullptr)
        *error = "cannot read " + options.model_root + "/tokenizer.json";
      return nullptr;
    }
    std::ostringstream ss;
    ss << tok.rdbuf();
    tokenizer = gufo::tokenization::QwenTokenizer::CreateFromTokenizerJson(
        ss.str(), static_cast<std::size_t>(engine->config().vocab), &msg);
    if (!tokenizer) {
      if (error != nullptr)
        *error = "tokenizer.json: " + msg;
      return nullptr;
    }
  } else {
    std::string gguf_path;
    std::string find_err;
    if (!FindSingleGguf(options.model_root, &gguf_path, &find_err)) {
      if (error != nullptr)
        *error = find_err;
      return nullptr;
    }
    auto reader = gufo::core::GgufReader::OpenFile(gguf_path, &msg);
    if (!reader) {
      if (error != nullptr)
        *error = "cannot open " + gguf_path + ": " + msg;
      return nullptr;
    }
    tokenizer =
        gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &msg);
    if (!tokenizer) {
      if (error != nullptr)
        *error = gguf_path + ": " + msg;
      return nullptr;
    }
  }
  return std::make_unique<Runner>(std::move(engine), std::move(tokenizer));
#endif
}

}  // namespace gufo::models::qwen3_embedding
