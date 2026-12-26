#include "src/models/qwen3_reranker/runner.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/memory_need.hpp>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/models/qwen3_reranker/engine.hpp"
#include "src/models/qwen3_reranker/prompt.hpp"

namespace gufo::models::qwen3_reranker {
namespace {

// Stable logistic function in fp32.
float Sigmoid(float m) {
  if (m >= 0.0F)
    return 1.0F / (1.0F + std::exp(-m));
  const float e = std::exp(m);
  return e / (1.0F + e);
}

// The text of a query or document. False, naming the part, for an image or
// video part.
bool TextOf(const gufo::ext::RerankInput& input, const std::string& what,
            std::string* text, std::string* error) {
  for (const auto& part : input.content) {
    if (part.type != gufo::ext::EmbeddingPart::Type::kText) {
      if (error) {
        *error =
            what + " has " +
            (part.type == gufo::ext::EmbeddingPart::Type::kImage ? "an image"
             : part.type == gufo::ext::EmbeddingPart::Type::kVideo
                 ? "a video"
                 : "an audio") +
            " part; Qwen3-Reranker scores text only";
      }
      return false;
    }
    *text += part.value;
  }
  return true;
}

class Runner final : public gufo::ext::RerankRunner {
public:
  Runner(std::unique_ptr<Engine> engine, std::unique_ptr<PromptBuilder> prompt)
      : engine_(std::move(engine)), prompt_(std::move(prompt)) {}

  gufo::ext::RerankStatus Rerank(
      const gufo::ext::RerankInput& query_input,
      std::span<const gufo::ext::RerankInput> document_inputs,
      const std::function<bool()>& is_cancelled, gufo::ext::RerankScores* out,
      std::string* error,
      const gufo::ext::RerankRequestOptions& request) override {
    using gufo::ext::RerankStatus;
    // Qwen3-Reranker reads text only: the parts of an input are joined, and an
    // image or video part is refused.
    std::string query;
    if (!TextOf(query_input, "the query", &query, error))
      return RerankStatus::kUnsupportedInput;
    std::vector<std::string> documents(document_inputs.size());
    for (std::size_t i = 0; i < document_inputs.size(); ++i) {
      if (!TextOf(document_inputs[i], "document " + std::to_string(i),
                  &documents[i], error)) {
        return RerankStatus::kUnsupportedInput;
      }
    }
    if (lost_.load()) {
      if (error)
        *error =
            "the device was lost after an earlier error; restart the service";
      return RerankStatus::kDeviceLost;
    }
    if (documents.empty()) {
      if (error)
        *error = "no documents";
      return RerankStatus::kInvalidInput;
    }
    std::vector<std::vector<std::int32_t>> seqs;
    seqs.reserve(documents.size());
    out->token_counts.clear();
    std::vector<BuiltPrompt> built(documents.size());
    try {
      // A query and instruction that fill the pair leave no room for any
      // document: truncation would cut every document away and score the
      // query alone, so the request is refused whatever `truncate` says.
      if (const auto head = prompt_->Build(query, request.instruction, "");
          head.truncated) {
        if (error) {
          *error = "the query and instruction take " +
                   std::to_string(head.body_tokens) +
                   " tokens, which with the template leaves no room for a "
                   "document within " +
                   std::to_string(kMaxPairTokens) + " tokens";
        }
        return RerankStatus::kInvalidInput;
      }
      // Tokenizing is stateless (const Build/Encode), so the documents are
      // built on a few threads; the results are examined in order.
      const std::size_t nth = std::min<std::size_t>(
          {documents.size(), 8,
           std::max(1U, std::thread::hardware_concurrency())});
      std::atomic<std::size_t> next{0};
      std::mutex failure_mutex;
      std::exception_ptr failure;
      auto work = [&]() noexcept {
        try {
          for (std::size_t i = next.fetch_add(1); i < documents.size();
               i = next.fetch_add(1))
            built[i] = prompt_->Build(query, request.instruction, documents[i]);
        } catch (...) {
          // Stop the others, and report the first failure after the join.
          next.store(documents.size());
          const std::lock_guard<std::mutex> lock(failure_mutex);
          if (!failure)
            failure = std::current_exception();
        }
      };
      std::vector<std::thread> pool;
      try {
        for (std::size_t t = 1; t < nth; ++t)
          pool.emplace_back(work);
      } catch (...) {
        // Fewer threads: this one takes what the missing ones would have.
      }
      work();
      for (auto& t : pool)
        t.join();
      if (failure)
        std::rethrow_exception(failure);
    } catch (const std::exception& e) {
      if (error)
        *error = std::string("tokenizing the request failed: ") + e.what();
      return RerankStatus::kFailed;
    } catch (...) {
      if (error)
        *error = "tokenizing the request failed";
      return RerankStatus::kFailed;
    }
    for (std::size_t i = 0; i < documents.size(); ++i) {
      BuiltPrompt& p = built[i];
      // The contract (RerankRequestOptions): truncate{false} returns
      // kInputTooLong for a pair over 8,192 tokens, and truncate{true} cuts the
      // document tail like the model card's snippet.
      if (p.truncated && !request.truncate) {
        out->failed_index = i;
        if (error) {
          *error = "document " + std::to_string(i) + " exceeds " +
                   std::to_string(kMaxPairTokens) +
                   " tokens with the template; set truncate to cut its tail";
        }
        return RerankStatus::kInputTooLong;
      }
      out->token_counts.push_back(p.ids.size());
      seqs.push_back(std::move(p.ids));
    }
    // Shared prefix: the template head through "<Document>:" tokenized on its
    // own. It is used only when every pair's ids start with exactly those
    // tokens (a cut inside it, or a merge across the boundary, falls back to
    // full prefill). Either way the scores are the same bits (canonical
    // tiling).
    std::size_t shared = 0;
    {
      std::string head = "<Instruct>: ";
      head += request.instruction.empty()
                  ? std::string_view(kDefaultInstruction)
                  : std::string_view(request.instruction);
      head += "\n<Query>: ";
      head += query;
      head += "\n<Document>:";
      std::vector<std::int32_t> pre = prompt_->prefix_ids();
      const auto h = prompt_->EncodeText(head);
      pre.insert(pre.end(), h.begin(), h.end());
      bool ok = true;
      for (const auto& q : seqs)
        ok = ok && q.size() > pre.size() &&
             std::equal(pre.begin(), pre.end(), q.begin()) &&
             engine_->Boundary(q) == pre.size();
      if (ok)
        shared = pre.size();
    }
    // Tokenizing a large request takes a while; a request cancelled meanwhile
    // stops before it waits for the device.
    if (is_cancelled && is_cancelled())
      return RerankStatus::kCancelled;
    std::vector<PairScore> res;
    std::string err;
    Status st;
    {
      // One request on the device at a time.
      std::lock_guard<std::mutex> lock(device_mutex_);
      st = engine_->Score(seqs, is_cancelled, &res, &err, shared);
    }
    switch (st) {
      case Status::kOk:
        break;
      case Status::kCancelled:
        return RerankStatus::kCancelled;
      case Status::kInvalid:
        if (error)
          *error = err;
        return RerankStatus::kInvalidInput;
      case Status::kFailed:
        if (error)
          *error = err;
        return RerankStatus::kFailed;
      case Status::kDeviceLost:
        lost_.store(true);
        if (error)
          *error = err;
        return RerankStatus::kDeviceLost;
    }
    out->scores.resize(res.size());
    for (std::size_t i = 0; i < res.size(); ++i)
      out->scores[i] = Sigmoid(res[i].margin);
    return RerankStatus::kOk;
  }

  std::string ModelId() const override { return "qwen3-reranker-0.6b"; }

  bool device_lost() const noexcept override { return lost_.load(); }

private:
  std::unique_ptr<Engine> engine_;
  std::unique_ptr<PromptBuilder> prompt_;
  std::mutex device_mutex_;
  std::atomic<bool> lost_{false};
};

/// GPU memory the process holds at ready beside the counted weights: the
/// runtime's queues, kernel code and pools (measured).
constexpr std::uint64_t kRuntimeBytes = std::uint64_t{235} << 20;

/// Reports what the load will hold. The scratch of a batch comes with the
/// requests and grows with them, so it is not part of the need. Files that
/// cannot be read are left to the load, which gives the reason.
void AnnounceNeed(const std::string& model_root) {
  gufo::hip::CountingSink weights;
  if (!Engine::Count(model_root, weights))
    return;
  gufo::ext::AnnounceNeed({.weight_bytes = weights.bytes(),
                           .buffer_bytes = kRuntimeBytes,
                           .error_bytes = gufo::ext::kCountedNeedErrorBytes});
}

}  // namespace

std::unique_ptr<gufo::ext::RerankRunner> CreateRunner(
    const gufo::ext::RerankRunnerOptions& options, std::string* error) {
  AnnounceNeed(options.model_root);
  auto engine = Engine::Create(options.model_root, EngineOptions{}, error);
  if (!engine)
    return nullptr;
  auto prompt = PromptBuilder::Load(
      options.model_root, static_cast<std::size_t>(engine->config().vocab),
      error);
  if (!prompt)
    return nullptr;
  return std::make_unique<Runner>(std::move(engine), std::move(prompt));
}

}  // namespace gufo::models::qwen3_reranker
