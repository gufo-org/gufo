#include "src/models/qwen3_reranker/runner.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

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

int EnvInt(const char* name, int dflt) {
  const char* v = std::getenv(name);
  return (v != nullptr && *v != '\0') ? std::atoi(v) : dflt;
}

class Runner final : public gufo::ext::RerankRunner {
public:
  Runner(std::unique_ptr<Engine> engine, std::unique_ptr<PromptBuilder> prompt)
      : engine_(std::move(engine)), prompt_(std::move(prompt)) {
    dump_path_ = std::getenv("QWEN3_RERANKER_MARGIN_DUMP")
                     ? std::getenv("QWEN3_RERANKER_MARGIN_DUMP")
                     : "";
    profile_ = EnvInt("QWEN3_RERANKER_PROFILE", 0) != 0;
  }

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
    const auto t_begin = std::chrono::steady_clock::now();
    std::vector<std::vector<std::int32_t>> seqs;
    seqs.reserve(documents.size());
    out->token_counts.clear();
    // Tokenizing is stateless (const Build/Encode), so the documents are built
    // on a few threads; the results are examined in order.
    std::vector<BuiltPrompt> built(documents.size());
    {
      const std::size_t nth = std::min<std::size_t>(
          {documents.size(), 8,
           std::max(1U, std::thread::hardware_concurrency())});
      std::atomic<std::size_t> next{0};
      auto work = [&]() {
        for (std::size_t i = next.fetch_add(1); i < documents.size();
             i = next.fetch_add(1))
          built[i] = prompt_->Build(query, request.instruction, documents[i]);
      };
      std::vector<std::thread> pool;
      for (std::size_t t = 1; t < nth; ++t)
        pool.emplace_back(work);
      work();
      for (auto& t : pool)
        t.join();
    }
    for (std::size_t i = 0; i < documents.size(); ++i) {
      BuiltPrompt& p = built[i];
      if (p.truncated && !request.truncate &&
          !truncate_by_default_) {  // the contract: truncate{false} ->
                                    // kInputTooLong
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
    // full prefill).
    std::size_t shared = 0;
    if (use_prefix_) {
      std::string head = "<Instruct>: ";
      head += request.instruction.empty()
                  ? std::string_view(kDefaultInstruction)
                  : std::string_view(request.instruction);
      head += "\n<Query>: ";
      head += query;
      head += "\n<Document>:";
      std::vector<std::int32_t> pre = prompt_->prefix_ids();
      const auto h = prompt_->Encode(head);
      pre.insert(pre.end(), h.begin(), h.end());
      bool ok = true;
      for (const auto& q : seqs)
        ok = ok && q.size() > pre.size() &&
             std::equal(pre.begin(), pre.end(), q.begin()) &&
             engine_->Boundary(q) == pre.size();
      if (ok)
        shared = pre.size();
    }
    std::vector<PairScore> res;
    std::string err;
    Status st;
    const auto t_scored = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> lock(
          device_mutex_);  // one request on the device at a time
      engine_->ResetProfile();
      st = engine_->Score(seqs, is_cancelled, &res, &err, shared);
      if (profile_ && st == Status::kOk) {
        for (const auto& kv : engine_->Profile())
          std::fprintf(stderr, "[qwen3-reranker] %-14s %9.2f ms\n",
                       kv.first.c_str(), kv.second);
        const auto t_done = std::chrono::steady_clock::now();
        std::fprintf(
            stderr, "[qwen3-reranker] %-14s %9.2f ms\n", "host_prompt",
            std::chrono::duration<double, std::milli>(t_scored - t_begin)
                .count());
        std::fprintf(
            stderr, "[qwen3-reranker] %-14s %9.2f ms\n", "score_wall",
            std::chrono::duration<double, std::milli>(t_done - t_scored)
                .count());
      }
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
    if (!dump_path_.empty())
      DumpMargins(res);
    return RerankStatus::kOk;
  }

  std::string ModelId() const override { return "qwen3-reranker-0.6b"; }

  bool device_lost() const noexcept override { return lost_.load(); }

private:
  // Called without the device lock held; its own mutex keeps the blocks of
  // concurrent requests apart.
  void DumpMargins(const std::vector<PairScore>& res) {
    std::lock_guard<std::mutex> lock(dump_mutex_);
    std::FILE* f = std::fopen(dump_path_.c_str(), "a");
    if (f == nullptr)
      return;
    for (const auto& r : res) {
      std::uint32_t bits;
      std::memcpy(&bits, &r.margin, 4);
      std::fprintf(f, "%.9g 0x%08x\n", r.margin, bits);
    }
    std::fprintf(f, "--\n");
    std::fclose(f);
  }

  std::unique_ptr<Engine> engine_;
  std::unique_ptr<PromptBuilder> prompt_;
  std::mutex device_mutex_;
  std::mutex dump_mutex_;
  std::atomic<bool> lost_{false};
  std::string dump_path_;
  bool profile_{false};
  bool use_prefix_{EnvInt("QWEN3_RERANKER_NO_PREFIX", 0) == 0};
  // The contract (RerankRequestOptions): truncate{false} returns kInputTooLong
  // for a pair over 8,192 tokens, and truncate{true} cuts the document tail
  // like the model card's snippet. QWEN3_RERANKER_TRUNCATE=1 makes cutting the
  // default for requests that do not ask for it.
  bool truncate_by_default_{EnvInt("QWEN3_RERANKER_TRUNCATE", 0) != 0};
};

}  // namespace

std::unique_ptr<gufo::ext::RerankRunner> CreateRunner(
    const gufo::ext::RerankRunnerOptions& options, std::string* error) {
  EngineOptions eo;
  eo.max_batch_tokens =
      EnvInt("QWEN3_RERANKER_BATCH_TOKENS", eo.max_batch_tokens);
  eo.last_layer_trim = EnvInt("QWEN3_RERANKER_NO_TRIM", 0) == 0;
  eo.profile = EnvInt("QWEN3_RERANKER_PROFILE", 0) != 0;
  eo.canonical_tiling = EnvInt("QWEN3_RERANKER_NO_CANON", 0) == 0;
  auto engine = Engine::Create(options.model_root, eo, error);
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
