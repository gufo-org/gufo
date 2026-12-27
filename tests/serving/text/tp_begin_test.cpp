// What rank 1 of a TP=2 pair is told about each request of rank 0's clients:
// its token limit, cache use, end of text, client, sampling and reasoning
// budget. Rank 1 makes the calls rank 0 names, so a wrong setting shows in no
// reply. This suite therefore plays rank 1 with the executor of a real one,
// and keeps the commands it receives.

#include "src/platform/crypto/sha256.hpp"
#include "src/serving/text/tp_serve.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/text/text_reply_test_support.hpp"
#include "tests/serving/text/tp_executor_test_support.hpp"
#include "tests/support/doctest.hpp"
#include "tests/support/text/inference_backend.hpp"

namespace {

using gufo::server::InferenceBackend;
using gufo::server::TpServePair;

/// Rank 0 serves; rank 1 keeps the requests it was told about.
class ObservedPair {
public:
  explicit ObservedPair(const ToyOptions& options) {
    const auto pair = std::make_shared<TpServePair>();
    pair->link = LinkOptions();
    auto link = LinkOptions();
    std::array<std::string, 2> errors;
    const auto listener = gufo::server::TpBind(link, &errors[0]);
    REQUIRE_MESSAGE(listener != gufo::net::kInvalidSocket, errors[0]);
    link.port = gufo::net::LocalPort(listener);
    auto connected = std::async(std::launch::async, [&] {
      return TpControlChannel::Connect(link, &errors[1]);
    });
    pair->control = TpControlChannel::Accept(listener, link, &errors[0]);
    control_ = connected.get();
    REQUIRE_MESSAGE((pair->control && control_), (errors[0] + errors[1]));
    std::shared_ptr<TpBulkSocket> bulk;
    REQUIRE_MESSAGE(TpBulkSocket::Pair(&pair->bulk, &bulk, &errors[0]),
                    errors[0]);
    worker_ = std::thread([this, options, bulk] { Work(options, bulk); });
    backend_->set_tp_pair(pair);
    const bool served =
        backend_->load(std::make_shared<ToyRunner>(options), &errors[0], 1, {});
    REQUIRE_MESSAGE(served, errors[0]);
    backend_->set_model_ids({"scripted"});
    http_ = std::make_unique<RunningServer>(gufo::server::HttpServerOptions{},
                                            false, "127.0.0.1", backend_);
  }
  ~ObservedPair() {
    backend_->end_tp_pair();
    control_->Interrupt();
    worker_.join();
  }
  ObservedPair(const ObservedPair&) = delete;
  ObservedPair& operator=(const ObservedPair&) = delete;

  /// What rank 1 was told about the request `body`.
  TpControlCommand Told(std::string_view path, const std::string& body) {
    const auto reply = ParseReply(http_->Post(path, body));
    CAPTURE(reply.body);
    REQUIRE(reply.status == 200);
    const std::lock_guard lock(mutex_);
    REQUIRE(begun_.size() == 1);
    auto begin = std::move(begun_.front());
    begun_.clear();
    return begin;
  }

private:
  void Work(const ToyOptions& options,
            const std::shared_ptr<TpBulkSocket>& bulk) {
    const auto runner = std::make_shared<ToyRunner>(options);
    const auto descriptor = runner->Descriptor();
    // As the backend of rank 1 describes itself: no provider, then the files.
    gufo::crypto::Sha256Hasher identity;
    const std::string files = "\n" + runner->TpModelIdentity() + "\n";
    identity.Update(
        {reinterpret_cast<const std::uint8_t*>(files.data()), files.size()});
    std::string error;
    if (!control_->Handshake(
            {.rank = 1,
             .world_size = 2,
             .max_context = descriptor.max_context,
             .max_draft_tokens = 0,
             .prefill_chunk_tokens =
                 static_cast<std::uint32_t>(descriptor.scheduling.pass_tokens),
             .model_identity = identity.Finish()},
            &error))
      return;
    TpExecutor executor(runner, 1, bulk, {}, {}, std::nullopt,
                        /*peer_budget=*/true);
    const auto respond = [this](const TpControlResponse& response,
                                std::string* problem) {
      return control_->SendResponse(response, problem);
    };
    for (TpControlCommand command;
         control_->ReceiveCommand(&command, &error) &&
         command.kind != TpControlCommandKind::kGoodbye;
         command = {}) {
      if (command.kind == TpControlCommandKind::kSingle) {
        const std::lock_guard lock(mutex_);
        begun_.push_back(command);
      }
      if (!executor.Execute(command, respond, &error))
        return;
    }
  }

  std::shared_ptr<InferenceBackend> backend_ =
      std::make_shared<InferenceBackend>();
  std::shared_ptr<TpControlChannel> control_;
  std::thread worker_;
  std::unique_ptr<RunningServer> http_;
  std::mutex mutex_;
  std::vector<TpControlCommand> begun_;
};

ToyOptions Cached() {
  ToyOptions options;
  options.byte_tokens = true;
  options.cache = true;
  return options;
}

constexpr std::string_view kPrompt = "hello";
/// The toy model's context without the prompt.
constexpr std::uint32_t kRoom = 256 - kPrompt.size();

TEST_CASE("Rank1IsToldTheTokenLimit") {
  ObservedPair pair(Cached());
  for (const auto& route : kTextRoutes) {
    CAPTURE(route.path);
    for (const bool stream : {false, true}) {
      const auto told = [&](std::size_t limit) {
        return pair.Told(route.path, TextBody(route, kPrompt, limit, stream))
            .max_tokens;
      };
      CHECK(told(1) == 1);
      CHECK(told(3) == 3);
      CHECK(told(kRoom) == kRoom);
      // Both ranks end where the context does.
      CHECK(told(kRoom + 1) == kRoom);
      CHECK(told(100000) == kRoom);
    }
  }
  CHECK(pair.Told("/v1/completions", R"({"prompt":"hello"})").max_tokens ==
        kRoom);
}

TEST_CASE("Rank1IsToldTheCacheUse") {
  const auto& chat = kTextRoutes[0];
  const auto& completions = kTextRoutes[1];
  {
    ObservedPair pair(Cached());
    for (const auto* route : {&chat, &completions}) {
      CAPTURE(route->path);
      const auto told = [&](std::string_view extra) {
        return pair
            .Told(route->path, TextBody(*route, kPrompt, 2, false, extra))
            .cache_prompt;
      };
      CHECK(told(""));
      CHECK(told(R"(,"cache_prompt":true)"));
      CHECK(!told(R"(,"cache_prompt":false)"));
    }
  }
  // A model that reuses no prefix has none on rank 1 either.
  auto options = Cached();
  options.cache = false;
  ObservedPair pair(options);
  CHECK(!pair.Told(chat.path, TextBody(chat, kPrompt, 2)).cache_prompt);
}

TEST_CASE("Rank1IsToldWhetherTheTextEnds") {
  ObservedPair pair(Cached());
  for (const auto& route : kTextRoutes)
    CHECK(pair.Told(route.path, TextBody(route, kPrompt, 2)).stop_at_eos);
  const auto& completions = kTextRoutes[1];
  const auto told = [&](std::string_view extra) {
    return pair
        .Told(completions.path, TextBody(completions, kPrompt, 2, false, extra))
        .stop_at_eos;
  };
  CHECK(!told(R"(,"ignore_eos":true)"));
  CHECK(told(R"(,"ignore_eos":false)"));
}

TEST_CASE("Rank1IsToldThePromptClientAndSampling") {
  ObservedPair pair(Cached());
  for (const auto& route : kTextRoutes) {
    CAPTURE(route.path);
    const auto begin =
        pair.Told(route.path, TextBody(route, kPrompt, 2, false,
                                       R"(,"temperature":0.5,"top_p":0.25)"));
    CHECK(begin.prompt_tokens == std::vector<std::int32_t>{'h' % 32, 'e' % 32,
                                                           'l' % 32, 'l' % 32,
                                                           'o' % 32});
    CHECK(begin.client_id == "127.0.0.1");
    CHECK(begin.sampling.temperature == 0.5F);
    CHECK(begin.sampling.top_p == 0.25F);
    CHECK(!begin.constrained);
    CHECK(!begin.constraint_source.has_value());
    CHECK(!begin.reasoning_budget.has_value());
    CHECK(begin.prompt_context.empty());
  }
}

TEST_CASE("Rank1IsToldTheReasoningBudget") {
  auto options = Cached();
  options.reasons = true;
  ObservedPair pair(options);
  const auto& chat = kTextRoutes[0];
  const auto begin = pair.Told(
      chat.path,
      TextBody(chat, kPrompt, 5, false, R"(,"thinking_budget_tokens":2)"));
  CHECK(begin.reasoning_budget == 2);
  CHECK(begin.reasoning_initial == gufo::ext::InitialOutputState::kReasoning);
}

}  // namespace
