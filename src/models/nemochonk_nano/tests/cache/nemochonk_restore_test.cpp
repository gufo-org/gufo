// GPU test of a whole restored prompt through the runner, without a server.
//
//   nemochonk_nano_restore_test --model GGUF --mtp MTP_GGUF
//
// Drafts come from the session's token history when its last tokens occurred
// before, and a sampled reply depends on its drafts. A checkpoint of a prompt
// that repeats itself is restored into a session that last held another
// prompt: a shorter one, one of the same length and a longer one. Every reply
// must take the steps of the session that ran the prompt itself: the same
// tokens, drafts and accepted drafts, sampled and greedy.
#include <algorithm>
#include <cstdio>
#include <exception>
#include <gufo/ext/text.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_runner.hpp"

namespace {

namespace cache = gufo::cache;
namespace ext = gufo::ext;
using Token = ext::TextRunnerToken;

constexpr std::uint32_t kContext = 4096;
constexpr std::size_t kPromptTokens = 600;
constexpr std::size_t kReplyTokens = 64;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void Wait(cache::Completion completion) {
  Require(completion.Wait() == cache::TransferResult::kSucceeded,
          "transfer failed");
}

struct NullGuard final : cache::MutationGuard {
  void BeforeOverwrite(cache::ComponentId, cache::Rows, cache::Rows) override {}
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
};

struct Checkpoint {
  std::vector<cache::ComponentPosition> positions;
  std::vector<std::vector<std::byte>> bytes;
};

Checkpoint Capture(cache::Adapter& adapter, cache::Slot& slot,
                   gufo::hip::TransferPool& pool) {
  Checkpoint checkpoint{adapter.Positions(slot), {}};
  for (std::size_t i = 0; i < adapter.Components().size(); ++i) {
    const auto& d = adapter.Components()[i];
    const auto rows = checkpoint.positions[i].valid_rows;
    auto& bytes = checkpoint.bytes.emplace_back(d.row_bytes ? rows * d.row_bytes
                                                            : d.state_bytes);
    auto stream = pool.TryAcquire();
    Require(bool(stream), "transfer pool did not recycle");
    Wait(d.row_bytes ? adapter.CopyRowsOut(slot, d.id, 0, rows, bytes, *stream)
                     : adapter.CapturePrivate(slot, d.id, bytes, *stream));
  }
  return checkpoint;
}

void Restore(cache::Adapter& adapter, cache::Slot& slot,
             const Checkpoint& checkpoint, gufo::hip::TransferPool& pool) {
  adapter.BeginRestore(slot, checkpoint.positions);
  for (std::size_t i = 0; i < checkpoint.bytes.size(); ++i) {
    const auto& d = adapter.Components()[i];
    auto stream = pool.TryAcquire();
    Require(bool(stream), "transfer pool did not recycle");
    Wait(d.row_bytes
             ? adapter.CopyRowsIn(slot, d.id, 0,
                                  checkpoint.positions[i].valid_rows,
                                  checkpoint.bytes[i], *stream)
             : adapter.LoadPrivate(slot, d.id, checkpoint.bytes[i], *stream));
  }
  Require(adapter.Validate(slot, checkpoint.positions), "restore rejected");
}

struct Reply {
  std::vector<Token> tokens;
  /// Each step's drafts and accepted drafts.
  std::vector<std::pair<std::size_t, std::size_t>> steps;
  bool operator==(const Reply&) const = default;
  [[nodiscard]] std::string Summary() const {
    std::size_t drafts = 0, accepted = 0;
    for (const auto& [d, a] : steps) {
      drafts += d;
      accepted += a;
    }
    return std::to_string(tokens.size()) + " tokens in " +
           std::to_string(steps.size()) + " steps, " +
           std::to_string(accepted) + " of " + std::to_string(drafts) +
           " drafts accepted";
  }
};

Reply Generate(const ext::TextModelRunner& runner, ext::TextRunnerState& state,
               float temperature) {
  gufo::sampling::SamplingConfig config;
  config.temperature = temperature;
  config.top_k = 20;
  config.top_p = 0.95F;
  config.seed = 1234;
  gufo::sampling::SamplerState sampler(config);
  Reply reply;
  while (reply.tokens.size() < kReplyTokens) {
    const auto step =
        runner.DecodeStep(state, kReplyTokens - reply.tokens.size(), sampler);
    for (const auto& selection : step.selections)
      reply.tokens.push_back(selection.token);
    reply.steps.emplace_back(step.draft_tokens, step.draft_accepted_tokens);
    if (step.stop || step.selections.empty())
      break;
  }
  return reply;
}

void Prefill(const ext::TextModelRunner& runner, ext::TextRunnerState& state,
             std::span<const Token> prompt) {
  std::size_t at = 0;
  while (at < prompt.size()) {
    const auto step = runner.Prefill(state, prompt, at, prompt.size() - at);
    Require(step.consumed_tokens != 0 && !step.interrupted, "prefill stopped");
    at += step.consumed_tokens;
  }
}

/// The first `count` tokens of `passage` over and over.
std::vector<Token> Repeated(const ext::TextModelRunner& runner,
                            std::string_view passage, std::size_t count) {
  std::string text;
  while (text.size() < count * 8)
    text += passage;
  auto tokens = runner.Tokenize(text);
  Require(tokens.size() >= count, "the passage is too short");
  tokens.resize(count);
  return tokens;
}

int Run(const std::string& model, const std::string& mtp) {
  ext::TextRunnerOptions options;
  options.model_path = model;
  options.max_context = kContext;
  options.speculative.backend = ext::TextSpeculativeBackend::kMtp;
  options.speculative.draft_model_path = mtp;
  std::string error;
  const auto runner =
      gufo::models::nemochonk::CreateNemoChonkTextRunner(options, &error);
  Require(runner != nullptr, error);

  constexpr auto kUnlimited = std::numeric_limits<std::size_t>::max() / 4;
  cache::ResourceLedger ledger(
      {kUnlimited, kUnlimited, kUnlimited, kUnlimited});
  const auto resources = runner->CreateComponentCacheResources(ledger, 0);
  auto& adapter = *resources->adapter;
  gufo::hip::TransferPool pool(4);
  NullGuard guard;
  const auto slot = adapter.CreateSlot(guard);
  const auto state = runner->BindComponentState(adapter, *slot);

  const auto prompt = Repeated(
      *runner,
      "The keeper of the north lighthouse wrote down the wind, the tide and "
      "every ship that passed, then trimmed the lamp and climbed back up. ",
      kPromptTokens);
  Prefill(*runner, *state, prompt);
  const auto checkpoint = Capture(adapter, *slot, pool);

  int failures = 0;
  for (const float temperature : {0.8F, 0.0F}) {
    const auto name = temperature > 0.0F ? "sampled" : "greedy";
    Require(adapter.Invalidate(*slot), "reset failed");
    Prefill(*runner, *state, prompt);
    const auto expected = Generate(*runner, *state, temperature);
    std::printf("%s: %s\n", name, expected.Summary().c_str());
    for (const std::size_t other :
         {kPromptTokens / 2, kPromptTokens, kPromptTokens + 200}) {
      Require(adapter.Invalidate(*slot), "reset failed");
      Prefill(*runner, *state,
              Repeated(*runner,
                       "Add two cups of flour, a pinch of salt and one egg; "
                       "knead for ten minutes and let the dough rest. ",
                       other));
      Restore(adapter, *slot, checkpoint, pool);
      runner->ReconcileComponentState(*state, prompt.size());
      runner->PreparePrefixReuse(*state, prompt);
      const auto reply = Generate(*runner, *state, temperature);
      const bool same = reply == expected;
      failures += same ? 0 : 1;
      std::printf("%s after another prompt of %zu tokens: %s: %s\n", name,
                  other, reply.Summary().c_str(),
                  same                              ? "PASS"
                  : reply.tokens == expected.tokens ? "FAIL, other drafts"
                                                    : "FAIL, other tokens");
    }
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, mtp;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string_view name = argv[i];
    if (name == "--model")
      model = argv[i + 1];
    else if (name == "--mtp")
      mtp = argv[i + 1];
  }
  if (model.empty() || mtp.empty()) {
    std::fprintf(stderr, "usage: %s --model GGUF --mtp MTP_GGUF\n", argv[0]);
    return 2;
  }
  try {
    return Run(model, mtp);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
  }
}
