// Planned decoding on real weights, as a TP=2 runner runs it: a greedy MTP
// step given PlanDecode's draft count, and a batch given PlanBatch's shared
// plan, must commit the same tokens step by step as the unplanned calls from
// the same state; the runner's DecodeBatchPlanned refuses anything but one
// plan or one per member. Reads QWEN38_FLASH_NEXT_MODEL and
// QWEN38_FLASH_NEXT_MTP_MODEL, or --model/--mtp-model; skips without them.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/ext/text_tp.hpp"
#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/runner.hpp"
#include "src/models/qwen38_flash_next/tests/flash_next_options.hpp"
#include "tests/support/model_path.hpp"

namespace qfn = gufo::models::qwen4exp;
namespace sampling = gufo::sampling;

namespace {

constexpr std::uint32_t kContext = 1024;
constexpr std::size_t kTokens = 16;
constexpr std::uint32_t kMembers = 2;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

sampling::SamplerState Greedy() {
  sampling::SamplingConfig config;
  config.temperature = 0;
  config.seed = 31;
  return sampling::SamplerState(config);
}

std::unique_ptr<qfn::Session> Prefilled(
    qfn::Model& model, const std::vector<std::int32_t>& prompt) {
  std::string error;
  auto session = model.CreateSession(gufo::core::SessionMode::kSpeculative,
                                     kContext, &error);
  Require(session != nullptr, error);
  Require(session->Sync(prompt, &error), error);
  return session;
}

/// (a) One session decoding with PlanDecode's draft count against one
/// deciding for itself; each pair of steps starts from the same history.
void CheckPlannedStep(qfn::Model& model,
                      const std::vector<std::int32_t>& prompt) {
  auto planned = Prefilled(model, prompt);
  auto unplanned = Prefilled(model, prompt);
  auto planned_sampler = Greedy();
  auto unplanned_sampler = Greedy();
  std::size_t decoded = 0, widest = 0;
  std::vector<std::int32_t> committed;
  for (std::size_t step = 0; decoded < kTokens; ++step) {
    const std::size_t budget = kTokens - decoded;
    const auto plan = planned->PlanDecode(budget, planned_sampler);
    Require(plan == unplanned->PlanDecode(budget, unplanned_sampler),
            "identical sessions plan alike");
    std::string error;
    qfn::Session::DecodeResult own, given;
    Require(unplanned->DecodeStep(budget, unplanned_sampler, &own, &error),
            error);
    Require(planned->DecodeStep(budget, planned_sampler, &given, &error, true,
                                1, plan),
            error);
    Require(own.tokens == given.tokens && own.stop == given.stop,
            "planned step " + std::to_string(step) +
                " commits other tokens than the unplanned step");
    decoded += own.tokens.size();
    widest = std::max(widest, own.tokens.size());
    committed.insert(committed.end(), own.tokens.begin(), own.tokens.end());
    if (own.stop || own.tokens.empty())
      break;
  }
  // A given plan must be the one that runs: with no drafts, each step
  // commits one token, the same greedy tokens, where the session's own
  // choice committed several.
  Require(widest > 1, "the unplanned steps never committed a draft");
  auto forced = Prefilled(model, prompt);
  auto forced_sampler = Greedy();
  for (std::size_t i = 0; i < committed.size(); ++i) {
    std::string error;
    qfn::Session::DecodeResult step;
    Require(forced->DecodeStep(committed.size() - i, forced_sampler, &step,
                               &error, true, 1, 0U),
            error);
    Require(step.tokens.size() == 1 && step.tokens[0] == committed[i],
            "a step planned without drafts committed " +
                std::to_string(step.tokens.size()) + " tokens at " +
                std::to_string(i));
  }
  std::cout << "planned_step,PASS," << decoded << " tokens, widest " << widest
            << "\n";
}

/// (b) A batch run with PlanBatch's shared plan against the same batch run
/// with DecodeBatch, member by member.
void CheckPlannedBatch(qfn::Model& model,
                       const std::vector<std::int32_t>& prompt) {
  std::vector<std::unique_ptr<qfn::Session>> planned, unplanned;
  std::vector<sampling::SamplerState> planned_samplers, unplanned_samplers;
  for (std::size_t s = 0; s < kMembers; ++s) {
    // Members differ in length, so their rows are not interchangeable.
    const std::vector<std::int32_t> tokens(
        prompt.begin(), prompt.end() - static_cast<std::ptrdiff_t>(s));
    planned.push_back(Prefilled(model, tokens));
    unplanned.push_back(Prefilled(model, tokens));
    planned_samplers.push_back(Greedy());
    unplanned_samplers.push_back(Greedy());
  }
  std::vector<std::size_t> decoded(kMembers, 0);
  std::vector<bool> stopped(kMembers, false);
  for (std::size_t round = 0; round < kTokens; ++round) {
    std::vector<qfn::Session::DecodeResult> own(kMembers), given(kMembers);
    std::vector<qfn::Session::DecodeRequest> own_requests, given_requests;
    std::vector<std::size_t> members;
    for (std::size_t s = 0; s < kMembers; ++s) {
      if (stopped[s] || decoded[s] >= kTokens)
        continue;
      own_requests.push_back({.session = unplanned[s].get(),
                              .max_tokens = kTokens - decoded[s],
                              .sampler = &unplanned_samplers[s],
                              .result = &own[s]});
      given_requests.push_back({.session = planned[s].get(),
                                .max_tokens = kTokens - decoded[s],
                                .sampler = &planned_samplers[s],
                                .result = &given[s]});
      members.push_back(s);
    }
    if (members.empty())
      break;
    const auto plan = qfn::Session::PlanBatch(given_requests);
    Require(plan == qfn::Session::PlanBatch(own_requests),
            "identical batches plan alike");
    std::string error;
    Require(qfn::Session::DecodeBatch(own_requests, &error), error);
    Require(qfn::Session::DecodeBatchPlanned(given_requests, plan, &error),
            error);
    for (const auto s : members) {
      Require(own[s].tokens == given[s].tokens && own[s].stop == given[s].stop,
              "planned batch member " + std::to_string(s) + " round " +
                  std::to_string(round) +
                  " commits other tokens than DecodeBatch");
      decoded[s] += own[s].tokens.size();
      stopped[s] = own[s].stop || own[s].tokens.empty();
    }
  }
  // A shared plan without drafts commits one token per member and round.
  std::vector<std::unique_ptr<qfn::Session>> forced;
  std::vector<sampling::SamplerState> forced_samplers;
  for (std::size_t s = 0; s < kMembers; ++s) {
    const std::vector<std::int32_t> tokens(
        prompt.begin(), prompt.end() - static_cast<std::ptrdiff_t>(s));
    forced.push_back(Prefilled(model, tokens));
    forced_samplers.push_back(Greedy());
  }
  for (std::size_t round = 0; round < 4; ++round) {
    std::vector<qfn::Session::DecodeResult> results(kMembers);
    std::vector<qfn::Session::DecodeRequest> requests;
    for (std::size_t s = 0; s < kMembers; ++s)
      requests.push_back({.session = forced[s].get(),
                          .max_tokens = kTokens,
                          .sampler = &forced_samplers[s],
                          .result = &results[s]});
    std::string error;
    Require(qfn::Session::DecodeBatchPlanned(requests, 0U, &error), error);
    for (std::size_t s = 0; s < kMembers; ++s)
      Require(results[s].tokens.size() == 1,
              "a batch planned without drafts committed " +
                  std::to_string(results[s].tokens.size()) +
                  " tokens for member " + std::to_string(s));
  }
  std::cout << "planned_batch,PASS\n";
}

/// The runner's argument check: exactly one of a shared plan and member
/// plans, and one member plan per decode.
void CheckBatchPlanArguments(const std::shared_ptr<qfn::Model>& model) {
  gufo::ext::TextSpeculativeConfig speculative;
  speculative.backend = gufo::ext::TextSpeculativeBackend::kMtp;
  const auto runner =
      qfn::CreateQwen4expTextRunner(model, kContext, speculative);
  const auto* tp =
      dynamic_cast<const gufo::ext::experimental::TpTextRunner*>(runner.get());
  Require(tp != nullptr, "the runner offers the TP plans");
  const std::uint32_t one = 1;
  const auto refused = [&](std::optional<std::uint32_t> plan,
                           std::span<const std::uint32_t> members) {
    try {
      (void)tp->DecodeBatchPlanned({}, plan, members);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  Require(refused(std::nullopt, {}), "a batch without a plan is refused");
  Require(refused(1U, {&one, 1}), "a batch with both plans is refused");
  Require(refused(std::nullopt, {&one, 1}),
          "member plans that do not match the decodes are refused");
  Require(!refused(1U, {}), "a batch with one shared plan is accepted");
  std::cout << "batch_plan_arguments,PASS\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string first, mtp;
  if (argc == 5 && std::string_view(argv[1]) == "--model" &&
      std::string_view(argv[3]) == "--mtp-model") {
    first = argv[2];
    mtp = argv[4];
  } else if (argc == 1) {
    const std::string model_path =
        gufo::testing::ModelPath(
            "flash-next-q4/UD-Q4_K_XL/"
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
            "QWEN38_FLASH_NEXT_MODEL")
            .string();
    const char* model = model_path.empty() ? nullptr : model_path.c_str();
    const std::string head_path =
        gufo::testing::ModelPath(
            "flash-next-q4/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
            "QWEN38_FLASH_NEXT_MTP_MODEL")
            .string();
    const char* head = head_path.empty() ? nullptr : head_path.c_str();
    if (!model || !*model || !head || !*head) {
      std::cerr << "QWEN38_FLASH_NEXT_MODEL and QWEN38_FLASH_NEXT_MTP_MODEL "
                   "are not set; skipping\n";
      return 77;
    }
    first = model;
    mtp = head;
  } else {
    std::cerr << "Usage: planned_decode_test [--model FIRST.gguf "
                 "--mtp-model MTP.gguf]\n";
    return 2;
  }
  try {
    std::string error;
    auto model = qfn::Model::Load(
        first,
        qwen38_flash_next_test::FlashNext({.max_context = kContext,
                                           .mtp_model_path = mtp,
                                           .max_draft_tokens = 7,
                                           .decode_concurrency = kMembers}),
        &error);
    Require(model != nullptr, error);
    const auto prompt = model->Tokenize(
        "Count from one to twenty in words, separated by commas: one, two,");
    Require(prompt.size() > kMembers, "prompt too short");
    CheckBatchPlanArguments(model);
    CheckPlannedStep(*model, prompt);
    CheckPlannedBatch(*model, prompt);
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << "planned_decode_test: " << failure.what() << '\n';
    return 1;
  }
}
