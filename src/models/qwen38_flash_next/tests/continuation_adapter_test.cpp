#include "src/families/qwen/qwen4exp_engine/continuation_adapter.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/dflash2.hpp"
#include "src/families/qwen/text/chat_template.hpp"
#include "src/models/qwen38_flash_next/tests/flash_next_options.hpp"
#include "src/models/qwen38_flash_next/tests/mtp_replay.hpp"
#include "src/models/qwen38_flash_next/tests/split_plan.hpp"
#include "src/runtime/cache/slot.hpp"
#include "src/runtime/constraint/json_constraint.hpp"
#include "tests/support/model_path.hpp"

namespace qfn = gufo::models::qwen4exp;
namespace cache = gufo::cache;
namespace sampling = gufo::sampling;
void FailNextResetSubmission();
void FailNextTransferWait();
void LimitReportedDeviceFree(std::size_t bytes);
hipStream_t LastCaptureStream();
namespace {
void Require(bool ok, const std::string& message) {
  if (!ok)
    throw std::runtime_error(message);
}
template<class F>
void Reject(F&& call) {
  bool rejected = false;
  try {
    call();
  } catch (const std::exception&) {
    rejected = true;
  }
  Require(rejected, "invalid adapter operation was accepted");
}
constexpr std::uint32_t kYarnContext = 5120;
// The mean over the steps on the repeated-text prompt: 0.18 after a restore,
// 0.24 between two splits of the prompt, 0 for a byte-exact restore.
constexpr double kYarnLogitBound = 0.5;
// Rows a drafterless pass verifies (kGrammarVerifyRows).
constexpr std::size_t kGrammarSpan = 8;
struct IncompatibleStream final : cache::Stream {
  cache::TransferResult Synchronize() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};
struct Finished final : cache::CompletionSignal {
  bool Ready() const noexcept override { return true; }
  cache::TransferResult Wait() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};
struct Checkpoint {
  std::vector<cache::ComponentPosition> positions;
  std::vector<std::vector<std::byte>> bytes;
};
void Wait(cache::Completion done) {
  Require(done.Wait() == cache::TransferResult::kSucceeded, "transfer failed");
}
Checkpoint Capture(qfn::ContinuationAdapter& adapter, cache::Slot& slot,
                   gufo::hip::TransferPool& streams, bool registered = false) {
  Checkpoint result{adapter.Positions(slot), {}};
  constexpr std::size_t piece = (1 << 20) + 13;
  for (const auto& component : adapter.Components()) {
    const auto rows = result.positions[component.id.value - 1].valid_rows;
    auto& bytes = result.bytes.emplace_back(component.row_bytes
                                                ? rows * component.row_bytes
                                                : component.state_bytes);
    void* mapped{};
    if (registered && !bytes.empty())
      Require(hipHostMalloc(&mapped, bytes.size(), hipHostMallocDefault) ==
                  hipSuccess,
              "registered capture allocation failed");
    const std::unique_ptr<void, decltype(&hipHostFree)> mapping(mapped,
                                                                hipHostFree);
    const auto buffer =
        mapped ? std::span(static_cast<std::byte*>(mapped), bytes.size())
               : std::span(bytes);
    if (component.row_bytes) {
      for (cache::Rows first = 0; first < rows;) {
        const auto end = std::min(rows, first + 97);
        auto stream = streams.TryAcquire();
        Require(bool(stream), "stream exhausted");
        Wait(adapter.CopyRowsOut(
            slot, component.id, first, end,
            buffer.subspan(first * component.row_bytes,
                           (end - first) * component.row_bytes),
            *stream));
        first = end;
      }
    } else {
      for (std::size_t offset = 0; offset < bytes.size();) {
        const auto count = std::min(piece, bytes.size() - offset);
        auto stream = streams.TryAcquire();
        Require(bool(stream), "stream exhausted");
        Wait(adapter.CapturePrivatePiece(slot, component.id, offset,
                                         buffer.subspan(offset, count),
                                         *stream));
        offset += count;
      }
    }
    if (mapped)
      std::memcpy(bytes.data(), mapped, bytes.size());
  }
  return result;
}
void Load(qfn::ContinuationAdapter& adapter, cache::Slot& slot,
          const Checkpoint& checkpoint, gufo::hip::TransferPool& streams,
          bool omit_last = false,
          const std::vector<cache::RowPin>* native_rows = nullptr) {
  adapter.BeginRestore(slot, checkpoint.positions);
  Require(!slot.IsValid(), "BeginRestore exposed executable state");
  Reject([&] { (void)adapter.GetSession(slot); });
  // Reverse component and piece order: metadata arrives after the device
  // regions, and the first piece of each tensor arrives last.
  constexpr std::size_t piece = (1 << 20) + 13;
  std::vector<cache::Completion> pending;
  auto settle = [&] {
    for (auto& completion : pending)
      Wait(std::move(completion));
    pending.clear();
  };
  auto acquire = [&] {
    auto stream = streams.TryAcquire();
    if (!stream) {
      settle();
      stream = streams.TryAcquire();
    }
    Require(bool(stream), "stream exhausted");
    return stream;
  };
  for (std::size_t i = adapter.Components().size(); i-- > 0;) {
    const auto& component = adapter.Components()[i];
    const auto bytes = native_rows && !(*native_rows)[i].Bytes().empty()
                           ? (*native_rows)[i].Bytes()
                           : std::span<const std::byte>(checkpoint.bytes[i]);
    if (component.row_bytes) {
      const auto rows = checkpoint.positions[i].valid_rows;
      for (cache::Rows end = rows; end;) {
        const auto first = end > 97 ? end - 97 : 0;
        auto stream = acquire();
        pending.push_back(adapter.CopyRowsIn(
            slot, component.id, first, end,
            std::span(bytes).subspan(first * component.row_bytes,
                                     (end - first) * component.row_bytes),
            *stream));
        end = first;
      }
    } else {
      for (std::size_t end = bytes.size(); end;) {
        const auto first = end > piece ? end - piece : 0;
        auto stream = acquire();
        auto count = end - first;
        if (omit_last && component.id.value == 2 && !first)
          --count;
        pending.push_back(adapter.LoadPrivatePiece(
            slot, component.id, first, std::span(bytes).subspan(first, count),
            *stream));
        end = first;
      }
    }
  }
  settle();
}
struct Guard final : cache::MutationGuard {
  qfn::ContinuationAdapter* adapter{};
  cache::Slot* slot{};
  gufo::hip::TransferPool* streams{};
  const Checkpoint* borrowed{};
  std::vector<std::vector<std::byte>> preserved;
  std::vector<bool> detached;
  std::size_t overwrites{}, releases{}, resets{};
  bool release_failed{false};
  void Borrow(const Checkpoint& checkpoint) {
    borrowed = &checkpoint;
    preserved.resize(checkpoint.bytes.size());
    detached.assign(checkpoint.bytes.size(), false);
  }
  void BeforeOverwrite(cache::ComponentId id, cache::Rows first,
                       cache::Rows end) override {
    ++overwrites;
    if (!borrowed || detached[id.value - 1] || !end ||
        first >= borrowed->positions[id.value - 1].valid_rows)
      return;
    const auto& component = adapter->Components()[id.value - 1];
    if (!component.row_bytes)
      return;
    const auto rows = borrowed->positions[id.value - 1].valid_rows;
    auto& bytes = preserved[id.value - 1];
    bytes.resize(rows * component.row_bytes);
    auto stream = streams->TryAcquire();
    Require(bool(stream), "guard stream exhausted");
    Wait(adapter->CopyRowsOut(*slot, id, 0, rows, bytes, *stream));
    Require(bytes == borrowed->bytes[id.value - 1],
            "borrowed rows overwritten before preservation");
    detached[id.value - 1] = true;
  }
  void BeforeRelease(cache::ComponentId id, cache::Rows first,
                     cache::Rows end) noexcept override {
    ++releases;
    try {
      BeforeOverwrite(id, first, end);
    } catch (...) {
      release_failed = true;
    }
  }
  void AfterReset() noexcept override { ++resets; }
};
std::vector<std::int32_t> Decode(qfn::Session& session, std::size_t count,
                                 bool sampled = false) {
  const auto history = session.Tokens();
  std::vector<sampling::TokenId> initial(history.begin(), history.end());
  sampling::SamplerState sampler({.temperature = sampled ? 0.8F : 0.0F,
                                  .top_k = 20,
                                  .top_p = 0.95F,
                                  .seed = 73},
                                 initial);
  std::vector<std::int32_t> tokens;
  std::string error;
  while (tokens.size() < count) {
    qfn::Session::DecodeResult result;
    Require(session.DecodeStep(count - tokens.size(), sampler, &result, &error,
                               false),
            error);
    tokens.insert(tokens.end(), result.tokens.begin(), result.tokens.end());
  }
  return tokens;
}
void SameLogits(const qfn::Session& a, const qfn::Session& b) {
  Require(a.Logits().size() == b.Logits().size() &&
              std::memcmp(a.Logits().data(), b.Logits().data(),
                          a.Logits().size_bytes()) == 0,
          "restored next-step logits differ");
}
// Cached keys keep the native rotation at every session factor. Rows captured
// before and after the session moves past the native length must agree, and a
// restore must resume at the session's factor.
void CheckDynamicYarn(const std::shared_ptr<qfn::Model>& model, bool mtp) {
  const auto mode = mtp ? gufo::core::SessionMode::kSpeculative
                        : gufo::core::SessionMode::kAutoregressive;
  qfn::ContinuationAdapter adapter(model, mode, kYarnContext,
                                   {'y', 'a', 'r', 'n'});
  Guard guard;
  gufo::hip::TransferPool streams(2);
  auto slot = adapter.CreateSlot(guard);
  auto& source = adapter.GetSession(*slot);
  const auto pattern = model->Tokenize(
      "The quick brown fox jumps over the lazy dog. Strix Halo executes this "
      "deterministic benchmark sequence. ");
  std::vector<std::int32_t> prompt(4500);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = pattern[i % pattern.size()];
  std::string error;
  Require(source.Sync(std::span(prompt).first(1024), &error), error);
  const auto native = Capture(adapter, *slot, streams);
  Require(source.Sync(prompt, &error), error);
  const auto scaled = Capture(adapter, *slot, streams);
  Require(Capture(adapter, *slot, streams, true).bytes == scaled.bytes,
          "mapped and staged key captures differ");
  // The largest difference of a cached row's values, relative to its peak.
  const auto apart = [&](const auto& before, const auto& after) {
    float worst = 0.0F;
    for (const auto& component : adapter.Components()) {
      const auto id = component.id.value - 1;
      const auto rows = before.positions[id].valid_rows;
      if (!component.row_bytes || !rows)
        continue;
      const auto width = component.row_bytes / sizeof(__half);
      const auto* a = reinterpret_cast<const __half*>(before.bytes[id].data());
      const auto* b = reinterpret_cast<const __half*>(after.bytes[id].data());
      for (cache::Rows row = 0; row < rows; ++row, a += width, b += width) {
        float peak = 0.0F, difference = 0.0F;
        for (std::size_t i = 0; i < width; ++i) {
          const float x = __half2float(a[i]), y = __half2float(b[i]);
          peak = std::max(peak, std::fabs(x));
          difference = std::max(difference, std::fabs(x - y));
        }
        if (difference > 0.0F)
          worst = std::max(worst, difference / peak);
      }
    }
    return worst;
  };
  Require(apart(native, scaled) <= 1.0F / 512.0F,
          "cached keys left the native rotation");
  auto restored = adapter.CreateSlot(guard);
  Load(adapter, *restored, scaled, streams);
  Require(adapter.Validate(*restored, scaled.positions),
          "dynamic YaRN restore rejected");
  auto& resumed = adapter.GetSession(*restored);
  // The first step rotates the restored keys to the session's factor, and a
  // capture rotates them back: a key left at another factor would not match.
  // Each rotation costs about one F16 ulp.
  Require(source.Evaluate(prompt[0], &error), error);
  Require(resumed.Evaluate(prompt[0], &error), error);
  const auto round_trip = apart(scaled, Capture(adapter, *restored, streams));
  std::cout << "dynamic YaRN restore: keys apart " << round_trip << "\n";
  Require(round_trip <= 1.0F / 512.0F, "restored keys left their factor");
  // Another prompt split moves a sensitive token's logits by 0.6 to 0.8, so
  // average the steps.
  constexpr std::size_t kSteps = 16;
  double distance = 0.0;
  for (std::size_t i = 1; i <= kSteps; ++i) {
    Require(source.Evaluate(prompt[i], &error), error);
    Require(resumed.Evaluate(prompt[i], &error), error);
    const auto a = source.Logits(), b = resumed.Logits();
    double total = 0.0;
    for (std::size_t j = 0; j < a.size(); ++j)
      total += std::fabs(static_cast<double>(a[j]) - b[j]);
    distance += total / static_cast<double>(a.size()) / kSteps;
  }
  std::cout << "dynamic YaRN restore: mean logit distance " << distance << "\n";
  Require(distance < kYarnLogitBound, "restored session left its factor");

  auto saved = model->CreateSession(mode, kYarnContext, &error);
  auto loaded = model->CreateSession(mode, kYarnContext, &error);
  Require(saved && loaded, error);
  Require(saved->Sync(prompt, &error), error);
  auto snapshot =
      saved->SaveSnapshot(&error, qfn::Session::SnapshotMode::kMaterialized);
  Require(bool(snapshot), error);
  std::vector<std::uint8_t> payload(snapshot->SizeBytes());
  Require(snapshot->CopyTo(payload), "materialize snapshot");
  Require(loaded->RestoreSnapshot(payload, &error), error);
  Require(Decode(*saved, 16) == Decode(*loaded, 16),
          "snapshot lost a fractional YaRN factor");
}
// A drafterless session verifies grammar forced tokens in one pass
// (Session::AppendForcedSpan). Near a dynamic YaRN level boundary the pass
// must stop there, so every row keeps the factor one-token decode gives it:
// same tokens and the same logprobs as one-token steps. A sampled request
// takes the draws of one-token steps too, also after a rejected token.
void CheckDynamicYarnForcedSpan(const std::shared_ptr<qfn::Model>& model) {
  const auto mode = gufo::core::SessionMode::kAutoregressive;
  std::string error;
  const auto pattern = model->Tokenize(
      "The quick brown fox jumps over the lazy dog. Strix Halo executes this "
      "deterministic benchmark sequence. ");
  auto constraint = std::make_shared<sampling::TokenConstraint>();
  constraint->grammar = sampling::JsonConstraint::Compile(
      gufo::json::parse(
          R"({"type":"object","required":["s"],"additionalProperties":false,)"
          R"("properties":{"s":{"enum":["the quick brown fox jumps over )"
          R"(the lazy dog and runs back home"]}}})"),
      true);
  constraint->vocabulary = std::make_shared<sampling::ConstraintVocabulary>(
      model->VocabSize(), [&](std::uint32_t token) {
        const auto& tokenizer = model->tokenizer();
        return sampling::ConstraintVocabulary::Piece{
            tokenizer.DecodeTokenCopy(token), tokenizer.IsStopToken(token)};
      });
  sampling::SamplingConfig config;
  config.temperature = 0.0F;
  config.logprobs = 0;
  config.constraint = std::move(constraint);
  // Hot enough to spell the enum with other tokens than the drafted ones.
  auto sampled = config;
  sampled.logprobs.reset();
  sampled.temperature = 2.0F;
  // The row at position p takes YarnLevelFor(p + 1), which reaches level 2
  // (original context 2048) at p = 2048. Prompts ending shortly before it put
  // the reply's forced spans across it.
  struct Reply {
    std::vector<sampling::TokenLogprobs> rows;
    std::vector<std::int32_t> tokens;
    std::uint64_t rng{0};
    std::size_t widest{0};
    std::uint64_t rejected{0};
  };
  std::size_t clamped = 0;
  std::uint64_t redrawn = 0;
  for (std::size_t length = 2016; length < 2048; length += 2) {
    std::vector<std::int32_t> prompt(length);
    for (std::size_t i = 0; i < prompt.size(); ++i)
      prompt[i] = pattern[i % pattern.size()];
    const std::vector<sampling::TokenId> history(prompt.begin(), prompt.end());
    const auto decode = [&](const sampling::SamplingConfig& request,
                            std::size_t budget) {
      auto session = model->CreateSession(mode, kYarnContext, &error);
      Require(session && session->Sync(prompt, &error), error);
      sampling::SamplerState sampler(request, history);
      Reply reply;
      for (std::size_t steps = 512; steps != 0; --steps) {
        const std::size_t anchor = prompt.size() + reply.tokens.size();
        qfn::Session::DecodeResult step;
        Require(session->DecodeStep(budget, sampler, &step, &error), error);
        reply.widest = std::max(reply.widest, step.tokens.size());
        // A multi-token step within a full span of the boundary was clamped.
        clamped += step.tokens.size() > 1 && anchor + 1 < 2048 &&
                   anchor + kGrammarSpan > 2048;
        Require(!request.logprobs || step.logprobs.size() == step.tokens.size(),
                "forced span logprobs");
        reply.rows.insert(reply.rows.end(), step.logprobs.begin(),
                          step.logprobs.end());
        reply.tokens.insert(reply.tokens.end(), step.tokens.begin(),
                            step.tokens.end());
        if (step.stop) {
          const auto& stats = session->Statistics();
          reply.rng = sampler.rng_state();
          reply.rejected = stats.drafted - stats.accepted;
          return reply;
        }
      }
      throw std::runtime_error("forced span fixture did not stop");
    };
    const std::string at = "prompt " + std::to_string(length);
    const auto spanned = decode(config, 32);
    const auto stepped = decode(config, 1);
    Require(spanned.widest > 1 && stepped.widest == 1,
            "fixture did not verify forced tokens in one pass");
    Require(spanned.tokens == stepped.tokens,
            at + ": a forced span changed the reply");
    for (std::size_t i = 0; i < spanned.rows.size(); ++i) {
      Require(
          spanned.rows[i].selected.logprob == stepped.rows[i].selected.logprob,
          at + " row " + std::to_string(i) +
              ": a forced span took another YaRN factor than one-token "
              "decode");
    }
    sampled.seed = static_cast<std::int64_t>(length);
    const auto drawn = decode(sampled, 32);
    const auto single = decode(sampled, 1);
    Require(drawn.widest > 1 && single.widest == 1,
            "a sampled request did not verify forced tokens in one pass");
    Require(drawn.tokens == single.tokens && drawn.rng == single.rng,
            at + ": a forced span changed a sampled reply or its draws");
    redrawn += drawn.rejected;
  }
  Require(redrawn > 0, "no sampled forced span was rejected");
  Require(clamped > 0, "no forced span reached the YaRN level boundary");
  std::cout << "dynamic YaRN forced spans: " << clamped
            << " steps at the level boundary\n";
}
// Every row takes the YaRN level that one-token decode gives it, whatever the
// width of its pass: a drafting session and one-token steps in a batch write
// the text of a session alone, with its logprobs, across a level boundary.
void CheckDynamicYarnWidths(const std::shared_ptr<qfn::Model>& model) {
  constexpr std::size_t kTokens = 32;
  std::string error;
  const auto pattern = model->Tokenize(
      "The quick brown fox jumps over the lazy dog. Strix Halo executes this "
      "deterministic benchmark sequence. ");
  sampling::SamplingConfig config;
  config.temperature = 0.0F;
  config.logprobs = 0;
  using Rows = std::vector<sampling::TokenLogprobs>;
  std::uint64_t accepted = 0;
  for (std::size_t length = 2032; length < 2048; length += 5) {
    std::vector<std::int32_t> prompt(length);
    for (std::size_t i = 0; i < prompt.size(); ++i)
      prompt[i] = pattern[(i * 7) % pattern.size()];
    const std::vector<sampling::TokenId> history(prompt.begin(), prompt.end());
    const auto open = [&](gufo::core::SessionMode mode) {
      auto session = model->CreateSession(mode, kYarnContext, &error);
      Require(session && session->Sync(prompt, &error), error);
      return session;
    };
    const auto decode = [&](qfn::Session& session, std::size_t budget) {
      sampling::SamplerState sampler(config, history);
      Rows rows;
      while (rows.size() < kTokens) {
        qfn::Session::DecodeResult step;
        Require(session.DecodeStep(std::min(budget, kTokens - rows.size()),
                                   sampler, &step, &error, false),
                error);
        rows.insert(rows.end(), step.logprobs.begin(), step.logprobs.end());
      }
      return rows;
    };
    const auto same = [&](const Rows& a, const Rows& b, const char* what) {
      for (std::size_t i = 0; i < kTokens; ++i)
        Require(a[i].selected.token == b[i].selected.token &&
                    a[i].selected.logprob == b[i].selected.logprob,
                "prompt " + std::to_string(length) + " row " +
                    std::to_string(i) + ": " + what);
    };
    const auto alone =
        decode(*open(gufo::core::SessionMode::kAutoregressive), 1);
    auto drafting = open(gufo::core::SessionMode::kSpeculative);
    same(alone, decode(*drafting, 32),
         "a drafting session took another YaRN level than one-token decode");
    accepted += drafting->Statistics().accepted;
    // One-token steps in a batch: the tokens of the reply, then its frontier.
    auto a = open(gufo::core::SessionMode::kAutoregressive);
    auto b = open(gufo::core::SessionMode::kAutoregressive);
    auto single = open(gufo::core::SessionMode::kAutoregressive);
    for (const auto& row : alone) {
      const auto token = static_cast<std::int32_t>(row.selected.token);
      std::array<qfn::Session::BatchOutcome, 2> outcomes;
      const std::array<qfn::Session::AdvanceRequest, 2> requests{
          qfn::Session::AdvanceRequest{a.get(), token, &outcomes[0]},
          qfn::Session::AdvanceRequest{b.get(), token, &outcomes[1]}};
      Require(qfn::Session::EvaluateBatch(requests, &error), error);
      Require(single->Evaluate(token, &error), error);
      SameLogits(*single, *a);
      SameLogits(*single, *b);
    }
  }
  Require(accepted > 0, "the drafting session accepted no draft");
}
void CheckSlotReuse(const std::shared_ptr<qfn::Model>& model, bool mtp) {
  const auto mode = mtp ? gufo::core::SessionMode::kSpeculative
                        : gufo::core::SessionMode::kAutoregressive;
  qfn::ContinuationAdapter adapter(model, mode, 4096,
                                   {'r', 'e', 'u', 's', 'e'});
  Guard guard;
  auto slot = adapter.CreateSlot(guard);
  auto& reused = adapter.GetSession(*slot);
  std::string error;
  auto fresh = model->CreateSession(mode, 4096, &error);
  Require(bool(fresh), error);
  const auto empty_bytes = reused.AllocatedBytes();
  const auto first = model->Tokenize("Continue: red, blue, red, blue,");
  const auto next = model->Tokenize(
      "Write a Python function that retries a failed request three times.");
  Require(reused.Sync(first, &error), error);
  (void)Decode(reused, 48);
  for (const bool sampled : {false, true}) {
    const auto warm_bytes = reused.AllocatedBytes();
    Require(warm_bytes <= model->SessionBytes(mode, 4096),
            "slot scratch exceeded its admission bound");
    if (mtp)
      Require(warm_bytes > empty_bytes && reused.Statistics().drafted > 0,
              "slot reuse did not exercise MTP rollback");
    Require(adapter.Invalidate(*slot), "slot reassignment failed");
    Require(reused.Position() == 0 && reused.Tokens().empty(),
            "slot reassignment retained logical state");
    Require(reused.AllocatedBytes() == warm_bytes,
            "slot reassignment discarded reusable rollback");
    fresh->Reset();
    Require(reused.Sync(next, &error) && fresh->Sync(next, &error), error);
    SameLogits(reused, *fresh);
    const auto reused_before = reused.Statistics();
    const auto fresh_before = fresh->Statistics();
    Require(Decode(reused, 48, sampled) == Decode(*fresh, 48, sampled),
            "retained slot scratch changed continuation tokens");
    SameLogits(reused, *fresh);
    Require(reused.Statistics().drafted - reused_before.drafted ==
                    fresh->Statistics().drafted - fresh_before.drafted &&
                reused.Statistics().accepted - reused_before.accepted ==
                    fresh->Statistics().accepted - fresh_before.accepted,
            "retained slot scratch changed draft acceptance");
  }
  reused.SetCancellationCheck([] { return true; });
  Require(!reused.Evaluate(first.front(), &error) && !reused.IsValid(),
          "cancelled slot remained valid");
  reused.SetCancellationCheck({});
  Require(adapter.Invalidate(*slot) && reused.AllocatedBytes() == empty_bytes,
          "failed slot retained rollback scratch");
  Require(reused.Sync(next, &error), error);
  (void)Decode(reused, 16);
  reused.Reset();
  Require(reused.AllocatedBytes() == empty_bytes,
          "explicit reset retained rollback scratch");
  std::cout << (mtp ? "MTP" : "AR")
            << ",slot_reuse,sampled/greedy/cancellation/reset,PASS\n";
}
/// Several component checkpoints captured in prefill passes, through the
/// production adapter path, against a prompt split at every point and at
/// the same pass ends: a point five rows into the first pass, one four rows
/// later (closer than the draft depth), one on a selection block and one off
/// the alignment. Each frozen checkpoint, the live frontier and a resumed
/// checkpoint equal the split. `in_pass` is false when the device has no
/// room for the checkpoint arena, so each point ends a pass.
void CheckInPassMany(const std::shared_ptr<qfn::Model>& model, bool mtp,
                     std::span<const std::int32_t> prompt,
                     bool in_pass = true) {
  gufo::hip::TransferPool streams(2);
  qfn::ContinuationAdapter adapter(
      model,
      mtp ? gufo::core::SessionMode::kSpeculative
          : gufo::core::SessionMode::kAutoregressive,
      16384, {'i', 'n', 'p', 'a', 's', 's'});
  Guard source_guard, reference_guard;
  auto source = adapter.CreateSlot(source_guard);
  auto reference = adapter.CreateSlot(reference_guard);
  auto& a = adapter.GetSession(*source);
  auto& b = adapter.GetSession(*reference);
  std::string error;
  constexpr std::uint32_t kEnd = 10000;
  const std::uint32_t points[] = {5, 9, 6144, 9001};
  std::vector<Checkpoint> frozen(std::size(points));
  std::vector<std::size_t> order;
  adapter.PrefillThrough(*source, prompt.first(kEnd), points,
                         [&](std::size_t i) {
                           order.push_back(i);
                           frozen[i] = Capture(adapter, *source, streams);
                         });
  Require(
      (order == std::vector<std::size_t>{0, 1, 2, 3}) && a.Position() == kEnd,
      "in-pass captures out of order or frontier changed");
  const auto splits = gufo::test::SplitPlan(*model, 0, kEnd, points, in_pass);
  auto split_at = splits.begin();
  for (std::size_t i = 0; i < std::size(points); ++i) {
    for (; split_at != splits.end() && *split_at <= points[i]; ++split_at)
      Require(b.Sync(prompt.first(*split_at), &error), error);
    const auto split = Capture(adapter, *reference, streams);
    std::string differing;
    for (std::size_t c = 0; c < split.bytes.size(); ++c) {
      const auto& x = frozen[i].bytes.at(c);
      const auto& y = split.bytes[c];
      if (x == y)
        continue;
      std::size_t first = 0, count = 0;
      for (std::size_t j = 0; j < std::min(x.size(), y.size()); ++j)
        if (x[j] != y[j] && count++ == 0)
          first = j;
      differing +=
          " [component " + std::to_string(c) + " kind " +
          std::to_string(static_cast<int>(adapter.Components()[c].kind)) +
          " bytes " + std::to_string(y.size()) + " first " +
          std::to_string(first) + " differing " + std::to_string(count) + "]";
    }
    if (frozen[i].positions != split.positions)
      differing += " [positions]";
    Require(differing.empty(),
            "component in-pass checkpoint at " + std::to_string(points[i]) +
                " differs from a pass ending there:" + differing);
  }
  for (; split_at != splits.end(); ++split_at)
    Require(b.Sync(prompt.first(*split_at), &error), error);
  SameLogits(a, b);
  {
    const auto live = Capture(adapter, *source, streams);
    const auto split = Capture(adapter, *reference, streams);
    Require(live.positions == split.positions && live.bytes == split.bytes,
            "in-pass checkpoints changed the live frontier");
  }
  // Resume the unaligned checkpoint against the split there.
  Load(adapter, *source, frozen[3], streams);
  Require(adapter.Validate(*source, frozen[3].positions),
          "component in-pass restore rejected");
  Require(a.Sync(prompt.first(kEnd), &error), error);
  SameLogits(a, b);
  Require(Decode(a, 24, mtp) == Decode(b, 24, mtp),
          "resumed in-pass checkpoint continued differently");
  Require(adapter.Invalidate(*source) && adapter.Invalidate(*reference),
          "in-pass reset failed");
  std::cout << (mtp ? "MTP" : "AR") << ",in_pass_many,PASS\n";
}

void CheckInPass(const std::shared_ptr<qfn::Model>& model, bool mtp,
                 std::span<const std::int32_t> prompt) {
  gufo::hip::TransferPool streams(2);
  qfn::ContinuationAdapter adapter(
      model,
      mtp ? gufo::core::SessionMode::kSpeculative
          : gufo::core::SessionMode::kAutoregressive,
      16384, {'i', 'n', 'p', 'a', 's', 's'});
  Guard source_guard, reference_guard;
  auto source = adapter.CreateSlot(source_guard);
  auto reference = adapter.CreateSlot(reference_guard);
  auto& a = adapter.GetSession(*source);
  auto& b = adapter.GetSession(*reference);
  std::string error;
  for (const auto boundary : {2047U, 8192U, 8203U}) {
    const auto predicted =
        adapter.PrefillCheckpointPositions(*source, boundary);
    Checkpoint frozen;
    bool called = false;
    const std::uint32_t points[] = {boundary};
    adapter.PrefillThrough(
        *source, prompt.first(boundary + 5), points, [&](std::size_t) {
          called = true;
          Require(adapter.Positions(*source) == predicted,
                  "in-pass positions differ from admission prediction");
          Reject([&] { (void)adapter.GetSession(*source); });
          Reject([&] { (void)a.Sync(prompt.first(boundary + 5), &error); });
          Reject([&] { a.Reset(); });
          Require(!adapter.Invalidate(*source),
                  "in-pass consumer invalidated its capture frontier");
          frozen = Capture(adapter, *source, streams);
        });
    Require(called && a.Position() == boundary + 5,
            "in-pass capture changed the completed live frontier");
    std::unique_ptr<qfn::SessionSnapshot> native;
    Require(
        b.SyncThrough(prompt.first(boundary + 5), boundary, &native, &error),
        error);
    SameLogits(a, b);
    Require(b.RestoreSnapshot(*native, &error), error);
    const auto independent = Capture(adapter, *reference, streams);
    Require(frozen.positions == independent.positions &&
                frozen.bytes == independent.bytes,
            "component in-pass bytes differ from native boundary restore");
    Load(adapter, *source, frozen, streams);
    Require(adapter.Validate(*source, frozen.positions),
            "component in-pass restore rejected");
    SameLogits(a, b);
    Require(Decode(a, 24, mtp) == Decode(b, 24, mtp),
            "in-pass sampled continuation differs");
    SameLogits(a, b);
    if (mtp)
      Require(a.Statistics().drafted > 0, "in-pass MTP ran no drafts");
    Require(adapter.Invalidate(*source) && adapter.Invalidate(*reference),
            "in-pass reset failed");
  }
  const auto component =
      std::ranges::find_if(adapter.Components(), [](const auto& c) {
        return c.kind == cache::ComponentKind::kPrivateState;
      });
  Require(component != adapter.Components().end(), "missing private component");
  for (const bool throw_consumer : {false, true}) {
    auto stream = streams.TryAcquire();
    Require(bool(stream), "in-pass failure stream exhausted");
    std::vector<std::byte> bytes(
        std::min<std::size_t>(64, component->state_bytes));
    std::optional<cache::Completion> pending;
    Reject([&] {
      const std::uint32_t points[] = {2047};
      adapter.PrefillThrough(
          *source, prompt.first(2052), points, [&](std::size_t) {
            pending.emplace(adapter.CapturePrivatePiece(*source, component->id,
                                                        0, bytes, *stream));
            if (throw_consumer)
              throw std::runtime_error("rejected in-pass consumer");
          });
    });
    Require(pending && pending->Ready() &&
                pending->Wait() == cache::TransferResult::kSucceeded,
            "failed in-pass consumer left a transfer reading retired scratch");
    Require(adapter.Invalidate(*source),
            "failed in-pass transfer did not drain");
  }
  std::cout << (mtp ? "MTP" : "AR") << ",in_pass,PASS\n";
}
void CheckTransferAndGuardLifetime(const std::shared_ptr<qfn::Model>& model,
                                   bool mtp,
                                   std::span<const std::int32_t> prompt) {
  std::cout << (mtp ? "MTP" : "AR") << ",transfer_and_guard_lifetime"
            << std::endl;
  qfn::ContinuationAdapter adapter(
      model,
      mtp ? gufo::core::SessionMode::kSpeculative
          : gufo::core::SessionMode::kAutoregressive,
      16384, {'l', 'i', 'f', 'e'});
  gufo::hip::TransferPool streams(2);
  Guard source_guard, destination_guard;
  auto source = adapter.CreateSlot(source_guard);
  auto destination = adapter.CreateSlot(destination_guard);
  const auto checkpoint = Capture(adapter, *source, streams);
  for (const bool overwrite : {false, true}) {
    Load(adapter, *destination, checkpoint, streams);
    gufo::hip::TransferPool failed_streams(1);
    auto stream = failed_streams.TryAcquire();
    {
      auto copy =
          adapter.LoadPrivate(*destination, {4}, checkpoint.bytes[3], *stream);
      FailNextTransferWait();
      if (overwrite)
        copy = cache::Completion(std::make_unique<Finished>());
    }
    Require(!adapter.Validate(*destination, checkpoint.positions),
            "discarded completion error was not latched");
    Require(adapter.Invalidate(*destination),
            "discarded completion error could not recover");
  }
  auto bytes = checkpoint.bytes[3];
  auto stream = streams.TryAcquire();
  auto copy = adapter.CapturePrivate(*source, {4}, bytes, *stream);
  source.reset();
  Wait(std::move(copy));
  Require(bytes == checkpoint.bytes[3],
          "slot destruction failed to drain an outstanding capture");
  stream.reset();
  destination.reset();

  // The real slot guard leases a new independent transfer for every piece.
  // The idle worker is kept dormant so each foreground mutation is the oracle.
  for (const int path : {0, 1, 2, 3, 4}) {
    cache::ResourceLedger ledger({1 << 30, 1 << 30, 1 << 30, 1 << 30});
    IncompatibleStream unused;
    cache::LeasedSlot leased(
        ledger, adapter, unused, {1},
        cache::IdleSpillConfig{
            .piece_bytes = 4096,
            .acquire_stream = [&]() -> std::unique_ptr<cache::Stream> {
              return streams.TryAcquire();
            },
            .device_idle = [] { return false; }});
    auto lease = leased.Acquire();
    auto& session = adapter.GetSession(lease.Execution());
    std::string error;
    const auto depth = path == 0 ? 2047u : path == 1 ? 8203u : 17u;
    Require(session.Sync(prompt.first(depth), &error), error);
    const auto positions = adapter.Positions(lease.Execution());
    auto legacy = session.SaveSnapshot(&error);
    Require(bool(legacy), error);
    std::vector<cache::ResourceCharge> charges;
    std::vector<std::shared_ptr<cache::BorrowedRows>> borrowed;
    std::vector<std::vector<std::byte>> expected;
    for (const auto& component : adapter.Components()) {
      const auto rows = positions[component.id.value - 1].valid_rows;
      if (!component.row_bytes || !rows)
        continue;
      auto& oracle = expected.emplace_back(rows * component.row_bytes);
      auto transfer = streams.TryAcquire();
      Wait(adapter.CopyRowsOut(lease.Execution(), component.id, 0, rows, oracle,
                               *transfer));
      transfer.reset();
      auto reservation =
          ledger.Reserve(cache::ResourceCategory::kBackingFree, oracle.size());
      auto backing = std::make_shared<std::vector<std::byte>>(oracle.size());
      auto charge = reservation.Convert();
      auto assigned =
          charge.ReserveBacking(cache::ResourceCategory::kBackingAssigned);
      charges.push_back(charge);
      borrowed.push_back(lease.Borrow(
          component.id, 0, rows, std::move(assigned), backing, *backing,
          adapter.BorrowRowsView(lease.Execution(), component.id, 0, rows)));
    }
    {
      const auto saved = Capture(adapter, lease.Execution(), streams);
      std::vector<cache::RowPin> pins(adapter.Components().size());
      std::size_t next = 0;
      for (const auto& component : adapter.Components()) {
        const auto rows = positions[component.id.value - 1].valid_rows;
        if (component.row_bytes && rows)
          pins[component.id.value - 1] = borrowed[next++]->Pin();
      }
      Guard destination_guard;
      auto destination = adapter.CreateSlot(destination_guard);
      Load(adapter, *destination, saved, streams, false, &pins);
      Require(adapter.Validate(*destination, saved.positions),
              "pinned native rows did not validate");
      Require(Capture(adapter, *destination, streams).bytes == saved.bytes,
              "pinned native rows changed the restored checkpoint");
      Require(std::ranges::any_of(pins,
                                  [](const auto& pin) {
                                    return pin.Location() &&
                                           !pin.Bytes().empty();
                                  }),
              "native borrowed restore did not read a live device range");
    }
    if (path == 0)
      session.Reset();
    else if (path == 1)
      Require(session.RestoreSnapshot(*legacy, &error), error);
    else if (path == 2)
      adapter.BeginRestore(lease.Execution(), positions);
    else if (path == 3) {
      auto edited =
          std::vector<std::int32_t>(prompt.begin(), prompt.begin() + 17);
      edited[3] = edited[3] == 1 ? 2 : 1;
      Require(session.Sync(edited, &error), error);
    } else {
      Guard peer_guard;
      auto peer = adapter.CreateSlot(peer_guard);
      auto& other = adapter.GetSession(*peer);
      Require(other.Sync(prompt.first(17), &error), error);
      std::array<qfn::Session::BatchOutcome, 2> outcomes;
      const std::array<qfn::Session::AdvanceRequest, 2> advances{
          {{&session, prompt[17], &outcomes[0]},
           {&other, prompt[17], &outcomes[1]}}};
      Require(qfn::Session::EvaluateBatch(advances, &error), error);
      Require(outcomes[0].completed && outcomes[1].completed,
              "guarded advance batch did not execute both peers");
      std::array<sampling::SamplerState, 2> samplers;
      std::array<qfn::Session::DecodeResult, 2> results;
      const std::array<qfn::Session::DecodeRequest, 2> decodes{
          {{&session, 4, &samplers[0], &results[0], false, &outcomes[0]},
           {&other, 4, &samplers[1], &results[1], false, &outcomes[1]}}};
      Require(qfn::Session::DecodeBatch(decodes, &error), error);
      Require(outcomes[0].completed && outcomes[1].completed,
              "guarded decode batch did not execute both peers");
      session.Reset();
    }
    for (std::size_t i = 0; i < borrowed.size(); ++i) {
      Require(borrowed[i]->IsValid() && !borrowed[i]->Location(),
              "real guard did not preserve a borrowed component");
      const auto owner = std::static_pointer_cast<const std::vector<std::byte>>(
          borrowed[i]->Owner());
      Require(owner && *owner == expected[i],
              "real guard preserved changed rows");
    }
  }
  std::cout << (mtp ? "MTP" : "AR") << ",transfer_and_guard_lifetime,PASS\n";
}
void BatchIsolation(qfn::Session& rejected, qfn::Session& healthy,
                    std::int32_t token) {
  const auto rejected_position = rejected.Position();
  auto healthy_position = healthy.Position();
  std::array<qfn::Session::BatchOutcome, 2> outcomes;
  std::string error;
  const std::array<qfn::Session::AdvanceRequest, 2> advances{
      {{&rejected, token, &outcomes[0]}, {&healthy, token, &outcomes[1]}}};
  Require(!qfn::Session::EvaluateBatch(advances, &error),
          "unready batch peer was admitted");
  Require(!outcomes[0].completed && !outcomes[0].error.empty() &&
              outcomes[1].completed && outcomes[1].error.empty() &&
              healthy.Position() == healthy_position + 1 &&
              rejected.Position() == rejected_position,
          "advance readiness failure prevented healthy peer execution");
  std::array<sampling::SamplerState, 2> samplers{
      sampling::SamplerState({.temperature = 0.0F}),
      sampling::SamplerState({.temperature = 0.0F})};
  std::array<qfn::Session::DecodeResult, 2> results;
  outcomes = {};
  healthy_position = healthy.Position();
  const std::array<qfn::Session::DecodeRequest, 2> decodes{
      {{&rejected, 4, &samplers[0], &results[0], false, &outcomes[0]},
       {&healthy, 4, &samplers[1], &results[1], false, &outcomes[1]}}};
  Require(!qfn::Session::DecodeBatch(decodes, &error),
          "unready decode peer was admitted");
  Require(
      !outcomes[0].completed && !outcomes[0].error.empty() &&
          outcomes[1].completed && outcomes[1].error.empty() &&
          !results[1].tokens.empty() &&
          healthy.Position() == healthy_position + results[1].tokens.size() &&
          rejected.Position() == rejected_position,
      "decode readiness failure prevented healthy peer execution");
}
void Check(const std::shared_ptr<qfn::Model>& model, bool mtp,
           std::span<const std::int32_t> prompt) {
  gufo::hip::TransferPool streams(2);
  qfn::ContinuationAdapter adapter(
      model,
      mtp ? gufo::core::SessionMode::kSpeculative
          : gufo::core::SessionMode::kAutoregressive,
      16384, {'t', 'e', 's', 't'});
  Guard source_guard, destination_guard;
  auto source = adapter.CreateSlot(source_guard);
  auto destination = adapter.CreateSlot(destination_guard);
  source_guard.adapter = destination_guard.adapter = &adapter;
  source_guard.streams = destination_guard.streams = &streams;
  source_guard.slot = source.get();
  destination_guard.slot = destination.get();
  auto& a = adapter.GetSession(*source);
  auto& b = adapter.GetSession(*destination);
  std::string error;
  // Plans assume the widest passes, which stay below this 16,384 context.
  const auto capacity = model->PlannedChunk();
  const auto through = model->PlannedThrough();
  Require(through < 16384, "widest pass reaches the test context");
  Require(adapter.PlanPrefill(*source, 0, through) ==
              std::vector<cache::Rows>{through},
          "prefill plan split a supported tail");
  Require(adapter.PlanPrefill(*source, 0, through + 1) ==
              std::vector<cache::Rows>{capacity, through + 1},
          "prefill plan exceeds the executor pass capacity");
  Require(adapter.PlanPrefill(*source, 17, 17 + through) ==
              std::vector<cache::Rows>{17 + through},
          "prefill plan lost its continuation offset");
  Reject([&] { (void)adapter.PlanPrefill(*source, 2, 1); });
  Reject([&] { (void)adapter.PlanPrefill(*source, 0, 16385); });
  const auto empty = Capture(adapter, *source, streams);
  Load(adapter, *destination, empty, streams);
  Require(adapter.Validate(*destination, empty.positions),
          "empty restore rejected");
  Require(Capture(adapter, *destination, streams).bytes == empty.bytes,
          "empty state differs");
  for (const auto boundary : {2047U, 8203U}) {
    std::cout << (mtp ? "MTP" : "AR") << ",boundary," << boundary << std::endl;
    Require(a.Sync(prompt.first(boundary), &error), error);
    const auto checkpoint = Capture(adapter, *source, streams);
    const auto registered = Capture(adapter, *source, streams, true);
    Require(registered.bytes == checkpoint.bytes,
            "registered capture differs from pageable HIP capture");
    source_guard.Borrow(checkpoint);
    Load(adapter, *destination, registered, streams);
    Require(adapter.Validate(*destination, checkpoint.positions),
            "complete restore rejected");
    Require(Capture(adapter, *destination, streams).bytes == checkpoint.bytes,
            "component round trip differs, including chronological raw ring");
    SameLogits(a, b);
    Reject([&] { (void)adapter.Validate(*destination, checkpoint.positions); });
    const auto before = source_guard.overwrites;
    const auto continued = Decode(a, 24, boundary == 8203);
    Require(continued == Decode(b, 24, boundary == 8203),
            "restored draft/continuation tokens differ");
    SameLogits(a, b);
    Require(a.Statistics().drafted == b.Statistics().drafted &&
                a.Statistics().accepted == b.Statistics().accepted,
            "restored draft sequence or acceptance differs");
    if (mtp)
      Require(a.Statistics().drafted > 0, "MTP qualification ran no drafts");
    Require(source_guard.overwrites > before,
            "decode did not invoke mutation guards");
    // Capture the carried draft residual and trained acceptance controller,
    // rather than only the initial prefill frontier.
    const auto mid_decode = Capture(adapter, *source, streams);
    Load(adapter, *destination, mid_decode, streams);
    Require(adapter.Validate(*destination, mid_decode.positions),
            "mid-decode restore rejected");
    Require(Capture(adapter, *destination, streams).bytes == mid_decode.bytes,
            "mid-decode private state changed during restore");
    const auto next = Decode(a, 16, boundary == 8203);
    Require(next == Decode(b, 16, boundary == 8203),
            "carried draft state replay differs");
    SameLogits(a, b);
    if (mtp && boundary == 8203)
      Require(a.Statistics().accepted < a.Statistics().drafted,
              "sampled qualification exercised no rejected draft");

    // A shorter checkpoint replaces every recurrent component; subsequent
    // edits start from that exact boundary rather than truncating recurrence.
    Load(adapter, *source, checkpoint, streams);
    Require(adapter.Validate(*source, checkpoint.positions),
            "shorter restore rejected");
    Require(Capture(adapter, *source, streams).bytes == checkpoint.bytes,
            "earlier recurrent boundary was truncated");
    auto edited =
        std::vector<std::int32_t>(prompt.begin(), prompt.begin() + boundary);
    edited[boundary / 2] = edited[boundary / 2] == 1 ? 2 : 1;
    Require(a.Sync(edited, &error), error);
    Require(source_guard.overwrites > before, "edited prefill skipped guards");
    source_guard.borrowed = nullptr;
    Require(adapter.Invalidate(*source) && source->IsValid(), "reset failed");
    Require(adapter.Invalidate(*destination), "destination reset failed");
  }
  std::cout << (mtp ? "MTP" : "AR") << ",earlier_edit" << std::endl;
  Require(a.Sync(prompt.first(1023), &error), error);
  const auto earlier = Capture(adapter, *source, streams);
  Require(a.Sync(prompt.first(8203), &error), error);
  auto edited =
      std::vector<std::int32_t>(prompt.begin(), prompt.begin() + 8203);
  edited[2048] = edited[2048] == 1 ? 2 : 1;
  Load(adapter, *destination, earlier, streams);
  Require(adapter.Validate(*destination, earlier.positions),
          "earlier edit checkpoint rejected");
  Require(Capture(adapter, *destination, streams).bytes == earlier.bytes,
          "earlier edit checkpoint state changed");
  // Compare the edited branch with an uninterrupted run using the same
  // prefill pass boundaries. Different GEMM batch geometries are a separate
  // numerical contract, rather than a snapshot restore oracle.
  a.Reset();
  Require(a.Sync(std::span(edited).first(1023), &error), error);
  Require(a.Sync(edited, &error) && b.Sync(edited, &error), error);
  SameLogits(a, b);
  Require(Decode(a, 8) == Decode(b, 8),
          "edit after an earlier checkpoint changed drafts");
  Require(adapter.Invalidate(*source), "edit source reset failed");
  Require(a.Sync(prompt.first(8203), &error), error);
  const auto checkpoint = Capture(adapter, *source, streams);
  Load(adapter, *destination, checkpoint, streams);
  Require(adapter.Validate(*destination, checkpoint.positions),
          "peer overlap restore failed");
  {
    auto first_stream = streams.TryAcquire();
    auto second_stream = streams.TryAcquire();
    Require(first_stream && second_stream,
            "settled transfers retained stream leases");
    auto first_bytes = checkpoint.bytes[3];
    auto second_bytes = checkpoint.bytes[4];
    auto first_copy =
        adapter.CapturePrivate(*source, {4}, first_bytes, *first_stream);
    auto second_copy =
        adapter.CapturePrivate(*source, {5}, second_bytes, *second_stream);
    Require(b.Evaluate(prompt[0], &error), error);
    Wait(std::move(first_copy));
    Wait(std::move(second_copy));
    Require(first_bytes == checkpoint.bytes[3] &&
                second_bytes == checkpoint.bytes[4],
            "peer graph execution changed a frozen capture");
  }
  std::cout << (mtp ? "MTP" : "AR") << ",pending_and_failure" << std::endl;
  auto stream = streams.TryAcquire();
  auto bytes = checkpoint.bytes[3];
  auto capture = adapter.CapturePrivate(*source, {4}, bytes, *stream);
  Reject([&] { (void)a.Evaluate(prompt[0], &error); });
  Require(!adapter.Invalidate(*source), "reset ignored a pending read");
  BatchIsolation(a, b, prompt[0]);
  Wait(std::move(capture));
  stream.reset();
  Load(adapter, *destination, checkpoint, streams, true);
  Require(!adapter.Validate(*destination, checkpoint.positions),
          "missing private byte accepted");
  Require(!adapter.Validate(*destination, checkpoint.positions),
          "validation failure was not latched");
  BatchIsolation(b, a, prompt[0]);
  Require(adapter.Invalidate(*destination),
          "failed restore could not be invalidated");
  adapter.BeginRestore(*destination, checkpoint.positions);
  BatchIsolation(b, a, prompt[0]);
  stream = streams.TryAcquire();
  IncompatibleStream incompatible;
  Reject([&] {
    (void)adapter.LoadPrivatePiece(
        *destination, {2}, 0,
        std::span<const std::byte>(checkpoint.bytes[1]).first(1), incompatible);
  });
  // Submission/type errors latch even when the caller discards the error.
  Require(!adapter.Validate(*destination, checkpoint.positions),
          "failed load was not latched");
  Require(adapter.Invalidate(*destination), "submission failure reset failed");
  stream.reset();
  FailNextResetSubmission();
  Require(!adapter.Invalidate(*destination) && !destination->IsValid(),
          "failed zero-fill submission exposed an empty slot");
  Reject([&] { (void)b.Sync(prompt.first(17), &error); });
  Reject([&] { (void)adapter.GetSession(*destination); });
  Require(adapter.Invalidate(*destination),
          "failed zero-fill submission could not recover");
  const auto reset_checkpoint = Capture(adapter, *source, streams);
  source_guard.Borrow(reset_checkpoint);
  a.Reset();
  Require(!source_guard.release_failed, "reset preservation failed");
  for (std::size_t i = 0; i < adapter.Components().size(); ++i)
    if (adapter.Components()[i].row_bytes &&
        reset_checkpoint.positions[i].valid_rows)
      Require(source_guard.detached[i],
              "reset failed to preserve borrowed component");
  source_guard.borrowed = nullptr;
  const auto reset_state = Capture(adapter, *source, streams);
  Load(adapter, *destination, reset_state, streams);
  Require(adapter.Validate(*destination, reset_state.positions),
          "reset empty restore failed");
  Require(Capture(adapter, *destination, streams).bytes == reset_state.bytes,
          "reset state was captured before zero fills completed");
  Require(a.Sync(prompt.first(8203), &error), error);
  const auto destroyed = Capture(adapter, *source, streams);
  source_guard.Borrow(destroyed);
  source.reset();
  Require(!source_guard.release_failed, "destruction preservation failed");
  source_guard.borrowed = nullptr;
  std::cout << (mtp ? "MTP" : "AR") << ",private_bytes,";
  std::size_t private_bytes = 0;
  for (const auto& component : adapter.Components())
    private_bytes += component.state_bytes;
  std::cout << private_bytes << ",PASS\n";
}
void CheckImages(const std::shared_ptr<qfn::Model>& model, bool mtp) {
  namespace vision = gufo::models::qwen::vision;
  std::cout << (mtp ? "MTP" : "AR") << ",images" << std::endl;
  Require(bool(model->VisionEncoder()),
          "image adapter qualification requires the adjacent projector");
  auto image = [](bool blue) {
    auto prompt = std::make_shared<vision::Prompt>();
    const vision::ImageGrid grid{0, 2, 2};
    prompt->tokens = {vision::kImageToken, vision::kImageToken,
                      vision::kImageToken, vision::kImageToken, 42};
    prompt->rope.images.push_back(grid);
    gufo::core::Image pixels;
    pixels.width = pixels.height = 64;
    pixels.pixels.resize(64 * 64 * 3);
    for (std::size_t i = blue ? 2 : 0; i < pixels.pixels.size(); i += 3)
      pixels.pixels[i] = 255;
    prompt->images.push_back(
        {std::make_shared<const gufo::core::Image>(std::move(pixels)), grid});
    prompt->images.back().prefix_identity.fill(blue ? 2 : 1);
    prompt->cache_identity.assign(32, blue ? 2 : 1);
    return prompt;
  };
  const auto red = image(false), blue = image(true);
  const std::vector<std::int32_t> tokens(red->tokens.begin(),
                                         red->tokens.end());
  gufo::hip::TransferPool streams(2);
  qfn::ContinuationAdapter adapter(
      model,
      mtp ? gufo::core::SessionMode::kSpeculative
          : gufo::core::SessionMode::kAutoregressive,
      64, {'i', 'm', 'a', 'g', 'e'});
  Guard first_guard, second_guard;
  auto first = adapter.CreateSlot(first_guard);
  auto second = adapter.CreateSlot(second_guard);
  auto& a = adapter.GetSession(*first);
  auto& b = adapter.GetSession(*second);
  std::string error;
  a.ConfigureVision(red);
  Require(a.Sync(std::span(tokens).first(2), &error), error);
  const auto checkpoint = Capture(adapter, *first, streams);
  Load(adapter, *second, checkpoint, streams);
  Require(!adapter.Validate(*second, checkpoint.positions),
          "image restored without its attachment");
  Require(adapter.Invalidate(*second), "missing attachment reset failed");
  b.ConfigureVision(blue);
  Load(adapter, *second, checkpoint, streams);
  Require(!adapter.Validate(*second, checkpoint.positions),
          "different pixels accepted at the boundary");
  Require(adapter.Invalidate(*second), "wrong attachment reset failed");
  b.ConfigureVision(red);
  Load(adapter, *second, checkpoint, streams);
  Require(adapter.Validate(*second, checkpoint.positions),
          "matching image restore rejected");
  Require(a.Sync(tokens, &error) && b.Sync(tokens, &error), error);
  SameLogits(a, b);
  a.ConfigureVision(nullptr);
  const std::array<std::int32_t, 2> plain{42, 43};
  Require(a.Sync(plain, &error), error);
  const auto text = Capture(adapter, *first, streams);
  Load(adapter, *second, text, streams);
  Require(adapter.Validate(*second, text.positions),
          "text restore retained stale image input");
  Require(a.Evaluate(44, &error) && b.Evaluate(44, &error), error);
  SameLogits(a, b);
  auto suffix = std::make_shared<vision::Prompt>();
  suffix->tokens.push_back(42);
  for (const auto& input : {red, blue}) {
    auto prepared = input->images.front();
    prepared.grid.offset = static_cast<std::uint32_t>(suffix->tokens.size());
    suffix->rope.images.push_back(prepared.grid);
    suffix->images.push_back(std::move(prepared));
    suffix->tokens.insert(suffix->tokens.end(), input->tokens.begin(),
                          input->tokens.end());
  }
  suffix->cache_identity.assign(32, 2);
  const std::vector<std::int32_t> suffix_tokens(suffix->tokens.begin(),
                                                suffix->tokens.end());
  for (const std::size_t boundary : {1, 6}) {
    qfn::ContinuationAdapter suffix_adapter(
        model,
        mtp ? gufo::core::SessionMode::kSpeculative
            : gufo::core::SessionMode::kAutoregressive,
        64, {'s', 'u', 'f', 'f', 'i', 'x'});
    Guard ga, gb;
    auto source = suffix_adapter.CreateSlot(ga);
    auto destination = suffix_adapter.CreateSlot(gb);
    auto& sa = suffix_adapter.GetSession(*source);
    auto& sb = suffix_adapter.GetSession(*destination);
    sa.ConfigureVision(suffix);
    sb.ConfigureVision(suffix);
    Require(sa.Sync(std::span(suffix_tokens).first(boundary), &error), error);
    const auto saved = Capture(suffix_adapter, *source, streams);
    Load(suffix_adapter, *destination, saved, streams);
    Require(suffix_adapter.Validate(*destination, saved.positions),
            "future image checkpoint rejected");
    Require(sa.Sync(suffix_tokens, &error) && sb.Sync(suffix_tokens, &error),
            error);
    SameLogits(sa, sb);
    Require(Capture(suffix_adapter, *source, streams).bytes ==
                Capture(suffix_adapter, *destination, streams).bytes,
            "restoration changed future image component bytes");
  }
  std::cout << (mtp ? "MTP" : "AR") << ",image_restore,PASS\n";
}
void CheckLearnedDraftPolicy(const std::shared_ptr<qfn::Model>& model) {
  namespace qt = gufo::tokenization;
  gufo::hip::TransferPool streams(2);
  qfn::ContinuationAdapter adapter(model, gufo::core::SessionMode::kSpeculative,
                                   4096, {'p', 'o', 'l', 'i', 'c', 'y'});
  Guard source_guard, destination_guard;
  auto source = adapter.CreateSlot(source_guard);
  auto destination = adapter.CreateSlot(destination_guard);
  auto& live = adapter.GetSession(*source);
  auto& restored = adapter.GetSession(*destination);
  const std::array messages{
      qt::ChatMessage{qt::ChatRole::kUser,
                      "Write a Python LRU cache implementation with get, "
                      "put, eviction and tests. Explain the edge cases."}};
  std::string error;
  const auto encoded = qt::QwenChatTemplate::RenderAndTokenize(
      model->tokenizer(), messages, {.enable_thinking = false}, &error);
  Require(encoded.has_value(), error);
  const std::vector<std::int32_t> prompt(encoded->begin(), encoded->end());
  Require(live.Sync(prompt, &error) && restored.Sync(prompt, &error), error);
  sampling::SamplerState sampler(
      {.temperature = 0.8F, .top_k = 20, .top_p = 0.95F, .seed = 73},
      std::vector<sampling::TokenId>(prompt.begin(), prompt.end()));
  auto stale_sampler = sampler;
  (void)gufo::test::DecodeMtpReplay(restored, stale_sampler, 32);
  (void)gufo::test::DecodeMtpReplay(live, sampler, 128);
  const auto checkpoint = Capture(adapter, *source, streams);
  Load(adapter, *destination, checkpoint, streams);
  Require(adapter.Validate(*destination, checkpoint.positions),
          "learned MTP policy checkpoint rejected");
  SameLogits(live, restored);
  auto replay_sampler = sampler;
  Require(gufo::test::DecodeMtpReplay(live, sampler, 64) ==
              gufo::test::DecodeMtpReplay(restored, replay_sampler, 64),
          "component restore lost learned MTP acceptance history");
  SameLogits(live, restored);
  std::cout << "MTP,learned_draft_policy,PASS\n";
}
/// The scheduler captures a parked DFlash2 session's snapshot on a worker
/// while it records another session's decode graph on the shared execution
/// stream. The capture must not operate on that stream: it once synchronized
/// it for the drafter window, which failed the peer's graph as unjoined work
/// and left the stream capturing, failing every later request. Here a peer
/// thread holds a capture open on the stream the decode recorded its graphs
/// on, for the whole snapshot.
void CheckPeerGraphCapture(const std::shared_ptr<qfn::Model>& model) {
  gufo::hip::TransferPool streams(2);
  qfn::ContinuationAdapter adapter(model, gufo::core::SessionMode::kSpeculative,
                                   4096, {'p', 'e', 'e', 'r'});
  Guard source_guard, destination_guard;
  auto source = adapter.CreateSlot(source_guard);
  auto destination = adapter.CreateSlot(destination_guard);
  auto& live = adapter.GetSession(*source);
  auto& restored = adapter.GetSession(*destination);
  std::string error;
  const auto prompt = model->Tokenize(
      "Continue the list with ten more entries: red, blue, red, blue,");
  Require(live.Sync(prompt, &error), error);
  (void)Decode(live, 48);
  const hipStream_t execution = LastCaptureStream();
  Require(execution != nullptr, "decode recorded no graph");

  std::atomic<int> phase{0};
  hipError_t begun = hipErrorUnknown, ended = hipErrorUnknown;
  hipGraph_t graph = nullptr;
  std::thread peer([&] {
    begun = hipStreamBeginCapture(execution, hipStreamCaptureModeThreadLocal);
    phase = 1;
    phase.notify_all();
    phase.wait(1);
    if (begun == hipSuccess)
      ended = hipStreamEndCapture(execution, &graph);
  });
  phase.wait(0);
  std::optional<Checkpoint> checkpoint;
  std::string failure;
  try {
    checkpoint = Capture(adapter, *source, streams);
  } catch (const std::exception& e) {
    failure = e.what();
  }
  phase = 2;
  phase.notify_all();
  peer.join();
  if (graph != nullptr)
    (void)hipGraphDestroy(graph);
  hipStreamCaptureStatus status = hipStreamCaptureStatusActive;
  Require(hipStreamIsCapturing(execution, &status) == hipSuccess &&
              status == hipStreamCaptureStatusNone,
          "the execution stream was left capturing");
  Require(failure.empty(),
          "snapshot beside a peer's graph capture failed: " + failure);
  Require(begun == hipSuccess && ended == hipSuccess,
          std::string("the peer's graph capture failed: ") +
              hipGetErrorString(begun == hipSuccess ? ended : begun));

  // The drafter window was captured live, not skipped.
  bool window = false;
  for (std::size_t i = 0; i < adapter.Components().size(); ++i) {
    const auto& bytes = checkpoint->bytes[i];
    if (adapter.Components()[i].row_bytes != 0 ||
        bytes.size() != qfn::Dflash2::WindowBytes(2560))
      continue;
    qfn::Dflash2::WindowHeader header;
    std::memcpy(&header, bytes.data(), sizeof(header));
    window = header.magic == qfn::Dflash2::kWindowMagic && header.rows != 0;
  }
  Require(window, "the snapshot held no live drafter window");
  Load(adapter, *destination, *checkpoint, streams);
  Require(adapter.Validate(*destination, checkpoint->positions),
          "DFlash2 checkpoint rejected");
  SameLogits(live, restored);
  Require(Decode(live, 32) == Decode(restored, 32),
          "restored DFlash2 session diverged");
  std::cout << "DFlash2,peer_graph_capture,PASS\n";
}
}  // namespace
int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--peer-capture-only") {
    const std::string first_path =
        gufo::testing::ModelPath(
            "flash-next-q4/UD-Q4_K_XL/"
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
            "QWEN38_FLASH_NEXT_MODEL")
            .string();
    const char* first = first_path.empty() ? nullptr : first_path.c_str();
    const std::string dflash_path =
        gufo::testing::ModelPath(
            "flash-next-q4/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf",
            "QWEN38_FLASH_NEXT_DFLASH_MODEL")
            .string();
    const char* dflash = dflash_path.empty() ? nullptr : dflash_path.c_str();
    if (!first || !*first || !dflash || !*dflash) {
      std::cerr << "QWEN38_FLASH_NEXT_MODEL and "
                   "QWEN38_FLASH_NEXT_DFLASH_MODEL are not set; skipping\n";
      return 77;
    }
    try {
      std::string error;
      auto model = qfn::Model::Load(
          first,
          qwen38_flash_next_test::FlashNext(
              {.max_context = 16384, .dflash_model_path = dflash}),
          &error);
      Require(bool(model), error);
      CheckPeerGraphCapture(model);
      return 0;
    } catch (const std::exception& e) {
      std::cerr << e.what() << '\n';
      return 1;
    }
  }
  // ctest runs the in-pass checks with the model named by the environment and
  // skips them without it.
  std::array<char*, 6> from_env{};
  if (argc == 2 && std::string_view(argv[1]) == "--in-pass-only") {
    static std::string first_path =
        gufo::testing::ModelPath(
            "flash-next-q4/UD-Q4_K_XL/"
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
            "QWEN38_FLASH_NEXT_MODEL")
            .string();
    static std::string mtp_path =
        gufo::testing::ModelPath(
            "flash-next-q4/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
            "QWEN38_FLASH_NEXT_MTP_MODEL")
            .string();
    char* first = first_path.data();
    char* mtp = mtp_path.data();
    if (!first || !*first || !mtp || !*mtp) {
      std::cerr << "QWEN38_FLASH_NEXT_MODEL and QWEN38_FLASH_NEXT_MTP_MODEL "
                   "are not set; skipping\n";
      return 77;
    }
    static char model_flag[] = "--model", mtp_flag[] = "--mtp-model";
    from_env = {argv[0], model_flag, first, mtp_flag, mtp, argv[1]};
    argc = 6;
    argv = from_env.data();
  }
  const bool guard_only =
      argc == 6 && std::string_view(argv[5]) == "--guard-only";
  const bool image_only =
      argc == 6 && std::string_view(argv[5]) == "--image-only";
  const bool in_pass_only =
      argc == 6 && std::string_view(argv[5]) == "--in-pass-only";
  const bool policy_only =
      argc == 6 && std::string_view(argv[5]) == "--policy-only";
  const bool reuse_only =
      argc == 6 && std::string_view(argv[5]) == "--reuse-only";
  const bool yarn_only =
      argc == 6 && std::string_view(argv[5]) == "--yarn-only";
  if ((argc != 5 && !guard_only && !image_only && !in_pass_only &&
       !policy_only && !reuse_only && !yarn_only) ||
      std::string_view(argv[1]) != "--model" ||
      std::string_view(argv[3]) != "--mtp-model") {
    std::cerr << "Usage: continuation_adapter_test --model FIRST.gguf "
                 "--mtp-model MTP.gguf "
                 "[--guard-only|--image-only|--in-pass-only|--policy-only|"
                 "--reuse-only|--yarn-only]\n";
    return 77;
  }
  try {
    std::string error;
    if (yarn_only) {
      // The fractional ceiling is the common shape: --context 409600 is 1.5625.
      const qfn::RopeScaling yarn{.factor = 2.5F, .original_context = 2048};
      {
        auto model = qfn::Model::Load(
            argv[2],
            qwen38_flash_next_test::FlashNext({.max_context = kYarnContext,
                                               .mtp_model_path = argv[4],
                                               .rope_scaling = yarn}),
            &error);
        Require(bool(model), error);
        CheckDynamicYarn(model, false);
        CheckDynamicYarn(model, true);
        CheckDynamicYarnWidths(model);
      }
      // Served without a drafter, as autoregressive serving loads it.
      auto model = qfn::Model::Load(
          argv[2],
          qwen38_flash_next_test::FlashNext(
              {.max_context = kYarnContext, .rope_scaling = yarn}),
          &error);
      Require(bool(model), error);
      CheckDynamicYarnForcedSpan(model);
      return 0;
    }
    auto model =
        qfn::Model::Load(argv[2],
                         qwen38_flash_next_test::FlashNext(
                             {.max_context = 16384, .mtp_model_path = argv[4]}),
                         &error);
    Require(bool(model), error);
    if (policy_only) {
      CheckLearnedDraftPolicy(model);
      return 0;
    }
    if (reuse_only) {
      CheckSlotReuse(model, false);
      CheckSlotReuse(model, true);
      return 0;
    }
    const auto pattern = model->Tokenize(
        "The quick brown fox jumps over the lazy dog. Strix Halo executes this "
        "deterministic benchmark sequence. ");
    Require(!pattern.empty(), "empty prompt pattern");
    std::vector<std::int32_t> prompt(10000);
    for (std::size_t i = 0; i < prompt.size(); ++i)
      prompt[i] = pattern[i % pattern.size()];
    // The repeated prefix can accept every draft. End the
    // sampled boundary with real code generation to exercise rejection and
    // residual replay as well as the long recurrent/KV state.
    namespace qt = gufo::tokenization;
    const std::array messages{
        qt::ChatMessage{qt::ChatRole::kUser,
                        "Write a Python LRU cache implementation with get, "
                        "put, eviction and tests. Explain the edge cases."}};
    const auto sampled_tail = qt::QwenChatTemplate::RenderAndTokenize(
        model->tokenizer(), messages, {.enable_thinking = false}, &error);
    Require(sampled_tail && sampled_tail->size() < 8203, error);
    std::copy(sampled_tail->begin(), sampled_tail->end(),
              prompt.begin() + 8203 - sampled_tail->size());
    if (!image_only && !guard_only) {
      // Before any capture commits the in-pass checkpoint arena: without
      // device headroom for it, the consumer reads the live session at a
      // pass split at the boundary (#937).
      struct Unlimit {
        ~Unlimit() {
          LimitReportedDeviceFree(std::numeric_limits<std::size_t>::max());
        }
      } unlimit;
      LimitReportedDeviceFree(0);
      std::cout << "device exhaustion:\n";
      CheckInPass(model, false, prompt);
      CheckInPass(model, true, prompt);
      // Each boundary then ends a pass of its own.
      CheckInPassMany(model, false, prompt, false);
      CheckInPassMany(model, true, prompt, false);
    }
    if (!image_only && !in_pass_only) {
      CheckTransferAndGuardLifetime(model, false, prompt);
      CheckTransferAndGuardLifetime(model, true, prompt);
    }
    if (guard_only)
      return 0;
    if (!image_only) {
      CheckInPass(model, false, prompt);
      CheckInPass(model, true, prompt);
      CheckInPassMany(model, false, prompt);
      CheckInPassMany(model, true, prompt);
    }
    if (in_pass_only)
      return 0;
    if (!image_only) {
      Check(model, false, prompt);
      Check(model, true, prompt);
      CheckLearnedDraftPolicy(model);
      CheckSlotReuse(model, false);
      CheckSlotReuse(model, true);
    }
    CheckImages(model, false);
    CheckImages(model, true);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
