// A speculative pass can keep an interior logit row. Capture must neither
// publish a different row nor change what the live session will sample.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/continuation_adapter.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/support/model_path.hpp"

namespace cache = gufo::cache;
namespace q = gufo::models::qwen4exp;
namespace sampling = gufo::sampling;

namespace {
constexpr std::uint32_t kContext = 384;

void Require(bool ok, const std::string& message) {
  if (!ok)
    throw std::runtime_error(message);
}

// The test materializes each component before allowing another mutation.
struct Guard final : cache::MutationGuard {
  void BeforeOverwrite(cache::ComponentId, cache::Rows, cache::Rows) override {}
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
};

void Wait(cache::Completion done) {
  Require(done.Wait() == cache::TransferResult::kSucceeded, "transfer failed");
}

void Restore(q::ContinuationAdapter& adapter, cache::Slot& from,
             cache::Slot& to, gufo::hip::TransferPool& streams) {
  const auto positions = adapter.Positions(from);
  adapter.BeginRestore(to, positions);
  std::vector<std::byte> bytes;
  for (const auto& component : adapter.Components()) {
    const auto id = component.id;
    const auto rows = positions[id.value - 1].valid_rows;
    bytes.resize(component.row_bytes ? rows * component.row_bytes
                                     : component.state_bytes);
    if (bytes.empty())
      continue;
    auto out = streams.TryAcquire();
    auto in = streams.TryAcquire();
    Require(out && in, "no checkpoint streams");
    if (component.row_bytes) {
      Wait(adapter.CopyRowsOut(from, id, 0, rows, bytes, *out));
      Wait(adapter.CopyRowsIn(to, id, 0, rows, bytes, *in));
    } else {
      Wait(adapter.CapturePrivate(from, id, bytes, *out));
      Wait(adapter.LoadPrivate(to, id, bytes, *in));
    }
  }
  Require(adapter.Validate(to, positions), "checkpoint rejected");
}

sampling::SamplerState Greedy(const q::Session& session) {
  const auto ids = session.Tokens();
  sampling::SamplingConfig config;
  config.temperature = 0.0F;
  return sampling::SamplerState(
      config, std::vector<sampling::TokenId>(ids.begin(), ids.end()));
}

// Planning explicitly keeps the original MTP widths. At a YaRN transition
// even an accepted draft can see a different rotation if it moves to the
// previous step. Exercise the boundary without a 262k-token fixture.
void CheckYarnBoundary(const std::shared_ptr<q::Model>& model) {
  const auto mode = gufo::core::SessionMode::kSpeculative;
  std::string error;
  auto live = model->CreateSession(mode, kContext, &error);
  auto planned = model->CreateSession(mode, kContext, &error);
  Require(live && planned, error);
  // Three first-draft misses, followed by a match on UD-Q4_K_XL. A two-row
  // pass at position 107 ends at level one; the next step uses level two.
  const auto prompt = model->Tokenize(
      "Continue the sequence. Use only numbers, no explanation:\n"
      "153, 560, 254, 202, 404, 860, 603, 600, 851, 389, 181, 227, 527, "
      "114, 922, 50, 399, 35, 892, 69, 467, 152, 91");
  Require(prompt.size() >= 104, "short boundary fixture");
  const auto prefix = std::span(prompt).first(104);
  Require(live->Sync(prefix, &error) && planned->Sync(prefix, &error), error);
  auto sampler = Greedy(*live);
  auto reference = Greedy(*planned);
  while (live->Position() < 112) {
    q::Session::DecodeResult step;
    Require(live->DecodeStep(2, sampler, &step, &error, false), error);
    Require(!step.tokens.empty(), "empty boundary step");
    while (planned->Position() < live->Position()) {
      const auto drafts = planned->PlanDecode(2, reference);
      q::Session::DecodeResult control;
      Require(drafts && planned->DecodeStep(2, reference, &control, &error,
                                            false, 1, drafts),
              error);
      Require(!control.tokens.empty(), "empty planned step");
    }
    Require(std::ranges::equal(live->Tokens(), planned->Tokens()) &&
                std::ranges::equal(std::as_bytes(live->Logits()),
                                   std::as_bytes(planned->Logits())),
            "solo MTP changed the target row across a YaRN boundary");
  }
}

void Check(const std::shared_ptr<q::Model>& model) {
  const auto mode = gufo::core::SessionMode::kSpeculative;
  q::ContinuationAdapter adapter(model, mode, kContext, {'m', 't', 'p'});
  const q::ContinuationLayout layout(model->config(), true, kContext,
                                     q::kMaxMtpDraftTokens + 1);
  const auto parts = layout.Components();
  const auto logits = std::ranges::find(parts, q::ContinuationPart::kLogits,
                                        &q::ContinuationComponent::part);
  Require(logits != parts.end(), "missing logits component");
  Guard guard;
  auto source = adapter.CreateSlot(guard);
  auto destination = adapter.CreateSlot(guard);
  auto& session = adapter.GetSession(*source);
  gufo::hip::TransferPool streams(2);
  const auto pattern = model->Tokenize(
      "The quick brown fox jumps over the lazy dog. Strix Halo executes this "
      "deterministic benchmark sequence. ");
  Require(!pattern.empty(), "empty prompt");
  std::vector<std::int32_t> prompt(256);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = pattern[i % pattern.size()];
  // Drafts of the repeated sentence are kept whole. Those of prose are cut:
  // their chains end by the head's own estimate, which is sometimes wrong.
  const auto prose = model->Tokenize(
      "The history of the lighthouse begins in 1782, when the harbour master "
      "wrote a long letter to the council. In it he complained that");
  std::string error;
  Require(session.Sync(prompt, &error), error);
  auto sampler = Greedy(session);
  std::vector<std::byte> expected(session.Logits().size_bytes());
  std::vector<std::byte> captured(expected.size());
  Require(expected.size() == logits->descriptor.state_bytes, "vocabulary size");
  const auto matches = [&](const q::Session& s) {
    return std::ranges::equal(std::as_bytes(s.Logits()), expected);
  };
  const auto restore = [&] {
    Restore(adapter, *source, *destination, streams);
    const auto& restored = adapter.GetSession(*destination);
    Require(matches(session) && matches(restored) &&
                std::ranges::equal(session.Tokens(), restored.Tokens()),
            "checkpoint changed the frontier");
  };
  bool partial = false, full = false;
  const auto step_and_capture = [&](int budget) {
    q::Session::DecodeResult step;
    const auto before = session.Statistics();
    Require(session.DecodeStep(budget, sampler, &step, &error, false), error);
    Require(!step.tokens.empty(), "premature end of context");
    const auto drafts = session.Statistics().drafted - before.drafted;
    const auto accepted = session.Statistics().accepted - before.accepted;
    const bool cut = accepted > 0 && accepted < drafts;
    full |= accepted > 0 && accepted == drafts;
    // Own the oracle before the first capture. A span into the session or a
    // comparison of two post-capture rows can hide corruption of both.
    Require(session.Logits().size_bytes() == expected.size(), "missing row");
    std::memcpy(expected.data(), session.Logits().data(), expected.size());
    std::ranges::transform(expected, captured.begin(),
                           [](std::byte b) { return ~b; });
    const auto split = expected.size() / 2 + 37;
    auto buffer = std::span(captured);
    for (auto piece : {buffer.subspan(split), buffer.first(split)}) {
      auto stream = streams.TryAcquire();
      Require(bool(stream), "no capture stream");
      const auto offset = piece.data() - buffer.data();
      Wait(adapter.CapturePrivatePiece(*source, logits->descriptor.id, offset,
                                       piece, *stream));
      Require(matches(session), "capture changed live logits");
    }
    Require(captured == expected, "checkpoint contains the wrong logit row");
    if (cut && !partial)
      restore();
    partial |= cut;
  };
  for (const auto budget : {16, 16, 16, 16, 16, 16, 3, 2, 1, 4, 8})
    step_and_capture(budget);
  Require(full, "no draft was kept whole");
  Require(session.Sync(prose, &error), error);
  sampler = Greedy(session);
  for (int step = 0; step < 48; ++step)
    step_and_capture(16);
  Require(partial, "no draft was cut");
  restore();
  auto& restored = adapter.GetSession(*destination);
  // Reusing a prefix starts a new request on both slots. The live request's
  // copy-width history is deliberately not part of a component checkpoint.
  const auto resume = [&](q::Session& s) {
    s.ResetDraftPolicy();
    auto next = Greedy(s);
    q::Session::DecodeResult result;
    Require(s.DecodeStep(16, next, &result, &error, false), error);
    Require(!result.tokens.empty(), "empty continuation");
    return result;
  };
  const auto before = session.Statistics();
  const auto live = resume(session);
  const auto replay = resume(restored);
  Require(live.tokens == replay.tokens && live.stop == replay.stop &&
              session.Statistics().drafted - before.drafted ==
                  restored.Statistics().drafted &&
              session.Statistics().accepted - before.accepted ==
                  restored.Statistics().accepted &&
              std::ranges::equal(std::as_bytes(session.Logits()),
                                 std::as_bytes(restored.Logits())),
          "restored continuation differs");
}
}  // namespace

int main() {
  // The first shard also holds the built-in draft head.
  constexpr const char* kStored =
      "qwen4-35b-a3b-q4/UD-Q4_K_XL/"
      "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
  const std::string path =
      gufo::testing::ModelPath(kStored, "QWEN4_35B_A3B_MODEL").string();
  const std::string draft =
      gufo::testing::ModelPath(kStored, "QWEN4_35B_A3B_MTP_MODEL").string();
  if (path.empty() || draft.empty()) {
    std::cerr << "neither GUFO_MODELS_DIR nor QWEN4_35B_A3B_MODEL and "
                 "QWEN4_35B_A3B_MTP_MODEL name the model; skipping\n";
    return 77;
  }
  try {
    q::ModelOptions options;
    options.max_context = kContext;
    options.mtp_model_path = draft;
    options.decode_concurrency = 2;
    options.traits = &gufo::models::qwen4_35b_a3b::Traits();
    options.ops = &gufo::models::qwen4_35b_a3b::rocm::Ops();
    std::string error;
    auto model = q::Model::Load(path, options, &error);
    Require(bool(model), error);
    Check(model);
    model.reset();
    options.rope_scaling =
        q::RopeScaling{.factor = 2.0F, .original_context = 110};
    model = q::Model::Load(path, options, &error);
    Require(bool(model), error);
    CheckYarnBoundary(model);
    std::cout << "MTP frontier capture and restore: PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
