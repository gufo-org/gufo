#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {
// Two batches of fewer rows lose more to their narrower kernels than the
// overlap hides.
constexpr std::uint32_t kMinPairRows = 384;
// Prompt kernels tile their rows by 128 (WMMA experts and attention).
constexpr std::uint32_t kPairTile = 128;
}  // namespace

std::uint32_t Executor::PairLead(std::uint32_t position,
                                 std::uint32_t tokens) const noexcept {
  if (pair_.scratch.res == nullptr || tokens < kMinPairRows)
    return 0;
  const std::uint32_t half =
      (tokens / 2 + kPairTile - 1) / kPairTile * kPairTile;
  const std::uint32_t lead =
      half - (position + half) % std::max(config().compress_ratio, 1U);
  return lead <= narrow_batch_ && tokens - lead <= narrow_batch_ ? lead : 0;
}

void Executor::EnterLane(const PairLane& lane) const {
  UseScratch(lane.scratch);
  inject_parts_ = lane.inject_parts;
  inject_fused_ = nullptr;
  res16_ok_ = lane.res16_ok;
  res16_live_ = lane.res16_live;
}

void Executor::LeaveLane(PairLane& lane) const {
  lane.inject_parts = inject_parts_;
  lane.res16_ok = res16_ok_;
  lane.res16_live = res16_live_;
}

bool Executor::AdvanceLane(Session& session, PairLane& lane,
                           std::string* error_msg) const {
  const Config& c = config();
  const auto& layers = model_->layers();
  const std::uint32_t n = lane.rows;
  while (lane.part < 2 * c.num_layers) {
    const std::uint32_t il = lane.part / 2;
    const DeviceLayer& l = layers[il];
    const bool mixer = lane.part++ % 2 == 0;
    if (mixer) {
      if (!session.CheckCancellation(error_msg))
        return false;
      if (il + 1 == c.num_layers || c.IsPleLayer(il))
        EnsureRes32(n);
      res16_ok_ = options_.bf16_prefill_residual && s_.res16 != nullptr &&
                  wide_mixer_ && il + 1 < c.num_layers;
      // The first lane waits for the table rows of both.
      if (c.IsPleLayer(il) && !Ple(l, session, n, s_.res, false, error_msg,
                                   lane.start_pos != session.position_))
        return false;
      if (!MixerInput(l, il, n, lane.normed, lane.sparse, error_msg))
        return false;
      if (dflash2() && lane.is_tail)
        CaptureDflash(il, s_.res, s_.mixed, n, true, {});
      if (l.linear
              ? !LinearAttention(l, session.linear_[il], s_.mixed, s_.block_out,
                                 n, false, error_msg)
              : !Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                           &lane.control->position, &lane.control->blocks,
                           lane.start_pos, lane.pool_grid, session.max_context_,
                           lane.sparse, error_msg))
        return false;
      // A mixer both ranks hold whole has no sum.
      if (!l.mixer_split)
        continue;
    } else if (!FfnOutput(l, n, false, error_msg)) {
      return false;
    }
    if (res_deferred_ || moe_pending_ || moe_vec_pending_) {
      AssignError(error_msg, "a paired batch left deferred work at its sum");
      return false;
    }
    lane.pending = true;
    return true;
  }
  return true;
}

bool Executor::FinishLaneSum(PairLane& lane, std::string* error_msg) const {
  const Config& c = config();
  lane.pending = false;
  if (!options_.finish_reduce(
          s_.block_out, std::size_t{lane.rows} * c.hidden_size * sizeof(float),
          stream_, error_msg))
    return false;
  if (lane.part % 2 != 0)
    return true;  // the mixer's sum: the FFN follows
  const std::uint32_t il = lane.part / 2 - 1;
  const float* norm = NextNorm(il);
  const DeviceMixer* next =
      il + 1 < c.num_layers ? &model_->layers()[il + 1].hc_attn : nullptr;
  Combine(s_.res, norm, lane.rows,
          norm != nullptr ? InjectWeights(*next) : nullptr, next);
  lane.normed = norm != nullptr;
  return true;
}

bool Executor::ForwardPair(Session& session,
                           std::span<const std::int32_t> tokens,
                           std::uint32_t lead, std::uint32_t n_logits,
                           float* logits, std::string* error_msg) const {
  // The lanes' parts alternate on one stream:
  //
  //   A0 B0 | A1 B1 | A2 B2 | ...
  //
  // where part k of a layer ends by starting a sum, and part k + 1 begins by
  // finishing it. A's sum crosses the link while B computes the same part,
  // and B's while A computes its next one. B's part of a layer reads the
  // state A's wrote there (K/V, recurrent state, pooled blocks), as the
  // second of two passes would.
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  const std::uint32_t start = session.position_;
  const Scratch base = s_;
  std::array<PairLane, 2> lanes;
  std::uint32_t blocks = session.blocks_;
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    PairLane& lane = lanes[i];
    lane.scratch = base;
    lane.rows = i == 0 ? lead : n - lead;
    lane.start_pos = i == 0 ? start : start + lead;
    const std::uint32_t end = lane.start_pos + lane.rows;
    lane.sparse = c.compress_ratio > 0 && end > c.indexer_top_k;
    lane.blocks = blocks;
    lane.complete = c.compress_ratio > 0 ? end / c.compress_ratio : blocks;
    lane.pool_grid = lane.complete - lane.blocks;
    blocks = lane.complete;
    lane.control = i == 0 ? session.control_ : pair_.control;
    lane.is_tail = i == 1;
  }
  {
    Scratch& s = lanes[1].scratch;
    s.tokens = pair_.scratch.tokens;
    s.res = pair_.scratch.res;
    s.res16 = pair_.scratch.res16;
    s.inject = pair_.scratch.inject;
    s.block_out = pair_.scratch.block_out;
    // The views CarveRowScratch makes of those buffers follow them.
    if (has_mtp())
      s.mtp_res = s.res;
    if (c.ple_layer >= 0) {
      s.ple_value = s.block_out;
      s.ple_emb += std::size_t{lead} * c.PleEmbeddingDim();
    }
  }
  control_host_[1] = control_host_[0];
  control_host_[1].position = lanes[1].start_pos;
  control_host_[1].blocks = lanes[1].blocks;

  struct Scope {
    const Executor* executor;
    const Scratch& base;
    ~Scope() {
      executor->pair_sums_ = false;
      executor->res16_ok_ = false;
      executor->res16_live_ = false;
      executor->UseScratch(base);
    }
  } scope{this, base};
  UseYarn(session);
  pair_sums_ = true;
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    PairLane& lane = lanes[i];
    EnterLane(lane);
    if (!Check(hipMemcpyAsync(i == 0 ? session.control_ : pair_.control,
                              &control_host_[i], sizeof(Session::Control),
                              hipMemcpyHostToDevice, stream_),
               "control upload", error_msg) ||
        !Check(hipMemcpyAsync(s_.tokens, tokens_host_ + (i == 0 ? 0 : lead),
                              lane.rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               "token upload", error_msg))
      return false;
    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                s_.tokens, s_.res, lane.rows, c.hidden_size, c.hc_count,
                stream_);
    session.vision_input_.Inject(s_.res, lane.start_pos, lane.rows,
                                 c.hidden_size, c.hc_count, stream_);
    if (!AdvanceLane(session, lane, error_msg))
      return false;
    LeaveLane(lane);
  }
  while (lanes[0].pending || lanes[1].pending) {
    for (PairLane& lane : lanes) {
      if (!lane.pending)
        continue;
      EnterLane(lane);
      if (!FinishLaneSum(lane, error_msg) ||
          !AdvanceLane(session, lane, error_msg))
        return false;
      LeaveLane(lane);
    }
  }
  pair_sums_ = false;
  if (dflash2()) {
    for (std::uint32_t i = 0; i < dflash_last_[1].count; ++i)
      dflash_last_[1].ranges[i].first += lead;
  }

  const std::size_t hc_dim = c.HcDim();
  // The draft block reads each batch's last rows: the first's for the token
  // that begins the second, then the second's for the next pass.
  const auto keep_hidden = [&](const PairLane& lane) {
    const std::uint32_t kept = std::min(lane.rows, options_.max_speculative);
    return Check(hipMemcpyAsync(
                     session.mtp_.target_hidden,
                     lane.scratch.res + std::size_t{lane.rows - kept} * hc_dim,
                     std::size_t{kept} * hc_dim * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_),
                 "hidden keep", error_msg);
  };
  if (n_logits > 0) {
    PrefillPhase head_phase(false);
    EnterLane(lanes[1]);
    if (!HcMix(model_->hc_head(),
               s_.res + std::size_t{lanes[1].rows - n_logits} * hc_dim, false,
               s_.mixed, nullptr, n_logits, error_msg) ||
        !Dense(model_->output(), s_.mixed, s_.logits, n_logits, error_msg) ||
        (logits != nullptr &&
         !Check(hipMemcpyAsync(
                    logits_host_, s_.logits,
                    std::size_t{n_logits} * c.vocab_size * sizeof(float),
                    hipMemcpyDeviceToHost, stream_),
                "logits download", error_msg)))
      return false;
  }
  if ((session.mtp_enabled_ && !keep_hidden(lanes[0])) ||
      !Drained("forward", error_msg))
    return false;
  if (n_logits > 0 && logits != nullptr)
    std::copy_n(logits_host_, std::size_t{n_logits} * c.vocab_size, logits);

  const auto complete = [&](const PairLane& lane) {
    session.position_ = lane.start_pos + lane.rows;
    session.blocks_ = lane.complete;
    session.spec_base_ = lane.start_pos;
    session.chain_spec_ = false;
  };
  if (!session.mtp_enabled_) {
    complete(lanes[1]);
    return true;
  }
  // The draft block catches up as two passes would leave it: the first
  // batch's known successors, the second's first token from the first's last
  // row, then the second's successors. Its passes are whole on both ranks.
  PrefillPhase draft_phase(false);
  complete(lanes[0]);
  EnterLane(lanes[0]);
  const auto first = tokens.first(lead);
  const auto second = tokens.subspan(lead);
  const auto last_kept =
      static_cast<std::int32_t>(std::min(lead, options_.max_speculative) - 1);
  if (!MtpForward(session, first.subspan(1), 0, {.kv_only = true}, error_msg,
                  s_.res) ||
      !MtpForward(session, second.first(1), last_kept, {.kv_only = true},
                  error_msg) ||
      !keep_hidden(lanes[1]))
    return false;
  complete(lanes[1]);
  EnterLane(lanes[1]);
  return MtpForward(session, second.subspan(1), 0, {.kv_only = true}, error_msg,
                    s_.res);
}

}  // namespace gufo::models::qwen4exp::rocm
