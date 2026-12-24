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
// Minimum prompt tokens for two-lane overlapped ForwardPair. Splitting 512
// into two 256-row lanes doubles launch overhead and regresses short prompts.
constexpr std::uint32_t kMinPairRows = 768;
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
  peer_block_out_ = lane.peer_block_out;
  sp_reduce_scatter_ = lane.sp_active;
  sp_force_f16_shexp_ = lane.sp_active;
}

void Executor::LeaveLane(PairLane& lane) const {
  lane.inject_parts = inject_parts_;
  lane.res16_ok = res16_ok_;
  lane.res16_live = res16_live_;
  lane.peer_block_out = peer_block_out_;
  peer_block_out_ = nullptr;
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
      if (lane.sp_ready) {
        lane.sp_ready = false;
      } else {
        if (!MixerInput(l, il, n, lane.normed, lane.sparse, error_msg))
          return false;
      }
      if (dflash2() && lane.is_tail)
        CaptureDflash(il, s_.res, s_.mixed, n, true, {});
      if (!lane.sp_active && lane.sp_eligible && il >= lane.sp_start_layer &&
          l.mixer_split) {
        lane.sp_active = true;
        sp_reduce_scatter_ = true;
        sp_force_f16_shexp_ = true;
      }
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
    } else if (lane.sp_ready) {
      lane.sp_ready = false;
      if (!Moe(l, s_.mixed, s_.block_out, n, error_msg))
        return false;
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
  const bool mixer_sum = lane.part % 2 != 0;
  const std::uint32_t il = mixer_sum ? lane.part / 2 : lane.part / 2 - 1;
  if (lane.sp_active) {
    const std::uint32_t r0 = lane.rows / 2;
    const std::uint32_t r1 = lane.rows - r0;
    const std::uint32_t rank = model_->tp_rank();
    const std::uint32_t my_off = rank == 0 ? 0U : r0;
    const std::uint32_t my_rows = rank == 0 ? r0 : r1;
    const std::uint32_t peer_off = rank == 0 ? r0 : 0U;
    const std::uint32_t xfer_rows = r1;  // symmetric across ranks for odd rows
    const std::size_t hc_dim = c.HcDim();
    const std::size_t hidden = c.hidden_size;
    const std::size_t x_stride = HalfStride(hidden);
    const std::size_t xfer_bytes =
        std::size_t{xfer_rows} * hidden * sizeof(float);
    const float* peer = options_.finish_reduce_peer(
        s_.block_out + std::size_t{peer_off} * hidden, xfer_bytes, stream_,
        error_msg);
    if (peer == nullptr)
      return false;

    // Build a view over this rank's owned half of residual, inject, block_out,
    // and x_half. Both ranks process half the tokens.
    Scratch sub = s_;
    sub.res = s_.res + std::size_t{my_off} * hc_dim;
    sub.res16 =
        s_.res16 != nullptr ? s_.res16 + std::size_t{my_off} * hc_dim : nullptr;
    sub.inject = s_.inject + std::size_t{my_off} * c.hc_count * inject_parts_;
    sub.block_out = s_.block_out + std::size_t{my_off} * hidden;
    sub.x_half =
        static_cast<__half*>(s_.x_half) + std::size_t{my_off} * x_stride;

    if (!mixer_sum && il + 1 == c.num_layers) {
      // Final layer FFN combine -> produces final F32 residual on our half.
      UseScratch(sub);
      peer_block_out_ = peer;
      res16_ok_ = false;
      Combine(sub.res, nullptr, my_rows, nullptr, nullptr);
      UseScratch(lane.scratch);
      lane.normed = false;
      lane.gather_pending = false;
      return true;
    }

    const auto& layers = model_->layers();
    const std::uint32_t next_il = mixer_sum ? il : il + 1;
    const DeviceMixer& next_hc =
        mixer_sum ? layers[il].hc_ffn : layers[next_il].hc_attn;
    res16_ok_ = options_.bf16_prefill_residual && s_.res16 != nullptr &&
                wide_mixer_ && next_il + 1 < c.num_layers;
    const bool direct_peer =
        lane.peer_x_half != nullptr && options_.sp_signal && options_.sp_wait;
    UseScratch(sub);
    peer_block_out_ = peer;
    Combine(sub.res, next_hc.norm.f32(), my_rows, InjectWeights(next_hc),
            &next_hc);
    peer_mixed_half_ = direct_peer
                           ? (lane.peer_x_half + std::size_t{my_off} * x_stride)
                           : nullptr;
    const bool ok =
        HcMix(next_hc, sub.res, true, sub.mixed, sub.inject, my_rows, error_msg,
              /*half_only=*/true, /*no_f32=*/true);
    peer_mixed_half_ = nullptr;
    UseScratch(lane.scratch);
    if (!ok)
      return false;

    if (direct_peer) {
      // HcMixF16Gemm already streamed our F16 half straight into peer's
      // s_.x_half over P2P IPC; publish with a 1-thread system release.
      lane.gather_seq = ++sp_seq_;
      if (!options_.sp_signal(lane.gather_seq, stream_, error_msg))
        return false;
    } else {
      // Fallback over staging window (e.g. non-IPC transport).
      auto* my_xhalf = reinterpret_cast<float*>(
          static_cast<__half*>(s_.x_half) + std::size_t{my_off} * x_stride);
      const std::size_t xhalf_bytes =
          std::size_t{xfer_rows} * x_stride * sizeof(__half);
      if (!options_.start_reduce(my_xhalf, xhalf_bytes, stream_, error_msg))
        return false;
      lane.gather_seq = 0;
    }
    lane.gather_pending = true;
    lane.sp_ready = true;
    lane.normed = false;
    return true;
  }
  const float* norm =
      mixer_sum ? model_->layers()[il].hc_ffn.norm.f32() : NextNorm(il);
  // Fuse AddPeerPartial directly into HcCombineF16 whenever the immediately
  // following Combine takes the HcCombineF16Vec4 path.
  const bool can_fuse_peer =
      options_.finish_reduce_peer && wide_mixer_ && MatrixRows(lane.rows) &&
      norm != nullptr && pass_lora_ == nullptr && c.hc_count == 4 &&
      c.hidden_size % 128 == 0 && c.hidden_size <= kMaxKnownHidden;
  const std::size_t bytes =
      std::size_t{lane.rows} * c.hidden_size * sizeof(float);
  if (can_fuse_peer) {
    const float* peer =
        options_.finish_reduce_peer(s_.block_out, bytes, stream_, error_msg);
    if (peer == nullptr)
      return false;
    peer_block_out_ = peer;
  } else {
    if (!options_.finish_reduce(s_.block_out, bytes, stream_, error_msg))
      return false;
  }
  if (mixer_sum)
    return true;  // FfnOutput's Combine consumes peer_block_out_ immediately
  const DeviceMixer* next =
      il + 1 < c.num_layers ? &model_->layers()[il + 1].hc_attn : nullptr;
  Combine(s_.res, norm, lane.rows,
          norm != nullptr ? InjectWeights(*next) : nullptr, next);
  lane.normed = norm != nullptr;
  return true;
}

bool Executor::FinishLaneSpGather(PairLane& lane,
                                  std::string* error_msg) const {
  const Config& c = config();
  lane.gather_pending = false;
  const std::size_t hidden = c.hidden_size;
  const std::size_t x_stride = HalfStride(hidden);
  if (lane.gather_seq != 0) {
    const std::uint64_t seq = std::exchange(lane.gather_seq, 0);
    if (!options_.sp_wait(seq, stream_, error_msg))
      return false;
  } else {
    const std::uint32_t r0 = lane.rows / 2;
    const std::uint32_t r1 = lane.rows - r0;
    const std::uint32_t rank = model_->tp_rank();
    const std::uint32_t my_off = rank == 0 ? 0U : r0;
    const std::uint32_t peer_off = rank == 0 ? r0 : 0U;
    const std::uint32_t peer_rows = rank == 0 ? r1 : r0;
    auto* my_xhalf = reinterpret_cast<float*>(static_cast<__half*>(s_.x_half) +
                                              std::size_t{my_off} * x_stride);
    auto* peer_xhalf_dst =
        static_cast<__half*>(s_.x_half) + std::size_t{peer_off} * x_stride;
    const std::size_t xfer_bytes = std::size_t{r1} * x_stride * sizeof(__half);
    const std::size_t copy_bytes =
        std::size_t{peer_rows} * x_stride * sizeof(__half);
    const float* peer_src =
        options_.finish_reduce_peer(my_xhalf, xfer_bytes, stream_, error_msg);
    if (peer_src == nullptr)
      return false;
    if (!Check(hipMemcpyAsync(peer_xhalf_dst, peer_src, copy_bytes,
                              hipMemcpyDeviceToDevice, stream_),
               "SP-HC x_half gather copy", error_msg))
      return false;
  }
  half_src_ = s_.mixed;
  half_rows_ = lane.rows;
  half_cols_ = c.hidden_size;
  half_stride_ = x_stride;
  half_bf16_ = false;
  q8t_src_ = nullptr;
  // Attention layers' indexer_k / indexer_q and DFlash2 kMixedRead capture
  // read F32 `s_.mixed`. Expanding gathered F16 `s_.x_half` is lossless.
  if (lane.part % 2 == 0 && lane.part / 2 < c.num_layers &&
      (!model_->layers()[lane.part / 2].linear ||
       (lane.is_tail && options_.dflash2_mixed &&
        DflashLayer(lane.part / 2)))) {
    ExpandHalfToF32(static_cast<const __half*>(s_.x_half), s_.mixed, lane.rows,
                    hidden, x_stride, stream_);
  }
  return true;
}

bool Executor::ForwardPair(Session& session,
                           std::span<const std::int32_t> tokens,
                           std::uint32_t lead, std::uint32_t n_logits,
                           float* logits, std::string* error_msg) const {
  (void)hipSetDevice(device_);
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
    lane.peer_x_half = peer_x_half_[i];
    lane.is_tail = (i + 1 == lanes.size());
  }
  {
    Scratch& s = lanes[1].scratch;
    s.tokens = pair_.scratch.tokens;
    s.res = pair_.scratch.res;
    s.res16 = pair_.scratch.res16;
    s.inject = pair_.scratch.inject;
    s.block_out = pair_.scratch.block_out;
    if (pair_.scratch.x_half != nullptr)
      s.x_half = pair_.scratch.x_half;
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

  const std::uint32_t sp_start =
      c.ple_layer > 0 ? static_cast<std::uint32_t>(c.ple_layer) : 0U;
  const bool sp_hc =
      options_.start_reduce && options_.finish_reduce_peer &&
      options_.all_gather && wide_mixer_ && default_stages_ &&
      pass_lora_ == nullptr && (!dflash2() || options_.dflash2_mixed) &&
      pair_.scratch.x_half != nullptr && c.hc_count == 4 &&
      c.hidden_size % 128 == 0 && c.hidden_size <= kMaxKnownHidden &&
      (session.mtp_enabled_ || n_logits <= lanes[1].rows - lanes[1].rows / 2) &&
      lanes[0].rows >= 256 && lanes[1].rows >= 256 &&
      sp_start + 1 < c.num_layers;
  for (PairLane& lane : lanes) {
    lane.sp_eligible = sp_hc;
    lane.sp_start_layer = sp_start;
  }

  struct Scope {
    const Executor* executor;
    const Scratch& base;
    ~Scope() {
      executor->pair_sums_ = false;
      executor->sp_reduce_scatter_ = false;
      executor->sp_force_f16_shexp_ = false;
      executor->res16_ok_ = false;
      executor->res16_live_ = false;
      executor->peer_block_out_ = nullptr;
      executor->peer_mixed_half_ = nullptr;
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
    LeaveLane(lane);
  }
  // Align both GPUs before Layer 0 so start skew or idle clock ramp-up never
  // locks the 2-lane pipeline into an anti-phase oscillation.
  if (options_.tp_barrier && !options_.tp_barrier(stream_, error_msg)) {
    return false;
  }
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    PairLane& lane = lanes[i];
    EnterLane(lane);
    if (!AdvanceLane(session, lane, error_msg))
      return false;
    LeaveLane(lane);
  }
  while (lanes[0].pending || lanes[1].pending || lanes[0].gather_pending ||
         lanes[1].gather_pending) {
    for (PairLane& lane : lanes) {
      if (lane.pending) {
        EnterLane(lane);
        if (!FinishLaneSum(lane, error_msg))
          return false;
        if (!lane.gather_pending && !AdvanceLane(session, lane, error_msg))
          return false;
        LeaveLane(lane);
      } else if (lane.gather_pending) {
        EnterLane(lane);
        if (!FinishLaneSpGather(lane, error_msg) ||
            !AdvanceLane(session, lane, error_msg))
          return false;
        LeaveLane(lane);
      }
    }
  }
  pair_sums_ = false;
  sp_reduce_scatter_ = false;
  sp_force_f16_shexp_ = false;
  if (dflash2()) {
    for (std::uint32_t i = 0; i < dflash_last_[1].count; ++i)
      dflash_last_[1].ranges[i].first += lead;
  }

  const std::size_t hc_dim = c.HcDim();
  if (lanes[0].sp_active && session.mtp_enabled_) {
    // MTP draft catch-up needs both lanes' full final residual on both ranks.
    // Exchange each lane's owned half in <=8 MiB chunks.
    const std::uint32_t rank = model_->tp_rank();
    const std::uint32_t chunk_rows = std::max<std::uint32_t>(
        1U, static_cast<std::uint32_t>((std::size_t{8} << 20) /
                                       (hc_dim * sizeof(float))));
    for (PairLane& lane : lanes) {
      const std::uint32_t r0 = lane.rows / 2;
      const std::uint32_t r1 = lane.rows - r0;
      const std::uint32_t my_off = rank == 0 ? 0U : r0;
      const std::uint32_t peer_off = rank == 0 ? r0 : 0U;
      const std::uint32_t peer_rows = rank == 0 ? r1 : r0;
      for (std::uint32_t off = 0; off < r1; off += chunk_rows) {
        const std::uint32_t xfer = std::min(chunk_rows, r1 - off);
        const std::size_t xfer_bytes =
            std::size_t{xfer} * hc_dim * sizeof(float);
        float* my_ptr = lane.scratch.res + std::size_t{my_off + off} * hc_dim;
        if (!options_.start_reduce(my_ptr, xfer_bytes, stream_, error_msg))
          return false;
        const float* peer_src =
            options_.finish_reduce_peer(my_ptr, xfer_bytes, stream_, error_msg);
        if (peer_src == nullptr)
          return false;
        if (off < peer_rows) {
          const std::uint32_t copy_rows = std::min(chunk_rows, peer_rows - off);
          const std::size_t copy_bytes =
              std::size_t{copy_rows} * hc_dim * sizeof(float);
          float* peer_dst =
              lane.scratch.res + std::size_t{peer_off + off} * hc_dim;
          if (!Check(hipMemcpyAsync(peer_dst, peer_src, copy_bytes,
                                    hipMemcpyDeviceToDevice, stream_),
                     "SP-HC final res gather", error_msg))
            return false;
        }
      }
    }
  }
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
    if (lanes[1].sp_active && !session.mtp_enabled_) {
      // Rank 1 computed the final residual rows at the tail of lanes[1].
      // Exchange those n_logits rows so both ranks evaluate hc_head + output
      // identically.
      float* tail_res = s_.res + std::size_t{lanes[1].rows - n_logits} * hc_dim;
      const std::size_t tail_bytes =
          std::size_t{n_logits} * hc_dim * sizeof(float);
      const bool ok = model_->tp_rank() == 1
                          ? options_.all_gather(tail_res, s_.block_out,
                                                tail_bytes, stream_, error_msg)
                          : options_.all_gather(s_.block_out, tail_res,
                                                tail_bytes, stream_, error_msg);
      if (!ok)
        return false;
    }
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
