#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <stdexcept>
#include <utility>

#include "src/families/qwen/draft_vocab/draft_vocab.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h"

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr std::uint32_t kBatchSessions = 8;
constexpr std::uint32_t kDecodeRows = 8;
static_assert(kBatchSessions * kDecodeRows <=
              hip::kLoraScratchFloats / hip::kLowRankMaxRank);
static_assert(kBatchSessions * kDecodeRows <= Executor::kHookParkedRows,
              "a batched decode inside a layer hook must fit the parked rows");

bool BatchUnpaddedQ8(std::uint32_t k) noexcept {
  return k % 32 == 0 &&
         qwen4exp_mmq_q8_1_bytes(1, static_cast<int>(k)) == k / 32 * 36;
}

bool Fail(std::string* error, const std::string& message) {
  if (error != nullptr) {
    *error = message;
  }
  return false;
}

bool Check(hipError_t status, std::string* error) {
  return status == hipSuccess || Fail(error, std::string("batched forward: ") +
                                                 hipGetErrorString(status));
}

// A cancelled row stops touching its private state. Shared projections retain
// their row layout so cancellation cannot change a peer's arithmetic/order.
template<class Item>
bool AnyActive(std::span<const Item> items) {
  bool active = false;
  for (const auto& item : items)
    active |= item.session->CheckCancellation(nullptr);
  return active;
}

WeightType EmbeddingType(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kBF16:
      return WeightType::kBF16;
    case core::GgmlType::kF16:
      return WeightType::kF16;
    case core::GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case core::GgmlType::kF32:
      return WeightType::kF32;
    default:
      throw std::logic_error("unsupported qwen4exp embedding format");
  }
}

}  // namespace

Executor::Scratch Executor::RowScratch(const Scratch& b,
                                       std::uint32_t offset) const {
  return RowScratch(b, offset, MixerHeads::All(config()));
}

Executor::Scratch Executor::RowScratch(const Scratch& b, std::uint32_t offset,
                                       const MixerHeads& heads) const {
  const Config& c = config();
  const std::size_t r = offset;
  auto s = b;
  s.tokens += r;
  s.res += r * c.HcDim();
  if (s.res16 != nullptr)
    s.res16 += r * c.HcDim();
  s.xn += r * c.HcDim();
  s.xn_half += r * c.HcDim();
  s.lo += r * c.hc_low_rank;
  s.hc_gate += r * c.HcDim();
  s.mixed += r * c.hidden_size;
  s.inject += r * c.hc_count * HcInjectParts(c.hidden_size);
  s.block_out += r * c.hidden_size;
  s.qkv += r * heads.SsmConvChannels();
  s.z += r * heads.SsmValueDim();
  s.qkvz += r * (heads.SsmConvChannels() + heads.SsmValueDim());
  s.alpha_beta += r * 2 * heads.ssm_v;
  s.qn += r * heads.SsmKeyDim();
  s.kn += r * heads.SsmKeyDim();
  s.gdn_raw += r * heads.SsmValueDim();
  s.gdn_out += r * heads.SsmValueDim();
  s.qg += r * (2 * heads.AttentionQDim() + 2 * heads.AttentionKvDim());
  s.q += r * heads.AttentionQDim();
  s.attn_gate += r * heads.AttentionQDim();
  s.k += r * heads.AttentionKvDim();
  s.v += r * heads.AttentionKvDim();
  s.iq += r * c.indexer_heads * c.indexer_head_dim;
  s.ik += r * c.indexer_head_dim;
  s.mask += r * mask_words_;
  s.ctx += r * heads.AttentionQDim();
  if (c.ple_layer >= 0) {
    s.ple_emb += r * c.PleEmbeddingDim();
    s.ple_key += r * c.HcDim();
    s.ple_value += r * c.hidden_size;
    s.ple_query += r * c.HcDim();
    s.ple_gated += r * c.HcDim();
    s.ple_norm += r * c.HcDim();
    s.ple_conv += r * c.HcDim();
  }
  s.router += r * (c.num_experts + 1);
  s.ids += r * c.num_experts_used;
  s.weights += r * c.num_experts_used;
  s.gate_e += r * c.num_experts_used * c.expert_ff;
  s.up_e += r * c.num_experts_used * c.expert_ff;
  s.down_e += r * c.num_experts_used * c.hidden_size;
  s.shexp_gate += r * c.shared_expert_ff;
  s.shexp_up += r * c.shared_expert_ff;
  s.shexp_out += r * c.hidden_size;
  s.shexp_half += r * c.shared_expert_ff;
  if (has_mtp()) {
    s.mtp_h += r * c.HcDim();
    s.mtp_embd += r * c.hidden_size;
    // This allocation aliases qkvz, but has a different row stride.
    s.mtp_eproj += r * c.hidden_size;
    s.mtp_res += r * c.HcDim();
  }
  // Activation staging, attention partials and convolution staging have
  // one consumer at a time on stream_. They remain at the allocation base.
  return s;
}

void Executor::UseScratch(const Scratch& scratch) const {
  // The narrowed-input caches describe s_.x_half and s_.x_q8t, which a row
  // view keeps (it offsets only the row-indexed buffers), so switching rows
  // must not retire them: a fused mixer that writes x_half and skips `mixed`
  // has no other copy, and re-narrowing would read the stale F32 rows. Only
  // a different allocation invalidates them.
  if (scratch.x_half != s_.x_half)
    half_src_ = nullptr;
  if (scratch.x_q8t != s_.x_q8t)
    q8t_src_ = nullptr;
  s_ = scratch;
  xn_half_ = false;
  moe_pending_ = false;
}

bool Executor::AllocateBatch(std::string* error) const {
  // Batched passes verify at most max_speculative rows per session; an
  // autoregressive session's grammar rows (max_verify) run alone.
  return batch_logits_ != nullptr ||
         Check(hip::AllocateDevice(
                   &batch_logits_,
                   static_cast<std::size_t>(kBatchSessions) *
                       std::min(kDecodeRows, options_.max_speculative) *
                       config().vocab_size * sizeof(float)),
               error);
}

static_assert(kBatchSessions == Executor::kAttentionBatchSessions &&
                  kBatchSessions * kDecodeRows <= Executor::kAttentionBatchRows,
              "batched attention tables cover every decode batch");

bool Executor::HcMixBatch(const DeviceMixer& m, const float* res, bool normed,
                          float* mixed, float* inject, std::uint32_t rows,
                          std::string* error) const {
  const auto& c = config();
  xn_half_ = false;
  mixed_q8_ready_ = {};
  if (!normed) {
    xn_q8_ready_ = {};
    q8t_src_ = nullptr;
    RmsNormRows(res, m.norm.f32(), s_.xn, rows, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  }
  if (!DenseBatch(m.down, s_.xn, s_.lo, rows, error))
    return false;
  const float scale = 1.0F / static_cast<float>(c.hc_count);
  const std::uint32_t lo_q8_cols = static_cast<std::uint32_t>(
      qwen4exp_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 * 32);
  bool up_done = false;
  if (m.up.type == core::GgmlType::kQ8_0 && m.up.cols == c.hc_low_rank) {
    if (rows <= kDecodeRows && SiluScaleQ8_1(s_.lo, scale, rows, c.hc_low_rank,
                                             lo_q8_cols, s_.lo_q8_1, stream_)) {
      if (!Dense(m.up, Q8Input{s_.lo, s_.lo_q8_1, rows, c.hc_low_rank},
                 s_.hc_gate, error))
        return false;
      up_done = true;
    } else if (rows > kDecodeRows) {
      const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
      if (qwen4exp_mmq_q8_1_bytes(padded, c.hc_low_rank) <=
              Q8TiledBytes(scratch_rows_, model_->max_q8_cols()) &&
          SiluScaleQ8_1(s_.lo, scale, rows, c.hc_low_rank, lo_q8_cols, s_.x_q8t,
                        stream_)) {
        q8t_src_ = s_.lo;
        q8t_rows_ = rows;
        q8t_cols_ = c.hc_low_rank;
        if (!DenseBatch(m.up, s_.lo, s_.hc_gate, rows, error))
          return false;
        up_done = true;
      }
    }
  }
  if (!up_done) {
    SiluScale(s_.lo, scale, std::size_t{rows} * c.hc_low_rank, stream_);
    if (!DenseBatch(m.up, s_.lo, s_.hc_gate, rows, error))
      return false;
  }
  const bool fused_inject = inject != nullptr && !m.inject.empty() &&
                            m.inject.type == core::GgmlType::kF32;
  const bool separate_inject =
      inject != nullptr && !m.inject.empty() && !fused_inject;
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  void* mixed_q8 = nullptr;
  if (BatchUnpaddedQ8(c.hidden_size)) {
    if (rows <= kDecodeRows) {
      mixed_q8 = s_.mixed_q8_1;
    } else if (!separate_inject) {
      const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
      if (qwen4exp_mmq_q8_1_bytes(padded, c.hidden_size) <=
          Q8TiledBytes(scratch_rows_, model_->max_q8_cols())) {
        mixed_q8 = s_.x_q8t;
      }
    }
  }
  HcMixEpilogue(s_.xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                mixed, inject, rows, c.hidden_size, c.hc_count, stream_,
                mixed_q8);
  if (mixed_q8 == s_.mixed_q8_1) {
    mixed_q8_ready_ = {mixed, s_.mixed_q8_1, rows, c.hidden_size};
  } else if (mixed_q8 == s_.x_q8t) {
    q8t_src_ = mixed;
    q8t_rows_ = rows;
    q8t_cols_ = c.hidden_size;
  }
  inject_parts_ = fused_inject ? HcInjectParts(c.hidden_size) : 1;
  if (separate_inject) {
    if (!DenseBatch(m.inject, s_.xn, inject, rows, error))
      return false;
  }
  return true;
}

void Executor::CombineBatch(float* res, const float* gamma,
                            std::uint32_t rows) const {
  const auto& c = config();
  DropReadyQ8();
  q8t_src_ = nullptr;
  if (gamma != nullptr && BatchUnpaddedQ8(c.HcDim())) {
    if (rows <= kDecodeRows &&
        HcCombineQ8_1(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn,
                      s_.xn_q8_1, rows, c.hidden_size, c.hc_count, c.rms_eps,
                      stream_)) {
      xn_q8_ready_ = {s_.xn, s_.xn_q8_1, rows, c.HcDim()};
      return;
    }
    const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
    if (rows > kDecodeRows &&
        qwen4exp_mmq_q8_1_bytes(padded, c.HcDim()) <=
            Q8TiledBytes(scratch_rows_, model_->max_q8_cols()) &&
        HcCombineQ8_1(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn,
                      s_.x_q8t, rows, c.hidden_size, c.hc_count, c.rms_eps,
                      stream_)) {
      q8t_src_ = s_.xn;
      q8t_rows_ = rows;
      q8t_cols_ = c.HcDim();
      return;
    }
  }
  HcCombine(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn, rows,
            c.hidden_size, c.hc_count, c.rms_eps, stream_, true);
}

bool Executor::MtpForwardBatch(std::span<const MtpBatchItem> items,
                               std::string* error) const {
  const Config& c = config();
  DropReadyQ8();
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions) {
    return Fail(error, "invalid MTP body batch");
  }
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<std::uint32_t, kBatchSessions> final_rows{};
  std::uint32_t rows = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto n = item.tokens.size();
    if (item.session == nullptr || item.session->owner_ != this ||
        !item.session->mtp_enabled_ || n == 0 || n > kDecodeRows ||
        (item.hidden_row < 0 &&
         (n != 1 || !item.session->mtp_.residual_valid || item.kv_only)) ||
        (item.hidden_row >= 0 &&
         static_cast<std::uint32_t>(item.hidden_row) + n >
             options_.max_speculative) ||
        item.session->mtp_.position + n > item.session->max_context_) {
      return Fail(error, "invalid MTP body request");
    }
    if (!EnsureKv(*item.session, item.session->position_,
                  item.session->mtp_.position + n, error))
      return false;
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session)
        return Fail(error, "MTP body requests must be independent");
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size)
        return Fail(error, "MTP token out of range");
    }
    offsets[i] = rows;
    rows += n;
    final_rows[i] = rows - 1;
  }
  if (rows > scratch_rows_)
    return Fail(error, "MTP body batch exceeds executor capacity");
  if (!AnyActive(items))
    return true;
  if (items.size() == 1) {
    const auto& item = items.front();
    return MtpForward(*item.session, item.tokens, item.hidden_row,
                      {.kv_only = item.kv_only}, error);
  }
  for (const auto& item : items) {
    auto& session = *item.session;
    if (!session.Cancelled() && session.continuation_hooks_) {
      const auto end = session.mtp_.position +
                       static_cast<std::uint32_t>(item.tokens.size());
      session.continuation_hooks_->BeforeWrite(
          true, session.mtp_.position, end, session.mtp_.blocks,
          end > c.indexer_top_k ? end / c.compress_ratio : session.mtp_.blocks);
    }
  }
  for (const auto& item : items)
    if (!item.session->Cancelled())
      item.session->PreserveSnapshots(item.session->position_,
                                      item.session->mtp_.position);
  if (!AllocateBatch(error) ||
      (batch_controls_ == nullptr &&
       !Check(host_allocations_.Allocate(
                  &batch_controls_, kBatchSessions * sizeof(Session::Control)),
              error))) {
    return false;
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto& session = *item.session;
    batch_controls_[i] = {session.position_, session.blocks_,
                          session.mtp_.position, item.hidden_row,
                          session.mtp_.blocks};
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
  }
  const Scratch base = s_;
  const auto& l = model_->mtp();
  const bool cache_only =
      !l.attn_qkv.empty() &&
      std::ranges::all_of(items, [](const auto& item) { return item.kv_only; });
  const auto body = [&]() {
    if (!AnyActive(items))
      return true;
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error))
      return false;
    EmbedTokens(model_->token_embd().data,
                EmbeddingType(model_->token_embd().type), base.tokens,
                base.mtp_embd, rows, c.hidden_size, 1, stream_);
    RmsNormRows(base.mtp_embd, l.nextn_enorm.f32(), base.mtp_embd, rows,
                c.hidden_size, 1, c.rms_eps, stream_);
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      UseScratch(RowScratch(base, offsets[i]));
      if (!Check(hipMemcpyAsync(session.control_, batch_controls_ + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                stream_),
                 error))
        return false;
      MtpHidden(session.mtp_.target_hidden, session.mtp_.h,
                &session.control_->hidden_row, s_.mtp_h, n, c.HcDim(), stream_);
    }
    RmsNormRows(base.mtp_h, l.nextn_hnorm.f32(), base.mtp_h, rows, c.HcDim(), 1,
                c.rms_eps, stream_);
    UseScratch(base);
    // Persistent draft KV uses the same projections for every prompt split,
    // catch-up length and number of independent sessions.
    if (!DenseBatch(l.nextn_fc_embedding, base.mtp_embd, base.mtp_eproj, rows,
                    error) ||
        !DenseBatch(l.nextn_fc_hidden, base.mtp_h, base.mtp_res,
                    rows * c.hc_count, error))
      return false;
    MtpAddEmbedding(base.mtp_eproj, base.mtp_res, rows, c.hidden_size,
                    c.hc_count, stream_);
    if (!HcMixBatch(l.hc_attn, base.mtp_res, false, base.mixed,
                    cache_only ? nullptr : base.inject, rows, error))
      return false;
    if (cache_only) {
      // A copy or ordinary target step needs only predictor KV. Batch the
      // same invariant projections, then stop before queries, attention,
      // the output projection and FFN whose residual would be discarded.
      const MixerHeads& heads = l.heads;
      auto kv = l.attn_qkv;
      const TensorRef layout{.type = kv.type, .cols = kv.cols};
      kv.data = static_cast<std::uint8_t*>(kv.data) +
                std::size_t{2} * heads.AttentionQDim() * layout.RowBytes();
      kv.rows = 2 * heads.AttentionKvDim();
      // The 12.25-bit copy holds the packed rows from Q: the slice takes
      // its F16 rows.
      kv.c12 = nullptr;
      kv.c12_side = nullptr;
      if (!DenseBatch(kv, base.mixed, base.qg, rows, error) ||
          !DenseBatch(l.indexer_k, base.mixed, base.ik, rows, error))
        return false;
      for (std::size_t i = 0; i < items.size(); ++i) {
        auto& session = *items[i].session;
        if (!session.CheckCancellation(nullptr))
          continue;
        ++session.mutation_epoch_;
        session.mtp_.residual_valid = false;
        const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
        const auto capacity = session.index_capacity_;
        UseYarn(session);
        if (!PrepareAttention(
                base.qg + std::size_t{offsets[i]} * kv.rows, kv.rows, nullptr,
                l.attn_k_norm.f32(), nullptr, nullptr, session.mtp_.k_cache,
                session.mtp_.v_cache, n, 0, heads.attn_kv, heads.attn_dim,
                c.rotary_dim, &session.control_->mtp_position, c.rope_theta,
                c.rms_eps, stream_, session.vision_input_.rope(), false, yarn_))
          return Fail(error, "batched MTP cache projection failed");
        StoreRows(base.ik + std::size_t{offsets[i]} * c.indexer_head_dim,
                  session.mtp_.index_k, n, c.indexer_head_dim,
                  &session.control_->mtp_position, capacity, stream_);
        if (session.mtp_.position + n > c.indexer_top_k) {
          const auto pool = (session.mtp_.position + n) / c.compress_ratio -
                            session.mtp_.blocks;
          PoolIndexerBlocks(session.mtp_.index_k, l.indexer_k_norm.f32(),
                            session.mtp_.block_k, &session.control_->mtp_blocks,
                            &session.control_->mtp_position, n, pool,
                            c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
                            c.rope_theta, c.rms_eps, capacity, stream_,
                            session.vision_input_.rope(), yarn_);
        }
      }
      return true;
    }
    const MixerHeads& heads = l.heads;
    if (!l.attn_qkv.empty()) {
      if (!DenseBatch(l.attn_qkv, base.mixed, base.qg, rows, error))
        return false;
    } else if (!DenseBatch(l.attn_q, base.mixed, base.qg, rows, error) ||
               !DenseBatch(l.attn_k, base.mixed, base.k, rows, error) ||
               !DenseBatch(l.attn_v, base.mixed, base.v, rows, error)) {
      return false;
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      auto view = RowScratch(base, offsets[i], heads);
      if (l.attn_qkv.empty())
        view.qg = base.qg + std::size_t{offsets[i]} * 2 * heads.AttentionQDim();
      UseScratch(view);
      if (!session.CheckCancellation(nullptr)) {
        if (!Check(hipMemsetAsync(
                       s_.ctx, 0,
                       std::size_t{n} * heads.AttentionQDim() * sizeof(float),
                       stream_),
                   error))
          return false;
        continue;
      }
      ++session.mutation_epoch_;
      session.mtp_.residual_valid = false;
      Session::AttentionState attention;
      attention.rope = session.vision_input_.rope();
      attention.k_cache = session.mtp_.k_cache;
      attention.v_cache = session.mtp_.v_cache;
      attention.index_k = session.mtp_.index_k;
      attention.block_k = session.mtp_.block_k;
      const bool sparse = session.mtp_.position + n > c.indexer_top_k;
      const auto complete = (session.mtp_.position + n) / c.compress_ratio;
      const auto pool = sparse ? complete - session.mtp_.blocks : 0;
      UseYarn(session);
      if (!Attention(l, attention, s_.mixed, s_.block_out, n,
                     &session.control_->mtp_position,
                     &session.control_->mtp_blocks, session.mtp_.position, pool,
                     session.max_context_, sparse, error, false, true, false))
        return false;
    }
    // Attention retains every catch-up KV row. Only each final residual
    // contributes to the next proposal, so compact those rows into idle
    // trunk scratch before the output projection and FFN. A one-row tail
    // in the original eight-row projection has different scalar rounding.
    const bool compact_tail = rows > kDecodeRows && rows % kDecodeRows != 1;
    Scratch tail = base;
    if (compact_tail) {
      tail.mtp_res = base.res;
      tail.ctx = base.qg;
      // Inject rows move down within their own buffer (rows only move to
      // lower indices, so the in-order copies never overwrite a pending
      // source). base.mtp_h aliases s_.xn, which the FFN combine writes
      // while its blocks still read the inject partials.
      tail.inject = base.inject;
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto r = final_rows[i];
        const auto copy = [&](float* dst, const float* src, std::size_t width) {
          if (dst + i * width == src + r * width)
            return true;  // the row is already in place
          return Check(hipMemcpyAsync(dst + i * width, src + r * width,
                                      width * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream_),
                       error);
        };
        if (!copy(tail.mtp_res, base.mtp_res, c.HcDim()) ||
            !copy(tail.ctx, base.ctx, heads.AttentionQDim()) ||
            !copy(tail.inject, base.inject, c.hc_count * inject_parts_))
          return false;
      }
    }
    const auto tail_rows =
        compact_tail ? static_cast<std::uint32_t>(items.size()) : rows;
    UseScratch(tail);
    if (!DenseBatch(l.attn_out, tail.ctx, tail.block_out, tail_rows, error))
      return false;
    CombineBatch(tail.mtp_res, l.hc_ffn.norm.f32(), tail_rows);
    if (!HcMixBatch(l.hc_ffn, tail.mtp_res, true, tail.mixed, tail.inject,
                    tail_rows, error))
      return false;
    if (!AnyActive(items))
      return true;
    if (!MoeBatch(l, tail.mixed, tail.block_out, tail_rows, error))
      return false;
    CombineBatch(tail.mtp_res, nullptr, tail_rows);
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!items[i].session->CheckCancellation(nullptr) || items[i].kv_only)
        continue;
      if (!Check(
              hipMemcpyAsync(
                  items[i].session->mtp_.h,
                  tail.mtp_res + (compact_tail ? i : final_rows[i]) * c.HcDim(),
                  c.HcDim() * sizeof(float), hipMemcpyDeviceToDevice, stream_),
              error))
        return false;
    }
    return true;
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error) ||
      (options_.reduce_status && !options_.reduce_status(error)))
    return false;
  for (const auto& item : items) {
    if (item.session->Cancelled())
      continue;
    item.session->mtp_.position += item.tokens.size();
    item.session->mtp_.residual_valid = !item.kv_only;
    if (item.session->mtp_.position > c.indexer_top_k)
      item.session->mtp_.blocks =
          item.session->mtp_.position / c.compress_ratio;
  }
  return true;
}

bool Executor::MtpHeads(std::span<const MtpHeadItem> items,
                        std::string* error) const {
  selected_logits_ = nullptr;
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions ||
      items.size() > options_.max_batch) {
    return Fail(error, "invalid MTP head batch");
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr || item.session->owner_ != this ||
        !item.session->mtp_enabled_ || item.session->mtp_.position == 0 ||
        !item.session->mtp_.residual_valid || item.output.kv_only ||
        item.output.trace != nullptr ||
        (item.output.token == nullptr && item.output.candidates == nullptr)) {
      return Fail(error, "invalid MTP head request");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session) {
        return Fail(error, "MTP head requests must be independent");
      }
    }
  }
  const auto& head = model_->mtp().nextn_head;
  if (!AnyActive(items))
    return true;
  if (items.size() == 1) {
    for (const auto& item : items) {
      if (!item.session->CheckCancellation(nullptr))
        continue;
      if (!MtpHead(head, item.session->mtp_.h, item.output.token != nullptr,
                   item.output.candidates != nullptr,
                   UseDraftSubset(*item.session, item.output.draft_subset)
                       ? item.session
                       : nullptr,
                   error) ||
          !Drained("batch download", error)) {
        return false;
      }
      if (item.output.token != nullptr) {
        *item.output.token = mtp_token_host_[0];
        if (item.output.confidence != nullptr)
          *item.output.confidence = std::bit_cast<float>(mtp_token_host_[1]);
      }
      if (item.output.candidates != nullptr)
        *item.output.candidates = *mtp_candidates_host_;
    }
    return true;
  }
  if (!AllocateBatch(error)) {
    return false;
  }
  if (batch_candidates_host_ == nullptr) {
    if (!Check(host_allocations_.Allocate(
                   &batch_candidates_host_,
                   kBatchSessions * sizeof(MtpCandidateLogits)),
               error))
      return false;
    for (std::uint32_t i = 0; i < kBatchSessions; ++i)
      std::construct_at(batch_candidates_host_ + i);
  }
  const auto n = static_cast<std::uint32_t>(items.size());
  // Each request keeps the head it chose. A small-head row's logits are the
  // prefix rows then the table rows, kSmall wide. Small-head rows go through
  // one projection over the shared prefix, then one over each request's own
  // table; the other rows go through the full head together. A mixed batch
  // used to send every row through the full head and then re-project each
  // small-head row's prefix alone, which cost C8 a 2.7 ms full-head launch
  // plus 0.48 ms per small-head row in most draft rounds.
  const auto& prefix_head = model_->draft_output();
  const auto& full_head = model_->output();
  const std::size_t vocab = full_head.rows;
  const std::size_t prefix = prefix_head.rows;
  std::array<std::uint32_t, kBatchSessions> slot{};
  std::uint32_t subset_rows = 0;
  std::uint32_t widest_table = 0;
  for (std::uint32_t i = 0; i < n; ++i)
    if (UseDraftSubset(*items[i].session, items[i].output.draft_subset)) {
      ++subset_rows;
      widest_table =
          std::max(widest_table, items[i].session->mtp_.draft_table_rows);
    }
  // Rows are kSmall apart; each scores its own table's width.
  const std::size_t kSmall = prefix + widest_table;
  // The prefix projection lands in the buffer's tail, then moves to its rows.
  // The buffer (AllocateBatch) holds max_logit_rows vocabulary rows per
  // session, at least two with MTP: room for tables that hold every draft
  // extension group, so a request keeps its head whatever shares the batch.
  const std::size_t capacity = std::size_t{kBatchSessions} *
                               std::min(kDecodeRows, options_.max_logit_rows) *
                               vocab;
  if (subset_rows != 0 &&
      subset_rows * (kSmall + prefix) + (n - subset_rows) * vocab > capacity)
    subset_rows = 0;
  for (std::uint32_t i = 0, a = 0, b = subset_rows; i < n; ++i)
    slot[i] = subset_rows != 0 && UseDraftSubset(*items[i].session,
                                                 items[i].output.draft_subset)
                  ? a++
                  : b++;
  const auto rows_of = [&](std::uint32_t i) {
    return static_cast<std::uint32_t>(
        slot[i] < subset_rows ? prefix + items[i].session->mtp_.draft_table_rows
                              : vocab);
  };
  const auto logits_of = [&](std::uint32_t i) {
    return slot[i] < subset_rows ? batch_logits_ + slot[i] * kSmall
                                 : batch_logits_ + subset_rows * kSmall +
                                       (slot[i] - subset_rows) * vocab;
  };
  const Scratch base = s_;
  const auto body = [&]() {
    if (!AnyActive(items))
      return true;
    for (std::uint32_t i = 0; i < n; ++i) {
      RmsNormRows(items[i].session->mtp_.h, head.norm.f32(),
                  base.xn + std::size_t{slot[i]} * config().HcDim(), 1,
                  config().HcDim(), config().hc_count, config().rms_eps,
                  stream_);
    }
    UseScratch(base);
    if (!HcMixBatch(head, nullptr, true, base.mixed, nullptr, n, error))
      return false;
    if (!AnyActive(items))
      return true;
    if (subset_rows != 0) {
      float* staged =
          batch_logits_ + capacity - std::size_t{subset_rows} * prefix;
      if (!DenseBatch(prefix_head, base.mixed, staged, subset_rows, error) ||
          !Check(
              hipMemcpy2DAsync(batch_logits_, kSmall * sizeof(float), staged,
                               prefix * sizeof(float), prefix * sizeof(float),
                               subset_rows, hipMemcpyDeviceToDevice, stream_),
              error))
        return false;
      for (std::uint32_t i = 0; i < n; ++i) {
        if (slot[i] >= subset_rows)
          continue;
        const Session& session = *items[i].session;
        if (!DraftTableLogits(
                session, base.mixed + std::size_t{slot[i]} * full_head.cols,
                logits_of(i) + prefix, error))
          return false;
      }
    }
    if (subset_rows != n &&
        !DenseBatch(full_head,
                    base.mixed + std::size_t{subset_rows} * full_head.cols,
                    batch_logits_ + std::size_t{subset_rows} * kSmall,
                    n - subset_rows, error))
      return false;
    for (std::uint32_t i = 0; i < n; ++i) {
      if (!items[i].session->CheckCancellation(nullptr))
        continue;
      const auto rows = rows_of(i);
      const std::int32_t* table =
          slot[i] < subset_rows ? items[i].session->mtp_.draft_ids : nullptr;
      const std::uint32_t table_rows = items[i].session->mtp_.draft_table_rows;
      const auto count = std::min<std::size_t>(rows, kMtpCandidates);
      if (items[i].output.candidates == nullptr) {
        // The token and its confidence (float bits) land in ids[0..1].
        Argmax(logits_of(i), s_.mtp_argmax, s_.mtp_token, 1, rows, stream_);
        ArgmaxConfidence(logits_of(i), s_.mtp_token, rows, stream_);
        if (table != nullptr)
          RemapDraftIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1,
                        static_cast<std::uint32_t>(prefix), table, table_rows,
                        stream_);
        if (!Check(hipMemcpyAsync(batch_candidates_host_[i].ids.data(),
                                  s_.mtp_token, 2 * sizeof(std::int32_t),
                                  hipMemcpyDeviceToHost, stream_),
                   error))
          return false;
        continue;
      }
      MtpTopCandidates(logits_of(i), s_.mtp_ids, s_.mtp_scratch_ids,
                       s_.mtp_scores, rows, stream_);
      if (table != nullptr)
        RemapDraftIds(s_.mtp_ids, static_cast<std::uint32_t>(count),
                      static_cast<std::uint32_t>(prefix), table, table_rows,
                      stream_);
      if (!Check(hipMemcpyAsync(batch_candidates_host_ + i, s_.mtp_ids,
                                offsetof(MtpCandidateLogits, logits) +
                                    count * sizeof(float),
                                hipMemcpyDeviceToHost, stream_),
                 error)) {
        return false;
      }
      batch_candidates_host_[i].size = count;
    }
    return true;
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error) ||
      (options_.reduce_status && !options_.reduce_status(error)))
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].session->Cancelled())
      continue;
    if (items[i].output.token != nullptr) {
      *items[i].output.token = batch_candidates_host_[i].ids[0];
      if (items[i].output.confidence != nullptr)
        std::memcpy(items[i].output.confidence,
                    batch_candidates_host_[i].ids.data() + 1, sizeof(float));
    }
    if (items[i].output.candidates != nullptr)
      *items[i].output.candidates = batch_candidates_host_[i];
  }
  return true;
}

// Rows of `cols`-wide activations that the borrowed Q8 scratch quantizes at
// once, in whole 32-row tiles. A pass can hold more: the MTP in-pass prefill
// runs every HC stream of the prompt, 4 x 3,297 rows at K = 2048 against a
// 4,224 x 4,096 scratch.
static std::uint32_t Q8RowsThatFit(std::size_t scratch_rows,
                                   std::size_t max_cols, std::uint32_t cols) {
  const std::size_t cap = Q8TiledBytes(scratch_rows, max_cols);
  auto n = static_cast<std::uint32_t>(scratch_rows * max_cols / cols / 32 * 32);
  while (n > 32 && qwen4exp_mmq_q8_1_bytes(n, cols) > cap)
    n -= 32;
  return std::max<std::uint32_t>(n, 32);
}

bool Executor::QuantizeBatch(const float* x, std::uint32_t rows,
                             std::uint32_t cols, std::string* error) const {
  if (q8t_src_ == x && q8t_rows_ == rows && q8t_cols_ == cols) {
    return true;
  }
  // Quantize once for all independent rows. The prefill staging allocation
  // is idle during batch decoding; borrow it without adding another buffer.
  const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
  const auto bytes = qwen4exp_mmq_q8_1_bytes(padded, cols);
  if (bytes > Q8TiledBytes(scratch_rows_, model_->max_q8_cols()))
    return Fail(error, "batched projection exceeds activation scratch");
  void* quantized = s_.x_q8t;
  q8t_src_ = nullptr;
  if (qwen4exp_mmq_quantize_q8_1(x, quantized, rows, cols, stream_) != 0)
    return Fail(error, "batched activation quantization failed");
  q8t_src_ = x;
  q8t_rows_ = rows;
  q8t_cols_ = cols;
  return true;
}

bool Executor::DenseBatch(const DeviceTensor& w, const float* x, float* out,
                          std::uint32_t rows, std::string* error) const {
  if (rows <= kDecodeRows || w.format_state != nullptr ||
      (&w == &model_->output() && !model_->output_q6k().empty()))
    return Dense(w, x, out, rows, error);
  if (w.type != core::GgmlType::kQ8_0) {
    // A BF16 projection's 12.25-bit copy in groups of decode rows: the
    // decode GEMV's bytes and order for every row, a quarter fewer bytes
    // than the F16 rows.
    if (w.c12 != nullptr) {
      const C12Weights c12{w.c12, w.c12_side, w.type == core::GgmlType::kBF16};
      bool done = true;
      // Up to sixteen rows share one read of the copy (two tokens per wave).
      for (std::uint32_t r0 = 0, n = 0; r0 < rows && done; r0 += n) {
        n = std::min(2 * kDecodeRows, rows - r0);
        done = SmallGemmC12(c12, x + static_cast<std::size_t>(r0) * w.cols,
                            out + static_cast<std::size_t>(r0) * w.rows, n,
                            w.rows, w.cols, stream_);
      }
      if (done)
        return true;
    }
    // The whole-pass route where it takes the shape: each row as its own
    // 1-8 row call computes it, and the small projections in fuller blocks.
    if (!SmallGemmWholeRows(w.data, EmbeddingType(w.type), x, out, rows, w.rows,
                            w.cols, stream_))
      SmallGemm(w.data, EmbeddingType(w.type), x, out, rows, w.rows, w.cols,
                stream_);
    return true;
  }
  // More rows than the scratch quantizes at once: project them in chunks
  // that fit. Rows are independent, so the result is unchanged.
  if (const auto fit =
          Q8RowsThatFit(scratch_rows_, model_->max_q8_cols(), w.cols);
      rows > fit) {
    for (std::uint32_t r = 0; r < rows; r += fit) {
      if (!DenseBatch(w, x + std::size_t{r} * w.cols,
                      out + std::size_t{r} * w.rows, std::min(fit, rows - r),
                      error))
        return false;
    }
    return true;
  }
  if (!QuantizeBatch(x, rows, w.cols, error))
    return false;
  const auto project = [&](std::uint32_t first, std::uint32_t count) {
    const auto* input = static_cast<const std::uint8_t*>(s_.x_q8t) +
                        qwen4exp_mmq_q8_1_bytes(first, w.cols);
    return qwen4exp_mmq_q8_0_dense_vec_preq(
               w.data, nullptr, input,
               out + static_cast<std::size_t>(first) * w.rows, w.rows, count,
               w.cols, stream_) == 0 ||
           Fail(error, "batched Q8 projection failed");
  };
  // The HC mixer down projection: the vector kernel takes it whole
  // (qwen4exp_mmq_q8_0_dense_vec_preq's [rank, 4 x hidden] routes).
  // Up to 32 rows take one launch: every width gives each row the scalar
  // projection's bytes (projection_ops_test, CheckDecodeGrouping).
  if (w.rows == config().hc_low_rank && w.cols == config().HcDim()) {
    if (rows <= 32)
      return project(0, rows);
    const auto full = rows / kDecodeRows * kDecodeRows;
    return project(0, full) && (full == rows || project(full, rows - full));
  }
  // Every projection of at least 256 rows takes the integer matrix tiles in
  // one launch per 32 rows: 8-row launches re-read the weights each time
  // (2560 x 6144 at 24 rows: 118 against 174 us, cold). Three matrix tiles
  // help 33–48 rows of the wide K=2560 projections; four tiles cost more
  // than two 32-row launches.
  const auto chunk = w.rows >= 256
                         ? (w.cols == config().hidden_size && w.rows >= 8192 &&
                                    rows > 32 && rows <= 48
                                ? 48U
                                : 32U)
                         : kDecodeRows;
  if (chunk == 32 && rows >= 64) {
    const auto full = rows / 32 * 32;
    return project(0, full) && (full == rows || project(full, rows - full));
  }
  for (std::uint32_t r = 0; r < rows; r += chunk) {
    if (!project(r, std::min(chunk, rows - r)))
      return false;
  }
  return true;
}

bool Executor::GatedDenseBatch(const DeviceLayer& l, const float* x, float* out,
                               std::uint32_t rows, std::string* error) const {
  const DeviceTensor& up = l.shexp_up;
  const DeviceTensor& gate = l.shexp_gate;
  const Scratch base = s_;
  // A gate or up update takes GatedDense's separate projections, as decode.
  const bool q8 = !HasSharedInputLora(l) && up.type == core::GgmlType::kQ8_0 &&
                  gate.type == core::GgmlType::kQ8_0 && up.rows == gate.rows &&
                  up.cols == gate.cols;
  if (q8) {
    if (const auto fit =
            Q8RowsThatFit(scratch_rows_, model_->max_q8_cols(), up.cols);
        rows > fit) {
      for (std::uint32_t r = 0; r < rows; r += fit) {
        if (!GatedDenseBatch(l, x + std::size_t{r} * up.cols,
                             out + std::size_t{r} * up.rows,
                             std::min(fit, rows - r), error))
          return false;
      }
      return true;
    }
  }
  if (q8 && !QuantizeBatch(x, rows, up.cols, error))
    return false;
  for (std::uint32_t r = 0; r < rows; r += kDecodeRows) {
    const auto n = std::min(kDecodeRows, rows - r);
    if (q8) {
      const auto* input = static_cast<const std::uint8_t*>(base.x_q8t) +
                          qwen4exp_mmq_q8_1_bytes(r, up.cols);
      if (qwen4exp_mmq_q8_0_dense_vec_preq(up.data, gate.data, input,
                                           out + std::size_t{r} * up.rows,
                                           up.rows, n, up.cols, stream_) != 0)
        return Fail(error, "batched gated Q8 projection failed");
    } else {
      UseScratch(RowScratch(base, r));
      const bool ok =
          GatedDense(l, x + std::size_t{r} * up.cols,
                     out + std::size_t{r} * up.rows, n, nullptr, error);
      UseScratch(base);
      if (!ok)
        return false;
    }
  }
  return true;
}

bool Executor::MoeBatch(const DeviceLayer& l, const float* x, float* out,
                        std::uint32_t rows, std::string* error) const {
  if (rows <= kDecodeRows)
    return Moe(l, x, out, rows, error);
  const auto& c = config();
  const Scratch base = s_;
  // The router, its selection and the routed kernels' groupings in one
  // launch (RouterBatch) when the experts take the vector route below.
  const bool vec_experts = (l.ffn_gate_exps.type == core::GgmlType::kQ4_K ||
                            l.ffn_gate_exps.type == core::GgmlType::kQ5_K) &&
                           l.ffn_up_exps.type == l.ffn_gate_exps.type;
  const bool routed =
      vec_experts && rows <= kRouteRows && l.router.format_state == nullptr &&
      l.router.rows == c.num_experts + 1 &&
      (l.router.type == core::GgmlType::kF32 ||
       l.router.type == core::GgmlType::kF16 ||
       l.router.type == core::GgmlType::kBF16) &&
      RouterBatch(l.router.data, EmbeddingType(l.router.type), x, base.router,
                  base.ids, base.weights, rows, l.router.rows, l.router.cols,
                  c.num_experts, c.num_experts_used, router_batch_state_,
                  route_groups_, route_order_, stream_);
  if (!routed) {
    if (!DenseBatch(l.router, x, base.router, rows, error))
      return false;
    RouterTopK(base.router, c.num_experts + 1, base.ids, base.weights, rows,
               c.num_experts, c.num_experts_used, stream_);
  }
  // The Q8_0 shared expert runs on side_stream_ beside the routed experts,
  // as in wide and prefill passes (DefaultMoeFfn); batched passes are never
  // captured; stages that forbid decode overlap keep it serial. It reads x
  // and writes only its own scratch and s_.x_q8t, which the routed vector
  // kernels below do not read (q8t_src_ no longer names x once its down
  // projection is queued). MoeEpilogue waits for it.
  const bool overlap = !capturing_ && allow_decode_overlap_ &&
                       l.shexp_gate.type == core::GgmlType::kQ8_0 &&
                       l.shexp_up.type == core::GgmlType::kQ8_0 &&
                       l.shexp_down.type == core::GgmlType::kQ8_0;
  // x's Q8_1 rows, written on this stream before the fork (HcMixEpilogue),
  // feed the shared expert beside the routed gate/up; the shared down
  // projection then quantizes into its own buffer instead of over them.
  const bool share_q8 =
      overlap && vec_experts && moe_side_q8_ != nullptr && q8t_src_ == x &&
      q8t_rows_ == rows && q8t_cols_ == c.hidden_size &&
      l.shexp_up.cols == c.hidden_size && l.shexp_gate.cols == c.hidden_size &&
      rows <= kRouteRows &&
      qwen4exp_mmq_q8_1_bytes(static_cast<int>((rows + kDecodeRows - 1) /
                                               kDecodeRows * kDecodeRows),
                              static_cast<int>(l.shexp_down.cols)) <=
          moe_side_q8_bytes_;
  if (overlap &&
      (!Check(hipEventRecord(side_start_, stream_), error) ||
       !Check(hipStreamWaitEvent(side_stream_, side_start_, 0), error)))
    return false;
  {
    const hipStream_t main = stream_;
    struct Restore {
      const Executor* executor;
      hipStream_t main;
      ~Restore() { executor->stream_ = main; }
    } restore{this, main};
    if (overlap)
      stream_ = side_stream_;
    bool ok = GatedDenseBatch(l, x, base.shexp_up, rows, error);
    if (ok && share_q8) {
      s_.x_q8t = moe_side_q8_;
      q8t_src_ = nullptr;
    }
    ok = ok &&
         DenseBatch(l.shexp_down, base.shexp_up, base.shexp_out, rows, error);
    if (share_q8) {
      // x's rows in the shared buffer are untouched.
      s_.x_q8t = base.x_q8t;
      q8t_src_ = x;
      q8t_rows_ = rows;
      q8t_cols_ = c.hidden_size;
    }
    if (!ok) {
      if (overlap)
        (void)hipStreamSynchronize(side_stream_);
      return false;
    }
    // The request LoRA's shared-down term runs on the shared expert's stream:
    // it reads and writes only the shared expert's rows.
    if (const auto site = LoraAt(l, kLoraSharedDown))
      pass_lora_->Add(*site, base.shexp_up, base.shexp_out, rows,
                      hip::LowRankRegime::SmallRows, stream_);
    // Under TP the peer's shared expert output is cleared on the same
    // stream, so the all-reduce adds rank 0's alone.
    if (!ClearPeerSharedExpert(l, base.shexp_out, rows, error)) {
      if (overlap)
        (void)hipStreamSynchronize(side_stream_);
      return false;
    }
  }
  if (overlap) {
    if (!Check(hipEventRecord(side_done_, side_stream_), error)) {
      (void)hipStreamSynchronize(side_stream_);
      return false;
    }
    side_pending_ = true;
  }
  // Every exit joins the side stream (a no-op after the explicit joins).
  struct JoinGuard {
    const Executor* executor;
    ~JoinGuard() { (void)executor->JoinSide(nullptr); }
  } join_guard{this};
  if (vec_experts) {
    const bool reuse_q8 = (!overlap || share_q8) && q8t_src_ == x &&
                          q8t_rows_ == rows && q8t_cols_ == c.hidden_size;
    // Share expert weights across request boundaries while retaining the
    // scalar Q8 activation quantization and dot-product reduction.
    const int gu_rc =
        routed ? qwen4exp_mmq_moe_gated_vec_routed(
                     static_cast<int>(l.ffn_gate_exps.type),
                     l.ffn_gate_exps.data, l.ffn_up_exps.data, x,
                     reuse_q8 ? base.x_q8t : nullptr, base.ids, route_groups_,
                     base.gate_e, l.ffn_gate_exps.rows, c.hidden_size, rows,
                     c.num_experts, c.num_experts_used, stream_)
        : reuse_q8
            ? qwen4exp_mmq_moe_gated_vec_preq(
                  static_cast<int>(l.ffn_gate_exps.type), l.ffn_gate_exps.data,
                  l.ffn_up_exps.data, base.x_q8t, base.ids, base.gate_e,
                  l.ffn_gate_exps.rows, c.hidden_size, rows, c.num_experts,
                  c.num_experts_used, stream_)
            : qwen4exp_mmq_moe_gated_vec(
                  static_cast<int>(l.ffn_gate_exps.type), l.ffn_gate_exps.data,
                  l.ffn_up_exps.data, x, base.ids, base.gate_e,
                  l.ffn_gate_exps.rows, c.hidden_size, rows, c.num_experts,
                  c.num_experts_used, stream_);
    const int down_rc =
        gu_rc != 0 ? gu_rc
        : routed
            ? qwen4exp_mmq_moe_down_vec_routed(
                  static_cast<int>(l.ffn_down_exps.type), l.ffn_down_exps.data,
                  base.gate_e, base.ids, route_order_, base.down_e,
                  c.hidden_size, l.ffn_gate_exps.rows,
                  rows * c.num_experts_used, c.num_experts, stream_)
            : qwen4exp_mmq_moe_vec(
                  static_cast<int>(l.ffn_down_exps.type), l.ffn_down_exps.data,
                  base.gate_e, base.ids, base.down_e, c.hidden_size,
                  l.ffn_gate_exps.rows, rows * c.num_experts_used,
                  c.num_experts, 1, stream_);
    if (down_rc != 0)
      return Fail(error, "batched routed vector projection failed");
    if (const auto site = LoraAt(l, kLoraRoutedDown))
      pass_lora_->AddIndexed(*site, base.gate_e, base.down_e,
                             rows * c.num_experts_used,
                             {base.ids, nullptr, nullptr}, stream_);
    if (!JoinSide(error))
      return false;
    MoeEpilogue(base.down_e, base.weights, base.shexp_out,
                base.router + c.num_experts, c.num_experts + 1, out, rows,
                c.num_experts_used, c.hidden_size, stream_);
    if (&l != &model_->mtp() && !AllReduce(out, rows, error))
      return false;
    SteerOutput(l, out, rows, true);
    if (reduce_output_hook_ && &l != &model_->mtp()) {
      return stages_->ReduceOutput(StageCtx(&l, rows, error), out, rows,
                                   c.hidden_size,
                                   ext::qwen::qwen4exp::StageOutputKind::kMoe);
    }
    return true;
  }
  if (!JoinSide(error))
    return false;
  // Q8_0 gate/up rows take one grouped launch for each two chunks: an
  // expert several of the sixteen rows route to is read once, and each
  // slot keeps its dot and reduction. Down and the epilogue stay per chunk.
  const auto& gate = l.ffn_gate_exps;
  const auto& up = l.ffn_up_exps;
  const bool q8_pairs = gate.type == core::GgmlType::kQ8_0 &&
                        up.type == gate.type && gate.format_state == nullptr &&
                        up.format_state == nullptr &&
                        gate.rows == c.expert_ff && up.rows == gate.rows &&
                        up.cols == gate.cols && up.experts == gate.experts &&
                        c.num_experts_used <= 32;
  // Their down rows too (one run grouping over both chunks' slots), unless
  // a request LoRA adapts them per chunk.
  const auto& down = l.ffn_down_exps;
  const bool q8_down = q8_pairs && down.format_state == nullptr &&
                       down.cols == gate.rows && !LoraAt(l, kLoraRoutedDown);
  bool ready_next = false;
  for (std::uint32_t r = 0; r < rows; r += kDecodeRows) {
    UseScratch(RowScratch(base, r));
    bool ready = ready_next;
    ready_next = false;
    if (q8_pairs && !ready && rows - r > kDecodeRows) {
      const std::uint32_t n = std::min(2 * kDecodeRows, rows - r);
      if (qwen4exp_mmq_moe_gated_vec(
              static_cast<int>(gate.type), gate.data, up.data,
              x + std::size_t{r} * c.hidden_size, s_.ids, s_.gate_e,
              static_cast<int>(gate.rows), static_cast<int>(gate.cols),
              static_cast<int>(n), static_cast<int>(gate.experts),
              static_cast<int>(c.num_experts_used), stream_) != 0) {
        UseScratch(base);
        return Fail(error, "batched Q8_0 gated expert projection failed");
      }
      if (q8_down && qwen4exp_mmq_moe_vec(
                         static_cast<int>(down.type), down.data, s_.gate_e,
                         s_.ids, s_.down_e, static_cast<int>(down.rows),
                         static_cast<int>(down.cols),
                         static_cast<int>(n * c.num_experts_used),
                         static_cast<int>(down.experts), 1, stream_) != 0) {
        UseScratch(base);
        return Fail(error, "batched routed down projection failed");
      }
      ready = ready_next = true;
    }
    gated_ready_ = ready;
    down_ready_ = ready && q8_down;
    const bool ok = MoeExperts(l, x + std::size_t{r} * c.hidden_size,
                               out + std::size_t{r} * c.hidden_size,
                               std::min(kDecodeRows, rows - r), error);
    gated_ready_ = false;
    down_ready_ = false;
    UseScratch(base);
    if (!ok)
      return false;
  }
  // MoeExperts summed each chunk's rows; the exchange takes them all.
  if (&l != &model_->mtp() && !AllReduce(out, rows, error))
    return false;
  SteerOutput(l, out, rows, true);
  if (reduce_output_hook_ && &l != &model_->mtp()) {
    return stages_->ReduceOutput(StageCtx(&l, rows, error), out, rows,
                                 c.hidden_size,
                                 ext::qwen::qwen4exp::StageOutputKind::kMoe);
  }
  return true;
}

bool Executor::ForwardBatch(std::span<const BatchItem> items,
                            std::string* error) const {
  return ForwardBatchImpl(items, false, error);
}

bool Executor::ForwardWide(Session& session,
                           std::span<const std::int32_t> tokens,
                           std::string* error) const {
  const BatchItem item{&session, tokens, true};
  return ForwardBatchImpl(std::span(&item, 1), true, error);
}

bool Executor::ForwardBatchImpl(std::span<const BatchItem> items, bool wide,
                                std::string* error) const {
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  lora_failed_rows_.clear();
  DropReadyQ8();
  const Config& c = config();
  if (items.empty() || items.size() > kBatchSessions ||
      (wide && items.size() != 1)) {
    return Fail(error, "decode batch must contain 1..8 sessions");
  }
  // Batched GatedDeltaNet launches chain each request's recurrent state as
  // the single-request decode route does (GdnBatchItem::ring); every other
  // pass reads the recurrent state as it is.
  const bool batch_gdn =
      items.size() > 1 && c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4;
  const bool chain_gdn = batch_gdn && !wide && lazy_rollback_;
  // One pass applies one adapter plan. Refuse a mix before any pending
  // recurrent rows are materialized.
  const hip::DeviceLoraPlan* const plan =
      items[0].session != nullptr ? items[0].session->lora_.get() : nullptr;
  for (const auto& item : items)
    if (item.session != nullptr &&
        !hip::DeviceLoraPlan::Compatible(plan, item.session->lora_.get()))
      return Fail(error, "decode batch mixes adapter selections");
  for (const auto& item : items) {
    if (item.session == nullptr)
      continue;
    if (!MaterializeGdn(*item.session, error,
                        !chain_gdn || item.session->gdn_pending_ != 0))
      return false;
    if (chain_gdn && item.session->ring_allocation_ == nullptr &&
        !AllocateGdnRing(*item.session, error))
      return false;
  }
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<bool, kBatchSessions> sparse{};
  std::array<std::uint32_t, kBatchSessions> complete{};
  std::uint32_t rows = 0;
  std::uint32_t max_tokens = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr || item.session->owner_ != this ||
        item.tokens.empty() ||
        (wide ? item.tokens.size() > max_copy_rows() || !item.speculative
              : item.tokens.size() > kDecodeRows ||
                    item.tokens.size() > options_.max_speculative) ||
        item.session->position_ + item.tokens.size() >
            item.session->max_context_) {
      return Fail(error, "invalid session or chain in decode batch");
    }
    if (!EnsureKv(*item.session,
                  item.session->position_ +
                      static_cast<std::uint32_t>(item.tokens.size()),
                  item.session->mtp_enabled_
                      ? item.session->mtp_.position +
                            static_cast<std::uint32_t>(item.tokens.size())
                      : 0,
                  error))
      return false;
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session) {
        return Fail(error, "decode batch contains a duplicate session");
      }
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
        return Fail(error, "token out of range");
      }
    }
    offsets[i] = rows;
    rows += static_cast<std::uint32_t>(item.tokens.size());
    max_tokens =
        std::max(max_tokens, static_cast<std::uint32_t>(item.tokens.size()));
    const auto end = item.session->position_ + item.tokens.size();
    sparse[i] = c.compress_ratio > 0 && end > c.indexer_top_k;
    complete[i] = c.compress_ratio > 0 ? end / c.compress_ratio : 0;
  }
  if (rows > scratch_rows_) {
    return Fail(error, "decode batch exceeds executor capacity");
  }
  if (!AnyActive(items))
    return true;
  for (const auto& item : items) {
    auto& session = *item.session;
    if (!session.Cancelled() && session.continuation_hooks_) {
      const auto end =
          session.position_ + static_cast<std::uint32_t>(item.tokens.size());
      session.continuation_hooks_->BeforeWrite(
          false, session.position_, end, session.blocks_,
          end > c.indexer_top_k ? end / c.compress_ratio : session.blocks_);
    }
  }
  for (const auto& item : items) {
    if (!item.session->Cancelled())
      item.session->PreserveSnapshots(item.session->position_,
                                      item.session->mtp_.position);
    if (item.speculative &&
        !EnsureRollback(
            *item.session,
            static_cast<std::uint32_t>(
                std::min<std::size_t>(item.tokens.size(), kDecodeRows) - 1),
            error))
      return false;
  }
  // A wide chain's later segments roll back through executor-owned rows.
  const auto segment_count =
      wide ? (static_cast<std::uint32_t>(items[0].tokens.size()) + kDecodeRows -
              1) /
                 kDecodeRows
           : 1U;
  if (wide) {
    auto& session = *items[0].session;
    if (session.ngram_snapshots_.size() < items[0].tokens.size() - 1)
      session.ngram_snapshots_.resize(items[0].tokens.size() - 1);
    if (!EnsureWideSegments(segment_count - 1, error))
      return false;
  }
  // Segments of one item: the rows [offset, offset + count) start at
  // position `start` with `blocks` pooled indexer blocks, exactly as
  // consecutive verification passes of at most kDecodeRows would.
  struct Segment {
    std::uint32_t offset, count, start, blocks;
    bool sparse;
    std::uint32_t complete;
    const std::uint32_t* position;
    const std::uint32_t* first_block;
  };
  const auto segments_of = [&](std::size_t i) {
    std::vector<Segment> out;
    auto& session = *items[i].session;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    if (!wide) {
      out.push_back({offsets[i], n, session.position_, session.blocks_,
                     sparse[i], complete[i], &session.control_->position,
                     &session.control_->blocks});
      return out;
    }
    std::uint32_t blocks = session.blocks_;
    for (std::uint32_t first = 0, s = 0; first < n; first += kDecodeRows, ++s) {
      const auto count = std::min(kDecodeRows, n - first);
      const auto start = session.position_ + first;
      const auto end = start + count;
      const bool seg_sparse = c.compress_ratio > 0 && end > c.indexer_top_k;
      const auto seg_complete =
          c.compress_ratio > 0 ? end / c.compress_ratio : 0;
      auto* control = s == 0 ? session.control_ : wide_controls_ + s;
      out.push_back({offsets[i] + first, count, start, blocks, seg_sparse,
                     seg_complete, &control->position, &control->blocks});
      if (seg_sparse)
        blocks = seg_complete;
    }
    return out;
  };
  if (!AllocateBatch(error)) {
    return false;
  }
  if (batch_controls_ == nullptr &&
      !Check(host_allocations_.Allocate(
                 &batch_controls_, kBatchSessions * sizeof(Session::Control)),
             error)) {
    return false;
  }
  // Each request's chain words; a flush stores the rebuilt state first.
  std::array<GdnChainWords, kBatchSessions> chains{};
  if (chain_gdn) {
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto& session = *items[i].session;
      chains[i] = {session.gdn_conv_pending_, session.chain_start_,
                   session.chain_rows_,
                   session.chain_rows_ +
                           static_cast<std::uint32_t>(items[i].tokens.size()) >
                       kGdnChainRows};
    }
  }
  if (batch_gdn) {
    const std::size_t bytes =
        std::size_t{c.num_layers} * kBatchSessions * sizeof(GdnBatchItem);
    if ((batch_gdn_host_ == nullptr &&
         !Check(host_allocations_.Allocate(&batch_gdn_host_, bytes,
                                           hipHostMallocMapped),
                error)) ||
        (batch_gdn_ == nullptr &&
         !Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&batch_gdn_),
                                        batch_gdn_host_, 0),
                error)))
      return false;
  }
  if (ple_pending_ && !WaitPle(error)) {
    return false;
  }
  FinishPrefetch();
  batch_rows_ = 0;
  ngram_owners_.clear();
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    auto& session = *item.session;
    ++session.mutation_epoch_;
    session.spec_base_ = session.position_;
    session.spec_tokens_ = item.speculative ? item.tokens.size() : 0;
    batch_controls_[i] = {session.position_, session.blocks_,
                          session.mtp_.position, -1, session.mtp_.blocks};
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
    if (c.ple_layer >= 0) {
      ngram_owners_.push_back(
          {item.tokens.size() * c.ple_heads, &session.ngram_counters_});
      for (std::size_t t = 0; t < item.tokens.size(); ++t) {
        HashNgramRows(
            c, session.ngram_, item.tokens.subspan(t, 1),
            std::span(host_rows_)
                .subspan((offsets[i] + t) * c.ple_heads, c.ple_heads));
        if (item.speculative && t + 1 < item.tokens.size()) {
          session.ngram_snapshots_[t] = session.ngram_;
        }
      }
    }
  }
  if (c.ple_layer >= 0) {
    if (ngram_ == nullptr ||
        !ngram_->StartRead(std::span(host_rows_).first(rows * c.ple_heads),
                           std::span(host_emb_, static_cast<std::size_t>(rows) *
                                                    c.PleEmbeddingDim()),
                           ngram_owners_)) {
      return Fail(error, "batched n-gram read could not start");
    }
    ple_pending_ = true;
  }

  // Every session's attention in one launch per kernel when the sessions
  // share DefaultAttention's decode route: all past the token budget or all
  // before it (a dense sweep, no pooling), unscaled rotary without vision
  // positions, one context size (ring capacity and score stride) and default
  // stages.
  const std::uint32_t attn_context = items[0].session->max_context_;
  const std::uint32_t attn_max_blocks =
      c.compress_ratio == 0
          ? 0
          : ((attn_context + c.compress_ratio - 1) / c.compress_ratio + 31) /
                32 * 32;
  bool batch_attention =
      !wide && items.size() > 1 && default_stages_ && c.compress_ratio != 0 &&
      std::size_t{rows} * attn_max_blocks <= select_score_floats_;
  std::uint32_t attn_pool_grid = 0;
  const bool attn_sparse = sparse[0];
  for (std::size_t i = 0; batch_attention && i < items.size(); ++i) {
    const auto& session = *items[i].session;
    batch_attention =
        sparse[i] == attn_sparse && session.max_context_ == attn_context &&
        (dynamic_yarn_ ? session.yarn_rope_.enabled == 0 : yarn_.enabled == 0);
    for (std::uint32_t il = 0; batch_attention && il < c.num_layers; ++il) {
      if (model_->layers()[il].linear)
        continue;
      const auto& attention = session.attention_[il];
      // A text session's descriptor (no images: prefix 0, delta 0) gives
      // RopePosition the physical position, as a null one does. Every
      // session of a vision-capable model holds one (PrepareRope), so
      // requiring null kept the batched launches off.
      batch_attention = (attention.rope == nullptr ||
                         session.vision_input_.layout().images.empty()) &&
                        attention.index_k != nullptr &&
                        attention.block_k != nullptr;
    }
  }
  if (batch_attention && !AllocateBatchAttention(error))
    return false;
  const std::size_t attn_table_bytes =
      kAttentionBatchRows * sizeof(AttentionBatchRow) +
      std::size_t{c.num_layers} * kAttentionBatchSessions *
          sizeof(AttentionBatchSession);
  if (batch_attention) {
    auto* table_rows = static_cast<AttentionBatchRow*>(attn_batch_host_);
    auto* table_sessions = reinterpret_cast<AttentionBatchSession*>(
        table_rows + kAttentionBatchRows);
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      const auto pool = attn_sparse && complete[i] > session.blocks_
                            ? complete[i] - session.blocks_
                            : 0;
      attn_pool_grid = std::max(attn_pool_grid, pool);
      for (std::uint32_t t = 0; t < n; ++t)
        table_rows[offsets[i] + t] = {&session.control_->position, t,
                                      static_cast<std::uint32_t>(i)};
      for (std::uint32_t il = 0; il < c.num_layers; ++il) {
        const auto& attention = session.attention_[il];
        table_sessions[std::size_t{il} * kAttentionBatchSessions + i] = {
            attention.k_cache,
            attention.v_cache,
            attention.index_k,
            attention.block_k,
            &session.control_->position,
            &session.control_->blocks,
            n,
            pool};
      }
    }
  }
  const Scratch base = s_;
  // Every exit restores the ordinary single-session scratch view. Enqueued
  // work is drained before a caller can reuse its pinned staging buffers.
  const auto body = [&]() -> bool {
    if (!AnyActive(items))
      return true;
    struct BatchMixerRows {
      const Executor* executor;
      explicit BatchMixerRows(const Executor* e) : executor(e) {
        executor->batch_mixer_rows_ = true;
      }
      ~BatchMixerRows() { executor->batch_mixer_rows_ = false; }
    } batch_mixer_rows{this};
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!Check(hipMemcpyAsync(items[i].session->control_, batch_controls_ + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                stream_),
                 error)) {
        return false;
      }
    }
    if (batch_attention &&
        !Check(hipMemcpyAsync(attn_batch_table_, attn_batch_host_,
                              attn_table_bytes, hipMemcpyHostToDevice, stream_),
               error))
      return false;
    if (wide) {
      // Later segments read their own positions; their controls stage in
      // the batch slots a single-session pass leaves unused.
      const auto segs = segments_of(0);
      for (std::size_t s = 1; s < segs.size(); ++s) {
        batch_controls_[s] = batch_controls_[0];
        batch_controls_[s].position = segs[s].start;
        batch_controls_[s].blocks = segs[s].blocks;
        if (!Check(hipMemcpyAsync(wide_controls_ + s, batch_controls_ + s,
                                  sizeof(Session::Control),
                                  hipMemcpyHostToDevice, stream_),
                   error))
          return false;
      }
    }
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error)) {
      return false;
    }
    EmbedTokens(model_->token_embd().data,
                EmbeddingType(model_->token_embd().type), base.tokens, base.res,
                rows, c.hidden_size, c.hc_count, stream_);
    for (std::size_t i = 0; i < items.size(); ++i) {
      items[i].session->vision_input_.Inject(
          base.res + std::size_t{offsets[i]} * c.HcDim(),
          items[i].session->position_, items[i].tokens.size(), c.hidden_size,
          c.hc_count, stream_);
    }
    const auto& layers = model_->layers();
    bool normed = false;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!AnyActive(items))
        return true;
      const auto& l = layers[il];
      if (c.IsPleLayer(il) && !WaitPle(error))
        return false;
      // The projections, norms and gate are per row: one launch each over
      // the whole batch where every segment would take the same per-row
      // route alone; the convolution stays per session (its history).
      const bool ple_rows =
          c.IsPleLayer(il) &&
          (wide || std::ranges::all_of(items,
                                       [](const BatchItem& item) {
                                         return item.tokens.size() <=
                                                kDecodeRows;
                                       })) &&
          PleProjectRows(l, base, rows);
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        if (item.session->Cancelled() || !c.IsPleLayer(il))
          continue;
        auto& session = *item.session;
        const auto segs = segments_of(i);
        for (std::size_t s = 0; s < segs.size(); ++s) {
          UseScratch(RowScratch(base, segs[s].offset));
          bool ok = true;
          if (s == 0) {
            ok = Ple(l, session, segs[s].count, s_.res, item.speculative, error,
                     true, {}, ple_rows);
          } else {
            // The segment starts from the history the previous one left;
            // keep it for a rollback to this segment's first row.
            auto& seg = wide_segments_[s - 1];
            if (!Check(hipMemcpyAsync(seg.ple_start, session.ple_history_,
                                      std::size_t{c.PleConvHistory()} *
                                          c.HcDim() * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream_),
                       error))
              return false;
            std::swap(session.ple_snapshots_, seg.ple);
            ok = Ple(l, session, segs[s].count, s_.res, true, error, true, {},
                     ple_rows);
            std::swap(session.ple_snapshots_, seg.ple);
          }
          if (!ok)
            return false;
        }
      }
      UseScratch(base);
      // The previous layer's MoE epilogue and combine may wait for this
      // mixer's fused launch (see below), which warms the next projection's
      // rows as a single session's does.
      mix_next_ = l.linear ? &l.ssm_in : &l.attn_qkv;
      const bool attn_mixed =
          pending_combine_.mixer == &l.hc_attn
              ? HcMix(l.hc_attn, base.res, true, base.mixed, base.inject, rows,
                      error)
              : HcMixBatch(l.hc_attn, base.res, normed, base.mixed, base.inject,
                           rows, error);
      mix_next_ = nullptr;
      if (!attn_mixed)
        return false;
      if (dflash2())
        CaptureDflash(il, base.res, base.mixed, rows, false, {});
      if (l.linear) {
        if ((!l.ssm_in.empty()
                 ? !DenseBatch(l.ssm_in, base.mixed, base.qkvz, rows, error)
                 : (!DenseBatch(l.ssm_qkv, base.mixed, base.qkv, rows, error) ||
                    !DenseBatch(l.ssm_gate, base.mixed, base.z, rows,
                                error))) ||
            !DenseBatch(l.ssm_alpha_beta, base.mixed, base.alpha_beta, rows,
                        error)) {
          return false;
        }
      } else if (!l.attn_qkv.empty()) {
        if (!DenseBatch(l.attn_qkv, base.mixed, base.qg, rows, error)) {
          return false;
        }
      } else {
        // Separate Q/gate has a shorter row stride than the stacked buffer.
        // This model normally stacks QKV; keep the separate shape explicit.
        if (!DenseBatch(l.attn_q, base.mixed, base.qg, rows, error) ||
            !DenseBatch(l.attn_k, base.mixed, base.k, rows, error) ||
            !DenseBatch(l.attn_v, base.mixed, base.v, rows, error)) {
          return false;
        }
      }
      // Update the packed rows once, before either the batched recurrence
      // or the per-session consumers see them.
      AddMixerInputs(l, base.mixed, rows, hip::LowRankRegime::SmallRows);
      const MixerHeads& heads = l.heads;
      std::uint32_t gdn_active = 0;
      // A cancelled session leaves the batched launches to the per-session
      // route, which zeroes its rows.
      const bool attn_batched =
          batch_attention && !l.linear && BatchAttentionLayer(l) &&
          std::ranges::all_of(items, [](const BatchItem& item) {
            return item.session->CheckCancellation(nullptr);
          });
      for (std::size_t i = 0; !attn_batched && i < items.size(); ++i) {
        const auto& item = items[i];
        auto& session = *item.session;
        const auto n = static_cast<std::uint32_t>(item.tokens.size());
        auto view = RowScratch(base, offsets[i], heads);
        if (!l.linear && l.attn_qkv.empty()) {
          view.qg = base.qg + static_cast<std::size_t>(offsets[i]) * 2 *
                                  heads.AttentionQDim();
        }
        UseScratch(view);
        if (!session.CheckCancellation(nullptr)) {
          auto* output = l.linear ? s_.gdn_out : s_.ctx;
          const auto width =
              l.linear ? heads.SsmValueDim() : heads.AttentionQDim();
          if (!Check(hipMemsetAsync(output, 0,
                                    std::size_t{n} * width * sizeof(float),
                                    stream_),
                     error))
            return false;
          continue;
        }
        if (l.linear && wide) {
          const auto segs = segments_of(i);
          const std::size_t conv_bytes = std::size_t{c.ssm_conv_kernel - 1} *
                                         heads.SsmConvChannels() *
                                         sizeof(float);
          const std::size_t state_bytes = std::size_t{heads.ssm_v} *
                                          heads.ssm_dim * heads.ssm_dim *
                                          sizeof(float);
          for (std::size_t s = 0; s < segs.size(); ++s) {
            UseScratch(RowScratch(base, segs[s].offset, heads));
            auto state = session.linear_[il];
            if (s != 0) {
              // Keep the segment's starting state for a rollback that keeps
              // every row before it; its own rows snapshot the later ones.
              auto& seg = wide_segments_[s - 1];
              if (!Check(hipMemcpyAsync(seg.conv_start[il], state.conv_state,
                                        conv_bytes, hipMemcpyDeviceToDevice,
                                        stream_),
                         error) ||
                  !Check(hipMemcpyAsync(seg.state_start[il], state.state,
                                        state_bytes, hipMemcpyDeviceToDevice,
                                        stream_),
                         error))
                return false;
              state.conv_snapshots = seg.conv[il];
              state.state_snapshots = seg.state[il];
            }
            if (!LinearAttention(l, state, s_.mixed, s_.block_out,
                                 segs[s].count, true, error, true, false))
              return false;
          }
        } else if (l.linear) {
          if (batch_gdn) {
            const auto& state = session.linear_[il];
            batch_gdn_host_[il * kBatchSessions + i] = {
                l.ssm_in.empty() ? view.qkv : view.qkvz,
                l.ssm_in.empty() ? view.z : view.qkvz + heads.SsmConvChannels(),
                view.alpha_beta, state.conv_state,
                // Short convolution saves history in registers, so each
                // request needs only its own token rows of staging.
                base.conv_scratch +
                    std::size_t{offsets[i]} * heads.SsmConvChannels(),
                view.qn, view.kn, view.gdn_raw, state.state, view.gdn_out,
                item.speculative && !chain_gdn ? state.state_snapshots
                                               : RollbackRows{},
                item.speculative ? state.conv_snapshots : RollbackRows{}, n,
                chain_gdn ? state.ring : nullptr,
                chain_gdn && chains[i].conv != 0
                    ? state.conv_snapshots.rows[chains[i].conv - 1]
                    : nullptr,
                chains[i]};
            gdn_active |= 1U << i;
          } else if (!LinearAttention(l, session.linear_[il], s_.mixed,
                                      s_.block_out, n, item.speculative, error,
                                      true, false)) {
            return false;
          }
        } else if (wide) {
          for (const auto& seg : segments_of(i)) {
            auto seg_view = RowScratch(base, seg.offset, heads);
            if (l.attn_qkv.empty()) {
              seg_view.qg = base.qg + static_cast<std::size_t>(seg.offset) * 2 *
                                          heads.AttentionQDim();
            }
            UseScratch(seg_view);
            const auto pool = seg.sparse && seg.complete > seg.blocks
                                  ? seg.complete - seg.blocks
                                  : 0;
            if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out,
                           seg.count, seg.position, seg.first_block, seg.start,
                           pool, session.max_context_, seg.sparse, error, false,
                           true, false))
              return false;
          }
        } else {
          const auto pool = sparse[i] && complete[i] > session.blocks_
                                ? complete[i] - session.blocks_
                                : 0;
          UseYarn(session);
          if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                         &session.control_->position, &session.control_->blocks,
                         session.position_, pool, session.max_context_,
                         sparse[i], error, false, true, false)) {
            return false;
          }
        }
      }
      if (attn_batched) {
        // The per-session route leaves the last session's rotary scaling.
        UseYarn(*items.back().session);
        BatchAttention(l, il, base, rows,
                       static_cast<std::uint32_t>(items.size()), attn_pool_grid,
                       attn_context, attn_sparse);
      }
      // Every request's epilogue also writes its rows' Q8_1 rows where the
      // batched output projection quantizes them (QuantizeBatch's bytes).
      const std::uint32_t value_dim = heads.SsmValueDim();
      const bool gdn_q8 =
          l.linear && batch_gdn && gdn_active == (1U << items.size()) - 1 &&
          rows > kDecodeRows && l.ssm_out.type == core::GgmlType::kQ8_0 &&
          l.ssm_out.format_state == nullptr && l.ssm_out.cols == value_dim &&
          UnpaddedQ8(value_dim) &&
          rows <=
              Q8RowsThatFit(scratch_rows_, model_->max_q8_cols(), value_dim) &&
          qwen4exp_mmq_q8_1_bytes(static_cast<int>((rows + kDecodeRows - 1) /
                                                   kDecodeRows * kDecodeRows),
                                  static_cast<int>(value_dim)) <=
              Q8TiledBytes(scratch_rows_, model_->max_q8_cols());
      if (l.linear && batch_gdn && gdn_active != 0) {
        const auto offset = il * kBatchSessions;
        if (!GatedDeltaNetBatch(
                batch_gdn_ + offset, items.size(), max_tokens, gdn_active,
                l.ssm_in.empty() ? heads.SsmConvChannels() : l.ssm_in.rows,
                l.ssm_in.empty() ? heads.SsmValueDim() : l.ssm_in.rows,
                l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(),
                l.ssm_norm.f32(), heads.ssm_k, heads.ssm_v, c.rms_eps, stream_,
                gdn_q8 ? base.gdn_out : nullptr, gdn_q8 ? base.x_q8t : nullptr,
                gdn_batch_fused_state_))
          return Fail(error, "batched GatedDeltaNet launch failed");
      }
      UseScratch(base);
      if (gdn_q8) {
        q8t_src_ = base.gdn_out;
        q8t_rows_ = rows;
        q8t_cols_ = value_dim;
      }
      if (!DenseBatch(l.linear ? l.ssm_out : l.attn_out,
                      l.linear ? base.gdn_out : base.ctx, base.block_out, rows,
                      error) ||
          (l.mixer_split && !AllReduce(base.block_out, rows, error))) {
        return false;
      }
      // Every lane's F32 mixer rows, including a cancelled lane's zeros.
      if (const auto site = LoraAt(l, kLoraMixerOut))
        pass_lora_->Add(*site, l.linear ? base.gdn_out : base.ctx,
                        base.block_out, rows, hip::LowRankRegime::SmallRows,
                        stream_);
      SteerOutput(l, base.block_out, rows, false);
      if (reduce_output_hook_ && &l != &model_->mtp() &&
          !stages_->ReduceOutput(
              StageCtx(&l, rows, error), base.block_out, rows, c.hidden_size,
              ext::qwen::qwen4exp::StageOutputKind::kMixer)) {
        return false;
      }
      // This immediate combine/mix pair has no intervening residual reader.
      // Reuse the scalar route's existing exact fused decode implementation;
      // wider rows and deferred/other-format states keep the batched path.
      if (rows != 0 && FusedMixer(l.hc_ffn, rows) &&
          pending_combine_.mixer == nullptr && !res_deferred_ &&
          !defer_residual_ && !moe_pending_) {
        DropReadyQ8();
        Combine(base.res, l.hc_ffn.norm.f32(), rows, nullptr, &l.hc_ffn);
        mix_next_ = &l.router;
        const bool ffn_mixed = HcMix(l.hc_ffn, base.res, true, base.mixed,
                                     base.inject, rows, error);
        mix_next_ = nullptr;
        if (!ffn_mixed)
          return false;
      } else {
        CombineBatch(base.res, l.hc_ffn.norm.f32(), rows);
        if (!HcMixBatch(l.hc_ffn, base.res, true, base.mixed, base.inject, rows,
                        error))
          return false;
      }
      // As a single session's decode: the MoE epilogue and the combine run
      // inside the next layer's fused attention mixer.
      const DeviceMixer* next_attn =
          il + 1 < c.num_layers && !c.IsPleLayer(il + 1)
              ? &layers[il + 1].hc_attn
              : nullptr;
      const bool fuse_attn =
          next_attn != nullptr && FusedMixer(*next_attn, rows);
      moe_defer_ok_ = fuse_attn;
      const bool moe_ok = MoeBatch(l, base.mixed, base.block_out, rows, error);
      moe_defer_ok_ = false;
      if (!moe_ok) {
        moe_vec_pending_ = false;
        return false;
      }
      const float* next_norm =
          il + 1 < c.num_layers
              ? (c.IsPleLayer(il + 1) ? nullptr
                                      : layers[il + 1].hc_attn.norm.f32())
              : model_->hc_head().norm.f32();
      UseScratch(base);
      if (fuse_attn && pending_combine_.mixer == nullptr && !res_deferred_ &&
          !defer_residual_ && !moe_pending_) {
        DropReadyQ8();
        Combine(base.res, next_norm, rows, nullptr, next_attn);
      } else {
        if (std::exchange(moe_vec_pending_, false))
          PendingMoeEpilogue(rows);
        CombineBatch(base.res, next_norm, rows);
      }
      normed = next_norm != nullptr;
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      UseScratch(RowScratch(base, offsets[i]));
      if (!items[i].session->Cancelled() && items[i].session->mtp_enabled_ &&
          !Check(hipMemcpyAsync(
                     items[i].session->mtp_.target_hidden, s_.res,
                     static_cast<std::size_t>(n) * c.HcDim() * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_),
                 error)) {
        return false;
      }
    }
    UseScratch(base);
    return HcMixBatch(model_->hc_head(), base.res, false, base.mixed, nullptr,
                      rows, error) &&
           DenseBatch(model_->output(), base.mixed, batch_logits_, rows,
                      error) &&
           (plan == nullptr || ReadLoraStatus(batch_logits_, rows, error));
  };
  const PassLora pass_lora{*this, plan};
  std::optional<hip::DeviceLoraPlan::Submission> submission;
  if (plan != nullptr)
    submission.emplace(*plan, stream_);
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error) ||
      (options_.reduce_status && !options_.reduce_status(error))) {
    return false;
  }
  if (plan != nullptr) {
    lora_failed_rows_.resize(rows);
    for (std::uint32_t r = 0; r < rows; ++r)
      lora_failed_rows_[r] = tokens_host_[r] != 0;
    // A wide verification belongs to one session.
    if (wide &&
        std::ranges::find(lora_failed_rows_, true) != lora_failed_rows_.end())
      return Fail(error, "adapted target produced nonfinite logits");
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].session->Cancelled())
      continue;
    auto& session = *items[i].session;
    session.position_ += items[i].tokens.size();
    if (sparse[i]) {
      session.blocks_ = complete[i];
    }
    session.chain_spec_ = chain_gdn && items[i].speculative;
    if (chain_gdn) {
      if (chains[i].flush != 0) {
        session.chain_start_ =
            (session.chain_start_ + session.chain_rows_) % kGdnChainSlots;
        session.chain_rows_ = 0;
      }
      session.chain_rows_ += static_cast<std::uint32_t>(items[i].tokens.size());
      session.gdn_conv_pending_ = 0;
    }
  }
  batch_rows_ = rows;
  wide_rows_ = wide ? rows : 0;
  return true;
}

bool Executor::ReservePrefillBatch(std::span<const PrefillItem> items,
                                   std::string* error) const {
  if (items.empty() || items.size() > kBatchSessions)
    return Fail(error, "prefill batch must contain 1..8 sessions");
  if (hook_ || dflash2())
    return Fail(error, "prefill batch does not take layer hooks or DFlash2");
  std::uint32_t rows = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr)
      return Fail(error, "prefill batch has a null session");
    const auto& session = *item.session;
    const auto n = static_cast<std::uint32_t>(item.tokens.size());
    if (session.owner_ != this || n == 0 || n > pass_rows() ||
        item.logits == nullptr || session.position_ + n > session.max_context_)
      return Fail(error, "invalid session or span in prefill batch");
    for (std::size_t j = 0; j < i; ++j)
      if (items[j].session == item.session)
        return Fail(error, "prefill batch repeats a session");
    rows += n;
  }
  if (rows > options_.max_batch)
    return Fail(error, "prefill batch exceeds the pass width");
  // Back the K/V first and materialize the recurrent state last: a failed
  // MaterializeGdn has already consumed its pending rollback, while a failed
  // EnsureKv unmaps what it started.
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& session = *items[i].session;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    std::string detail;
    if (!EnsureKv(session, session.position_ + n, 0, &detail) ||
        !MaterializeGdn(session, &detail))
      return Fail(error,
                  "shared prefill share " + std::to_string(i) + ": " + detail);
  }
  return true;
}

bool Executor::ForwardPrefillBatch(std::span<const PrefillItem> items,
                                   std::string* error) const {
  const Config& c = config();
  if (items.empty() || items.size() > kBatchSessions)
    return Fail(error, "prefill batch must contain 1..8 sessions");
  // The eager prefill path: no graph capture, no yield hook, no drafter.
  if (hook_ || dflash2())
    return Fail(error, "prefill batch does not take layer hooks or DFlash2");
  PrefillPhase phase(true);
  struct BatchScope {
    const Executor* executor;
    ~BatchScope() { executor->prefill_batch_items_ = 0; }
  } batch_scope{this};
  prefill_batch_items_ = static_cast<std::uint32_t>(items.size());
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  DropReadyQ8();
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<bool, kBatchSessions> sparse{};
  std::array<std::uint32_t, kBatchSessions> complete{};
  std::uint32_t rows = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr)
      return Fail(error, "prefill batch has a null session");
    auto& session = *item.session;
    const auto n = static_cast<std::uint32_t>(item.tokens.size());
    if (session.owner_ != this || n == 0 || n > pass_rows() ||
        item.logits == nullptr ||
        (session.mtp_enabled_ && session.mtp_.position != session.position_) ||
        session.position_ + n > session.max_context_)
      return Fail(error, "invalid session or span in prefill batch");
    for (std::size_t j = 0; j < i; ++j)
      if (items[j].session == item.session)
        return Fail(error, "prefill batch repeats a session");
    for (const auto token : item.tokens)
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size)
        return Fail(error, "token out of range");
    offsets[i] = rows;
    rows += n;
    sparse[i] = c.compress_ratio > 0 && session.position_ + n > c.indexer_top_k;
    complete[i] =
        c.compress_ratio > 0 ? (session.position_ + n) / c.compress_ratio : 0;
  }
  if (rows > options_.max_batch)
    return Fail(error, "prefill batch exceeds the pass width");
  struct WidePassScope {
    const Executor* executor;
    bool wide;
    ~WidePassScope() {
      if (wide) {
        executor->UseScratch(executor->narrow_s_);
        executor->scratch_rows_ = executor->narrow_batch_;
        executor->wide_pass_running_ = false;
      }
    }
  } wide_scope{this, rows > narrow_batch_};
  if (wide_scope.wide) {
    wide_pass_running_ = true;
    // A shared pass runs on the mapped wide set, as a serial wide pass does:
    // AcquireWidePasses(rows) mapped the narrowest set that takes this width.
    const std::size_t set = scratch_arena_->mapped_set();
    scratch_rows_ = wide_set_rows_[set];
    UseScratch(wide_sets_[set]);
  }
  const Scratch base = s_;
  struct RestoreScratch {
    const Executor* executor;
    Scratch scratch;
    ~RestoreScratch() { executor->UseScratch(scratch); }
  } restore{this, base};
  // The same BF16 residual policy as a serial wide prefill pass: each layer
  // but the last may keep the residual as BF16, and the head reads F32.
  struct Res16Scope {
    const Executor* executor;
    ~Res16Scope() {
      executor->res16_ok_ = false;
      executor->res16_live_ = false;
    }
  } res16_scope{this};
  res16_live_ = false;
  const bool res16_pass = options_.bf16_prefill_residual && base.res16 &&
                          WideProjections(rows) && wide_mixer_ &&
                          !prompt_layer_hook_ && !reduce_output_hook_;
  if (ple_pending_ && !WaitPle(error))
    return false;
  FinishPrefetch();
  ngram_owners_.clear();
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    auto& session = *item.session;
    const auto n = static_cast<std::uint32_t>(item.tokens.size());
    // A cancelled share still takes its rows: failing here would fail every
    // peer in the pass, while the scheduler completes the cancelled request
    // after it, as DecodeBatch leaves a cancelled peer to its caller.
    if (!EnsureKv(session, session.position_ + n, 0, error) ||
        !MaterializeGdn(session, error))
      return false;
    session.PreserveSnapshots(session.position_, session.mtp_.position);
    if (session.continuation_hooks_)
      session.continuation_hooks_->BeforeWrite(
          false, session.position_, session.position_ + n, session.blocks_,
          session.position_ + n > c.indexer_top_k
              ? (session.position_ + n) / c.compress_ratio
              : session.blocks_);
    const Session::Control control{session.position_,
                                   session.blocks_,
                                   session.mtp_.position,
                                   -1,
                                   session.mtp_.blocks,
                                   session.gdn_pending_.exchange(0),
                                   {}};
    if (!Check(
            hipMemcpyAsync(session.control_, &control, sizeof(Session::Control),
                           hipMemcpyHostToDevice, stream_),
            error))
      return false;
    ++session.mutation_epoch_;
    session.spec_base_ = session.position_;
    session.spec_tokens_ = 0;
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
    if (c.ple_layer >= 0) {
      ngram_owners_.push_back({n * c.ple_heads, &session.ngram_counters_});
      for (std::size_t t = 0; t < item.tokens.size(); ++t)
        HashNgramRows(
            c, session.ngram_, item.tokens.subspan(t, 1),
            std::span(host_rows_)
                .subspan((offsets[i] + t) * c.ple_heads, c.ple_heads));
    }
  }
  if (c.ple_layer >= 0) {
    if (ngram_ == nullptr ||
        !ngram_->StartRead(std::span(host_rows_).first(rows * c.ple_heads),
                           std::span(host_emb_, static_cast<std::size_t>(rows) *
                                                    c.PleEmbeddingDim()),
                           ngram_owners_))
      return Fail(error, "prefill batch n-gram read could not start");
    ple_pending_ = true;
  }
  const auto body = [&]() -> bool {
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error))
      return false;
    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                base.tokens, base.res, rows, c.hidden_size, c.hc_count,
                stream_);
    for (std::size_t i = 0; i < items.size(); ++i)
      items[i].session->vision_input_.Inject(
          base.res + std::size_t{offsets[i]} * c.HcDim(),
          items[i].session->position_, items[i].tokens.size(), c.hidden_size,
          c.hc_count, stream_);
    const auto& layers = model_->layers();
    bool normed = false;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      // The last layer's row windows and the head read F32 rows.
      if (il + 1 == c.num_layers || c.IsPleLayer(il))
        EnsureRes32(rows);
      res16_ok_ = res16_pass && il + 1 < c.num_layers;
      const DeviceLayer& l = layers[il];
      if (c.IsPleLayer(il)) {
        if (!WaitPle(error))
          return false;
        for (std::size_t i = 0; i < items.size(); ++i) {
          auto& session = *items[i].session;
          const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
          UseScratch(RowScratch(base, offsets[i]));
          if (!Ple(l, session, n, s_.res, false, error, true))
            return false;
        }
        UseScratch(base);
      }
      const auto& heads = l.heads;
      const bool half_only = rows <= options_.max_batch && l.linear &&
                             DenseF16Route(l.ssm_in, rows) &&
                             l.ssm_alpha_beta.type == core::GgmlType::kF16 &&
                             l.ssm_alpha_beta.cols == l.ssm_in.cols;
      mix_next_ = l.linear ? &l.ssm_in : &l.attn_qkv;
      const bool mixed_ok = HcMix(l.hc_attn, base.res, normed, base.mixed,
                                  base.inject, rows, error, half_only);
      mix_next_ = nullptr;
      if (!mixed_ok)
        return false;
      for (std::size_t i = 0; i < items.size(); ++i) {
        auto& session = *items[i].session;
        const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
        auto view = RowScratch(base, offsets[i], heads);
        UseScratch(view);
        UseYarn(session);
        const auto pool = sparse[i] && complete[i] > session.blocks_
                              ? complete[i] - session.blocks_
                              : 0;
        const bool ok =
            l.linear
                ? LinearAttention(l, session.linear_[il], s_.mixed,
                                  s_.block_out, n, false, error, false, true)
                : Attention(l, session.attention_[il], s_.mixed, s_.block_out,
                            n, &session.control_->position,
                            &session.control_->blocks, session.position_, pool,
                            session.max_context_, sparse[i], error, false,
                            false, true);
        if (!ok)
          return false;
      }
      UseScratch(base);
      const float* next_norm =
          il + 1 < c.num_layers
              ? (c.IsPleLayer(il + 1) ? nullptr
                                      : layers[il + 1].hc_attn.norm.f32())
              : nullptr;
      const float* next_inject = next_norm != nullptr
                                     ? InjectWeights(layers[il + 1].hc_attn)
                                     : nullptr;
      defer_residual_ = stages_->MoeDefersEpilogue(StageCtx(&l, rows, error));
      const bool no_f32 = prefill_phase && defer_residual_ &&
                          rows <= options_.max_batch &&
                          l.router.type == core::GgmlType::kF16 &&
                          l.shexp_gate.type == core::GgmlType::kQ8_0 &&
                          l.shexp_up.type == core::GgmlType::kQ8_0;
      Combine(s_.res, l.hc_ffn.norm.f32(), rows, InjectWeights(l.hc_ffn),
              &l.hc_ffn);
      mix_next_ = &l.router;
      const bool ffn_mixed = HcMix(l.hc_ffn, s_.res, true, s_.mixed, s_.inject,
                                   rows, error, false, no_f32);
      mix_next_ = nullptr;
      moe_defer_ok_ = false;
      const bool moe_ok =
          ffn_mixed && Moe(l, s_.mixed, s_.block_out, rows, error);
      if (!moe_ok) {
        moe_vec_pending_ = false;
        return false;
      }
      if (il + 1 < c.num_layers)
        Prefetch(rows, &layers[il + 1].hc_attn.down, kPrefetchMixerBytes);
      Combine(s_.res, next_norm, rows, next_inject,
              il + 1 < c.num_layers ? &layers[il + 1].hc_attn : nullptr);
      normed = next_norm != nullptr;
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      auto& session = *items[i].session;
      UseScratch(RowScratch(base, offsets[i] + n - 1));
      if (session.mtp_enabled_) {
        const auto kept = std::min<std::size_t>(n, options_.max_speculative);
        if (!Check(
                hipMemcpyAsync(
                    session.mtp_.target_hidden,
                    base.res + std::size_t{offsets[i] + n - kept} * c.HcDim(),
                    std::size_t{kept} * c.HcDim() * sizeof(float),
                    hipMemcpyDeviceToDevice, stream_),
                error))
          return false;
      }
      PrefillPhase head_phase(false);
      if (!HcMix(model_->hc_head(), s_.res, false, s_.mixed, nullptr, 1,
                 error) ||
          !Dense(model_->output(), s_.mixed, s_.logits, 1, error) ||
          !Check(hipMemcpyAsync(
                     logits_host_, s_.logits,
                     static_cast<std::size_t>(c.vocab_size) * sizeof(float),
                     hipMemcpyDeviceToHost, stream_),
                 error) ||
          !Check(hipStreamSynchronize(stream_), error))
        return false;
      std::copy_n(logits_host_, c.vocab_size, items[i].logits);
    }
    UseScratch(base);
    return true;
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    throw;
  }
  if (!ok)
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& session = *items[i].session;
    session.position_ += static_cast<std::uint32_t>(items[i].tokens.size());
    if (sparse[i])
      session.blocks_ = complete[i];
    session.chain_spec_ = false;
    if (session.mtp_enabled_ && items[i].tokens.size() > 1) {
      // Each item's draft block is a pass of its own: the narrowed-input
      // caches describe whichever item last wrote s_.mixed, and equal-sized
      // items would otherwise reuse the previous item's rows.
      half_src_ = nullptr;
      q8t_src_ = nullptr;
      PrefillPhase draft_phase(false);
      if (!MtpForward(session, items[i].tokens.subspan(1),
                      static_cast<std::int32_t>(offsets[i]), {.kv_only = true},
                      error, base.res))
        return false;
    }
  }
  batch_rows_ = rows;
  return true;
}

bool Executor::SelectBatchLogits(std::uint32_t offset, std::uint32_t rows,
                                 float* logits, std::string* error) const {
  if (rows == 0 || rows > std::max(options_.max_logit_rows, wide_rows_) ||
      offset > batch_rows_ || rows > batch_rows_ - offset) {
    return Fail(error, "logit rows outside the completed decode batch");
  }
  // A failed lane's rows still occupy their place in the batch.
  if (!lora_failed_rows_.empty() &&
      std::any_of(lora_failed_rows_.begin() + offset,
                  lora_failed_rows_.begin() + offset + rows,
                  [](bool failed) { return failed; }))
    return Fail(error, "adapted target produced nonfinite logits");
  const std::size_t vocab = config().vocab_size;
  selected_logits_ = batch_logits_ + static_cast<std::size_t>(offset) * vocab;
  if (defer_rows_ && rows == 1 && logits != nullptr) {
    float* staging = StagingRow(logits, error);
    return staging != nullptr &&
           Check(
               hipMemcpyAsync(staging, selected_logits_, vocab * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               error);
  }
  // The pinned staging buffer holds max_logit_rows rows; a wide
  // verification's rows download through it in pieces. Rows an earlier lane
  // deferred into it reach their destinations first.
  if (logits != nullptr && !deferred_rows_.empty() && !WaitDeferredRows(error))
    return false;
  for (std::uint32_t first = 0; logits != nullptr && first < rows;
       first += options_.max_logit_rows) {
    const std::size_t count =
        std::min(options_.max_logit_rows, rows - first) * vocab;
    if (!Check(hipMemcpyAsync(logits_host_, selected_logits_ + first * vocab,
                              count * sizeof(float), hipMemcpyDeviceToHost,
                              stream_),
               error) ||
        !Drained("batch download", error)) {
      return false;
    }
    std::copy_n(logits_host_, count, logits + first * vocab);
  }
  return true;
}

float* Executor::StagingRow(float* destination, std::string* error) const {
  if (!defer_rows_)
    return logits_host_;
  if (deferred_rows_.size() == options_.max_logit_rows &&
      !WaitDeferredRows(error))
    return nullptr;
  deferred_rows_.push_back(destination);
  return logits_host_ +
         (deferred_rows_.size() - 1) * std::size_t{config().vocab_size};
}

void Executor::BeginDeferredRows() const {
  deferred_rows_.clear();
  deferred_rows_.reserve(options_.max_logit_rows);
  defer_rows_ = true;
}

bool Executor::FlushDeferredRows(std::string* error) const {
  defer_rows_ = false;
  return WaitDeferredRows(error);
}

bool Executor::WaitDeferredRows(std::string* error) const {
  const bool ok = Check(hipStreamSynchronize(stream_), error);
  const std::size_t vocab = config().vocab_size;
  for (std::size_t i = 0; ok && i < deferred_rows_.size(); ++i)
    std::copy_n(logits_host_ + i * vocab, vocab, deferred_rows_[i]);
  deferred_rows_.clear();
  return ok;
}

bool Executor::BatchGreedyPredictions(std::span<ArgmaxCandidate> predictions,
                                      std::string* error) const {
  const auto rows = static_cast<std::uint32_t>(predictions.size());
  if (rows == 0 || rows > batch_rows_ || rows > kArgmaxParts ||
      s_.mtp_ids == nullptr)
    return Fail(error, "invalid batched greedy verification request");
  const auto vocab = config().vocab_size;
  // GreedyMtpPredictions' unpenalized route over every row at once. Each
  // row's argmax (lowest index among equal finite maxima) and its gathered
  // logit do not depend on the other rows; the proposal buffers are free
  // until the next draft head.
  gufo::hip::LaunchBatchedGPUArgmax(
      batch_logits_, s_.mtp_ids, rows, vocab,
      {reinterpret_cast<float*>(s_.mtp_scratch_ids),
       MtpCandidateWorkspaceSize(vocab)},
      stream_);
  GatherArgmaxCandidates(batch_logits_, s_.mtp_ids, s_.mtp_argmax, rows, vocab,
                         stream_);
  const bool copied = Check(
      hipMemcpyAsync(predictions.data(), s_.mtp_argmax,
                     predictions.size_bytes(), hipMemcpyDeviceToHost, stream_),
      error);
  const bool completed = Check(hipStreamSynchronize(stream_), error);
  return copied && completed;
}

}  // namespace gufo::models::qwen4exp::rocm
