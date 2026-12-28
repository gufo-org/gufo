// One prompt pass over several sessions' whole prompts, for their hidden rows.
//
// Rows are independent in the embedding, the hyper-connection mixes and the
// FFN: they run once over all rows, so the routed experts' weights are read
// once. Everything that looks at other rows (n-gram history, recurrence,
// attention) runs per session, on its own rows, as in a pass of its own.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {

bool Executor::ReadPackNgrams(std::span<const PackItem> items,
                              std::string* error_msg) const {
  if (ple_pending_ && !WaitPle(error_msg))
    return false;
  FinishPrefetch();
  const Config& c = config();
  std::vector<NgramGatherOwner> owners;
  std::size_t rows = 0;
  for (const auto& item : items) {
    const std::size_t count = item.tokens.size() * c.ple_heads;
    HashNgramRows(c, item.session->ngram_, item.tokens,
                  std::span<std::uint32_t>(host_rows_.data() + rows, count));
    owners.push_back({count, &item.session->ngram_counters_});
    rows += count;
  }
  ple_cold_ = true;
  ple_pending_ = ngram_->StartRead(
      std::span<const std::uint32_t>(host_rows_.data(), rows),
      std::span<float>(host_emb_, rows / c.ple_heads * c.PleEmbeddingDim()),
      owners);
  if (!ple_pending_)
    AssignError(error_msg, "n-gram table read could not start");
  return ple_pending_;
}

bool Executor::PacksExperts(const DeviceModel& model) {
  const auto q8 = [](const DeviceTensor& w) {
    return w.format_state == nullptr && w.type == GgmlType::kQ8_0;
  };
  return std::ranges::all_of(model.layers(), [&](const DeviceLayer& l) {
    return q8(l.ffn_gate_exps) && q8(l.ffn_up_exps) && q8(l.ffn_down_exps);
  });
}

std::uint64_t Executor::PackGrowthBytes(const DeviceModel& planned,
                                        Options options, std::uint32_t sessions,
                                        std::uint32_t context,
                                        std::uint64_t vision_bytes) {
  if (sessions == 0 || !PacksExperts(planned))
    return 0;
  options.max_context = context;
  const auto need = Count(planned, options, core::SessionMode::kAutoregressive);
  return sessions * (need.session_bytes + need.session_host_bytes +
                     need.session_growth_bytes + vision_bytes);
}

bool Executor::CanPack() const {
  return pair_.scratch.res == nullptr && !dflash2() &&
         (config().ple_layer < 0 || ngram_ != nullptr) && PacksExperts(*model_);
}

bool Executor::ForwardPack(std::span<PackItem> items,
                           std::string* error_msg) const {
  const Config& c = config();
  const auto fail = [&](const char* message) {
    AssignError(error_msg, message);
    return false;
  };
  std::vector<std::uint32_t> offsets;
  std::size_t total = 0;
  for (const auto& item : items) {
    const auto n = item.tokens.size();
    if (item.session == nullptr || item.hidden == nullptr || n == 0)
      return fail("a packed prompt needs a session, tokens and a sink");
    auto& session = *item.session;
    if (session.owner_ != this || session.position_ != 0 ||
        n > session.max_context_ || session.mtp_enabled_ ||
        session.lora_ != nullptr || session.continuation_hooks_)
      return fail("a packed prompt needs a fresh autoregressive session");
    if (std::ranges::count(items, item.session, &PackItem::session) != 1)
      return fail("a session can hold one packed prompt");
    for (const auto t : item.tokens) {
      if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size)
        return fail("token out of range");
    }
    offsets.push_back(static_cast<std::uint32_t>(total));
    total += n;
  }
  if (items.empty() || items.size() > kMaxPackItems || total > narrow_batch())
    return fail("the packed prompts exceed one batch");
  if (!CanPack() || prompt_layer_hook_ || reduce_output_hook_)
    return fail("this model cannot pack prompts");

  const auto rows = static_cast<std::uint32_t>(total);
  screened_rows_ = 0;
  PrefillPhase phase(true);
  hidden_pass_ = true;
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  DropReadyQ8();
  const Scratch base = s_;
  // Work in flight reads the pinned buffers and the scratch: an early return
  // drains it. Every exit restores the whole view.
  struct Scope {
    const Executor* executor;
    const Scratch& base;
    bool completed{false};
    ~Scope() {
      executor->JoinPrefetch();
      if (!completed) {
        if (executor->ple_pending_)
          (void)executor->WaitPle(nullptr);
        (void)hipStreamSynchronize(executor->stream_);
        executor->defer_residual_ = false;
        executor->res_deferred_ = false;
        executor->DropReadyQ8();
      }
      executor->UseScratch(base);
      executor->hidden_pass_ = false;
      executor->res16_ok_ = false;
      executor->res16_live_ = false;
    }
  } scope{this, base};

  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& session = *items[i].session;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    session.screen_pass_ = 0;
    if (!EnsureKv(session, n, 0, error_msg))
      return false;
    session.PreserveSnapshots(0, session.mtp_.position);
    ++session.mutation_epoch_;
    session.spec_base_ = 0;
    session.spec_tokens_ = 0;
    if (!MaterializeGdn(session, error_msg))
      return false;
    Session::Control control{};
    control.blocks = session.blocks_;
    control.hidden_row = -1;
    control.gdn_keep = session.gdn_pending_.exchange(0);
    if (!Check(hipMemcpyWithStream(session.control_, &control, sizeof(control),
                                   hipMemcpyHostToDevice, stream_),
               "control upload", error_msg))
      return false;
    std::ranges::copy(items[i].tokens, tokens_host_ + offsets[i]);
  }
  if (c.ple_layer >= 0 && !ReadPackNgrams(items, error_msg))
    return false;
  if (!Check(
          hipMemcpyAsync(s_.tokens, tokens_host_, total * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, stream_),
          "token upload", error_msg))
    return false;
  EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
              s_.tokens, s_.res, rows, c.hidden_size, c.hc_count, stream_);
  // A member that fails leaves its rows in the pass, unused: no other row
  // reads them.
  const auto attempt = [](PackItem& item, const auto& step) {
    try {
      if (!step(&item.error) && item.error.empty())
        item.error = "the packed prompt failed";
    } catch (const std::exception& e) {
      item.error = *e.what() != 0 ? e.what() : "the packed prompt failed";
    }
  };
  for (std::size_t i = 0; i < items.size(); ++i) {
    attempt(items[i], [&](std::string* error) {
      if (!items[i].session->CheckCancellation(error))
        return false;
      items[i].session->vision_input_.Inject(
          s_.res + std::size_t{offsets[i]} * c.HcDim(), 0,
          items[i].tokens.size(), c.hidden_size, c.hc_count, stream_);
      return true;
    });
  }

  // Runs `step` for every live session with the scratch view of its rows. The
  // shared stages keep no cached activations across it.
  const auto each = [&](const auto& step) {
    const bool half_norms = xn_half_;
    bool ok = true;
    for (std::size_t i = 0; ok && i < items.size(); ++i) {
      if (!items[i].error.empty())
        continue;
      UseScratch(RowScratch(base, offsets[i]));
      ok = step(*items[i].session,
                static_cast<std::uint32_t>(items[i].tokens.size()));
    }
    UseScratch(base);
    xn_half_ = half_norms;
    return ok;
  };

  const auto& layers = model_->layers();
  bool normed = false;
  const bool res16_pass =
      options_.bf16_prefill_residual && s_.res16 && wide_mixer_;
  gdn_keep_ = nullptr;
  gdn_chain_ = nullptr;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const DeviceLayer& l = layers[il];
    bool live = false;
    for (auto& item : items) {
      if (item.error.empty())
        attempt(item, [&](std::string* error) {
          return item.session->CheckCancellation(error);
        });
      live = live || item.error.empty();
    }
    if (!live)
      return true;  // the scope drains what is queued
    if (il + 1 == c.num_layers || c.IsPleLayer(il))
      EnsureRes32(rows);
    res16_ok_ = res16_pass && il + 1 < c.num_layers;
    if (c.IsPleLayer(il)) {
      if (!WaitPle(error_msg) || !each([&](Session& session, std::uint32_t n) {
            return Ple(l, session, n, s_.res, false, error_msg, true);
          }))
        return false;
    }
    // The sessions choose their projections by their own row counts, so the
    // mix keeps its F32 rows beside the F16 ones.
    mix_next_ = l.linear ? &l.ssm_in : &l.attn_qkv;
    Prefetch(rows, mix_next_, kPrefetchRowsInputBytes);
    const bool mixed =
        HcMix(l.hc_attn, s_.res, normed, s_.mixed, s_.inject, rows, error_msg);
    mix_next_ = nullptr;
    if (!mixed)
      return false;
    if (!each([&](Session& session, std::uint32_t n) {
          if (l.linear) {
            gdn_table_ = session.rollback_table_;
            gdn_layers_ = session.linear_.data();
            return LinearAttention(l, session.linear_[il], s_.mixed,
                                   s_.block_out, n, false, error_msg);
          }
          UseYarn(session);
          return Attention(
              l, session.attention_[il], s_.mixed, s_.block_out, n,
              &session.control_->position, &session.control_->blocks, 0,
              c.compress_ratio > 0 ? n / c.compress_ratio : 0,
              session.max_context_, c.compress_ratio > 0 && n > c.indexer_top_k,
              error_msg);
        }))
      return false;
    const float* next_norm = NextNorm(il);
    const float* next_inject =
        next_norm != nullptr ? InjectWeights(layers[il + 1].hc_attn) : nullptr;
    const auto* next_mixer =
        il + 1 < c.num_layers ? &layers[il + 1].hc_attn : nullptr;
    if (!FfnOutput(l, rows, false, error_msg))
      return false;
    if (next_mixer != nullptr)
      Prefetch(rows, &next_mixer->down, kPrefetchMixerBytes);
    Combine(s_.res, next_norm, rows, next_inject, next_mixer);
    normed = next_norm != nullptr;
  }
  res16_ok_ = false;
  EnsureRes32(rows);
  if (!HcMix(model_->hc_head(), s_.res, false, s_.mixed, nullptr, rows,
             error_msg))
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (!items[i].error.empty())
      continue;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    attempt(items[i], [&](std::string* error) {
      return (*items[i].hidden)(
          {0, n, c.hidden_size,
           s_.mixed + std::size_t{offsets[i]} * c.hidden_size, stream_},
          error);
    });
  }
  if (!Drained("packed forward", error_msg))
    return false;
  for (const auto& item : items) {
    if (!item.error.empty())
      continue;
    auto& session = *item.session;
    session.position_ = static_cast<std::uint32_t>(item.tokens.size());
    if (c.compress_ratio > 0)
      session.blocks_ = session.position_ / c.compress_ratio;
  }
  scope.completed = true;
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
