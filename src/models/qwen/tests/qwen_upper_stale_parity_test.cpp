// Deterministic synthetic-weight GPU parity test for Mica `--long-input`
// (`upper_stale_cut`) prefill.
//
// Constructs an in-memory 8-layer Qwen3.5 model (full_attention_interval=4,
// head_dim=256, rotary_dim=64, ssm_state_size=128, ssm_value_size=128, cut=4)
// and verifies six parity & safety invariants against an independent CPU/FP32
// upper-stale reference:
//   (1A) Row-split GDN stale parity (LaunchBatchedSSMConvRecurrenceRowSplit
//        null-epilogue path) vs independent CPU reference (both FP32-KV and
//        Production FP16-KV policies) + recurrent state tensor parity
//   (1B) Forced fallback GDN stale parity (LaunchSSMConvRecurrenceRows) vs
//        row-split path & CPU reference
//   (1C) Multi-chunk stale invariance (both explicit interior chunks and
//        crossing GetMaxPromptBatch() == 4096 inside ForwardPromptBatch)
//   (1D) SaveState() + ForwardSharedPrefixSuffixBatch() on stale-prefilled
//        prefix vs sequential RestoreState() + ForwardPromptBatch() +
//        ComputeSubsetLogits()
//   (1E) Invariant guards: SetUpperStaleCut(4) throws std::invalid_argument on
//        compute_logits=true AND on capture_prompt_hidden_=true
//   (1F) Reset() hygiene: stale pass -> Reset() -> exact pass matches fresh
//        exact pass bit-for-bit.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/kernels/ops/ssm.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/models/qwen/forward.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/modules/embed.hpp"
#include "src/models/qwen/modules/unembed.hpp"
#include "src/models/qwen/ssm.hpp"
#include "src/models/qwen/state.hpp"
#include "src/runtime/hip/hip_utils.hpp"
#include "src/runtime/model/model_config.hpp"

namespace gufo::hip {
class QwenGpuExecutorTestAccess {
public:
  static QwenGpuArena& MutableArena(QwenGpuExecutor& exec) noexcept {
    return exec.arena_;
  }
  static const QwenGpuArena& Arena(const QwenGpuExecutor& exec) noexcept {
    return exec.arena_;
  }
};
}  // namespace gufo::hip

namespace {

using namespace gufo;
using Token = tokenization::TokenId;
using Executor = hip::QwenGpuExecutor;
using Access = hip::QwenGpuExecutorTestAccess;

constexpr std::uint32_t kStaleCut = 4;
constexpr float kEps = 1e-6F;
constexpr float kParityTol = 1e-4F;

void Require(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

struct HipDeleter {
  void operator()(void* ptr) const noexcept {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
    }
  }
};

struct ForceSsmFallbackGuard {
  hip::QwenGpuArena* arena;
  float* saved_kq_scales;
  explicit ForceSsmFallbackGuard(Executor& exec) noexcept
      : arena(&Access::MutableArena(exec)),
        saved_kq_scales(arena->d_ssm_kq_scales) {
    arena->d_ssm_kq_scales = nullptr;
  }
  ~ForceSsmFallbackGuard() { arena->d_ssm_kq_scales = saved_kq_scales; }
  ForceSsmFallbackGuard(const ForceSsmFallbackGuard&) = delete;
  ForceSsmFallbackGuard& operator=(const ForceSsmFallbackGuard&) = delete;
};

float RoundFp16(float x) noexcept {
  return __half2float(__float2half(x));
}

float MaxAbsDiff(std::span<const float> a, std::span<const float> b) {
  Require(a.size() == b.size(), "MaxAbsDiff size mismatch");
  float max_diff = 0.0F;
  for (std::size_t i = 0; i < a.size(); ++i) {
    Require(std::isfinite(a[i]) && std::isfinite(b[i]),
            "non-finite value at index " + std::to_string(i));
    max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
  }
  return max_diff;
}

bool BitEqual(std::span<const float> a, std::span<const float> b) noexcept {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

core::ModelConfig MakeSyntheticQwenConfig(std::uint32_t context_length) {
  core::ModelConfig c;
  c.architecture = "qwen35";
  c.model_name = "synthetic-qwen-upper-stale";
  c.num_layers = 8;
  c.hidden_size = 256;
  c.intermediate_size = 512;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 2;
  c.head_dim = 256;
  c.vocab_size = 256;
  c.context_length = context_length;
  c.full_attention_interval = 4;
  c.mtp_num_layers = 0;
  c.ssm_conv_kernel = 4;
  c.ssm_state_size = 128;
  c.ssm_group_count = 2;
  c.ssm_time_step_rank = 4;
  c.ssm_inner_size = 512;  // SsmValueSize() = 512 / 4 = 128 -> row-split active
  c.rotary_dim = 64;
  c.rope_theta = 10000000.0F;
  c.rope_scale = 1.0F;
  c.is_text_only = true;
  Require(c.IsValidQwen(), "synthetic config must satisfy IsValidQwen()");
  Require(hip::IsDeltaNetRowSplitSupported(c.ssm_state_size, c.SsmValueSize()),
          "synthetic config must activate row-split DeltaNet");
  return c;
}

struct SyntheticModelBundle {
  core::ModelConfig config;
  std::vector<float> host_pool;
  models::QwenModelWeights host_weights;
  std::shared_ptr<const hip::QwenGpuModel> gpu_model;
};

SyntheticModelBundle BuildSyntheticModel(std::uint32_t context_length,
                                         std::uint32_t seed = 0x51A1E042U) {
  SyntheticModelBundle out;
  out.config = MakeSyntheticQwenConfig(context_length);
  const auto& c = out.config;
  out.host_weights.config = c;

  const std::size_t hidden = c.hidden_size;
  const std::size_t vocab = c.vocab_size;
  const std::size_t inter = c.intermediate_size;
  const std::size_t attn = c.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(c.num_key_value_heads) * c.head_dim;
  const std::size_t qkv = c.SsmQkvSize();
  const std::size_t inner = c.ssm_inner_size;
  const std::size_t rank = c.ssm_time_step_rank;

  std::size_t total = (vocab * hidden) + hidden;
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    const bool full = ((i + 1) % c.full_attention_interval) == 0;
    total += hidden + hidden;                  // attn_norm, ffn_norm
    total += inter * hidden + inter * hidden;  // ffn_gate, ffn_up
    total += hidden * inter;                   // ffn_down
    if (full) {
      total += 2 * attn * hidden;          // attn_q (Q + gate)
      total += kv * hidden + kv * hidden;  // attn_k, attn_v
      total += hidden * attn;              // attn_output
      total += c.head_dim + c.head_dim;    // attn_q_norm, attn_k_norm
    } else {
      total += qkv * hidden;                   // attn_qkv
      total += inner * hidden;                 // attn_gate
      total += rank;                           // ssm_a
      total += qkv * c.ssm_conv_kernel;        // ssm_conv1d
      total += rank;                           // ssm_dt
      total += rank * hidden + rank * hidden;  // ssm_alpha, ssm_beta
      total += c.SsmValueSize();               // ssm_norm
      total += hidden * inner;                 // ssm_out
    }
  }

  out.host_pool.assign(total, 0.0F);
  std::mt19937 rng(seed);
  std::size_t cur = 0;

  auto alloc_uniform = [&](std::size_t n, float lo, float hi) {
    Require(cur + n <= out.host_pool.size(), "synthetic weight pool overflow");
    std::uniform_real_distribution<float> dist(lo, hi);
    for (std::size_t i = 0; i < n; ++i) {
      out.host_pool[cur + i] = dist(rng);
    }
    models::QwenTensorRef ref{out.host_pool.data() + cur, core::GgmlType::kF32,
                              n};
    cur += n;
    return ref;
  };
  auto alloc_proj = [&](std::size_t rows, std::size_t cols) {
    const float scale = 0.5F / std::sqrt(static_cast<float>(cols));
    return alloc_uniform(rows * cols, -scale, scale);
  };

  out.host_weights.token_embd = alloc_uniform(vocab * hidden, -0.35F, 0.35F);
  out.host_weights.output_norm = alloc_uniform(hidden, 0.75F, 1.25F);
  out.host_weights.output = out.host_weights.token_embd;

  out.host_weights.layers.resize(c.num_layers);
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    const bool full = ((i + 1) % c.full_attention_interval) == 0;
    auto& l = out.host_weights.layers[i];
    l.is_full_attention = full;
    l.attn_norm = alloc_uniform(hidden, 0.75F, 1.25F);
    l.ffn_norm = alloc_uniform(hidden, 0.75F, 1.25F);
    l.ffn_gate = alloc_proj(inter, hidden);
    l.ffn_up = alloc_proj(inter, hidden);
    l.ffn_down = alloc_proj(hidden, inter);
    if (full) {
      l.attn_q = alloc_proj(2 * attn, hidden);
      l.attn_k = alloc_proj(kv, hidden);
      l.attn_v = alloc_proj(kv, hidden);
      l.attn_output = alloc_proj(hidden, attn);
      l.attn_q_norm = alloc_uniform(c.head_dim, 0.75F, 1.25F);
      l.attn_k_norm = alloc_uniform(c.head_dim, 0.75F, 1.25F);
    } else {
      l.attn_qkv = alloc_proj(qkv, hidden);
      l.attn_gate = alloc_proj(inner, hidden);
      // Strictly negative decay rates keep recurrent state bounded across 4k+.
      l.ssm_a = alloc_uniform(rank, -0.40F, -0.05F);
      l.ssm_conv1d = alloc_uniform(qkv * c.ssm_conv_kernel, -0.25F, 0.25F);
      l.ssm_dt = alloc_uniform(rank, -0.50F, 0.50F);
      l.ssm_alpha = alloc_proj(rank, hidden);
      l.ssm_beta = alloc_proj(rank, hidden);
      l.ssm_norm = alloc_uniform(c.SsmValueSize(), 0.75F, 1.25F);
      l.ssm_out = alloc_proj(hidden, inner);
    }
  }
  Require(cur == total, "synthetic weight pool size mismatch");

  // Upload the entire host pool into one owned device region and remap
  // pointers.
  const std::size_t pool_bytes = out.host_pool.size() * sizeof(float);
  void* d_pool = nullptr;
  HIP_CHECK(hipMalloc(&d_pool, pool_bytes));
  HIP_CHECK(hipMemcpy(d_pool, out.host_pool.data(), pool_bytes,
                      hipMemcpyHostToDevice));

  const auto* host_base =
      reinterpret_cast<const std::uint8_t*>(out.host_pool.data());
  auto* dev_base = static_cast<std::uint8_t*>(d_pool);
  auto remap = [&](models::QwenTensorRef& ref) {
    if (ref.data == nullptr)
      return;
    const auto offset = static_cast<std::size_t>(
        reinterpret_cast<const std::uint8_t*>(ref.data) - host_base);
    ref.data = dev_base + offset;
  };

  models::QwenModelWeights dev_weights = out.host_weights;
  remap(dev_weights.token_embd);
  remap(dev_weights.output_norm);
  remap(dev_weights.output);
  for (auto& l : dev_weights.layers) {
    remap(l.attn_norm);
    remap(l.ffn_norm);
    remap(l.ffn_gate);
    remap(l.ffn_up);
    remap(l.ffn_down);
    remap(l.attn_q);
    remap(l.attn_k);
    remap(l.attn_v);
    remap(l.attn_output);
    remap(l.attn_q_norm);
    remap(l.attn_k_norm);
    remap(l.attn_qkv);
    remap(l.attn_gate);
    remap(l.ssm_a);
    remap(l.ssm_conv1d);
    remap(l.ssm_dt);
    remap(l.ssm_alpha);
    remap(l.ssm_beta);
    remap(l.ssm_norm);
    remap(l.ssm_out);
  }

  std::vector<std::string> vocab_tokens;
  vocab_tokens.reserve(vocab);
  for (std::size_t i = 0; i < vocab; ++i) {
    vocab_tokens.push_back("t" + std::to_string(i));
  }
  std::string tok_err;
  auto tok = tokenization::QwenTokenizer::CreateFromVocabulary(vocab_tokens, {},
                                                               {}, &tok_err);
  Require(tok != nullptr, "CreateFromVocabulary failed: " + tok_err);

  std::vector<hip::QwenGpuWeightRegion> regions;
  regions.push_back(hip::QwenGpuWeightRegion{
      .host_data = out.host_pool.data(),
      .device_data = d_pool,
      .host_copy = nullptr,
      .size = pool_bytes,
      .owns_device_allocation = true,
  });

  out.gpu_model = std::make_shared<const hip::QwenGpuModel>(
      nullptr, std::move(dev_weights),
      std::shared_ptr<const tokenization::QwenTokenizer>(std::move(tok)),
      std::move(regions));
  return out;
}

std::vector<Token> MakeTokens(std::size_t count, std::uint64_t seed,
                              std::uint32_t vocab_size) {
  std::vector<Token> tokens(count);
  for (auto& tok : tokens) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    tok = static_cast<Token>((seed >> 33) % vocab_size);
  }
  return tokens;
}

// Independent CPU/FP32 upper-stale reference model.
// - For non-stale tokens, every layer 0..L-1 runs full attention/SSM + FFN.
// - For stale tokens (with `stale_cut > 0`), layers 0..stale_cut-1 run full;
//   layers stale_cut..L-1 read the layer-`stale_cut` input hidden state,
//   update ONLY their KV cache or GDN conv/recurrent state, and leave the
//   hidden residual untouched.
class CpuUpperStaleReference {
public:
  CpuUpperStaleReference(const models::QwenModelWeights& weights,
                         std::uint32_t max_context, bool fp16_kv_round)
      : weights_(weights),
        config_(weights.config),
        fp16_kv_round_(fp16_kv_round),
        kv_cache_(config_.FullAttentionLayerCount(),
                  config_.num_key_value_heads, max_context, config_.head_dim),
        ssm_cache_(config_.num_layers, config_.SsmQkvSize(),
                   config_.ssm_conv_kernel, config_.ssm_time_step_rank,
                   config_.ssm_state_size, config_.SsmValueSize()),
        arena_(config_) {}

  void StepToken(Token token_id, std::uint32_t pos, std::uint32_t stale_cut,
                 std::span<float> logits_out) {
    const models::qwen::CpuModuleContext module_ctx;
    models::qwen::EmbedForward(module_ctx, token_id, weights_.token_embd,
                               config_.hidden_size, arena_.hidden);

    for (std::uint32_t l = 0; l < config_.num_layers; ++l) {
      const auto& layer = weights_.layers[l];
      const bool stale_layer = stale_cut > 0 && l >= stale_cut;
      if (!stale_layer) {
        models::ForwardLayer(arena_.hidden, layer, config_, kv_cache_,
                             ssm_cache_, l, pos, arena_);
        if (fp16_kv_round_ && layer.is_full_attention) {
          RoundKvAtPos(l / config_.full_attention_interval, pos);
        }
      } else {
        // Stale layer reads layer-`stale_cut` hidden state without mutating it.
        models::ForwardRMSNorm(arena_.hidden, layer.attn_norm, kEps,
                               arena_.normed);
        if (layer.is_full_attention) {
          UpdateStaleFullAttentionKv(layer, l, pos);
        } else {
          UpdateStaleGdnState(layer, l);
        }
      }
    }

    if (!logits_out.empty()) {
      const models::qwen::CpuLayerContext layer_ctx(config_, arena_);
      models::qwen::UnembedForward(layer_ctx, weights_.output_norm,
                                   weights_.output, arena_.hidden, logits_out);
    }
  }

  std::vector<float> RunSequence(std::span<const Token> tokens,
                                 std::size_t stale_lo, std::size_t stale_hi,
                                 std::uint32_t stale_cut) {
    std::vector<float> logits(config_.vocab_size, 0.0F);
    for (std::size_t pos = 0; pos < tokens.size(); ++pos) {
      const std::uint32_t cut =
          (pos >= stale_lo && pos < stale_hi) ? stale_cut : 0U;
      const bool last = (pos + 1 == tokens.size());
      StepToken(tokens[pos], static_cast<std::uint32_t>(pos), cut,
                last ? std::span<float>(logits) : std::span<float>{});
    }
    return logits;
  }

  std::vector<float> FlattenGpuOrderedConvState() {
    const std::size_t qkv_dim = config_.SsmQkvSize();
    const std::size_t conv_per_layer = qkv_dim * config_.ssm_conv_kernel;
    const std::size_t ssm_layers =
        config_.num_layers - config_.FullAttentionLayerCount();
    std::vector<float> out(ssm_layers * conv_per_layer, 0.0F);
    for (std::uint32_t l = 0; l < config_.num_layers; ++l) {
      if (weights_.layers[l].is_full_attention)
        continue;
      const std::size_t ssm_idx = config_.SsmLayerIndex(l);
      auto src = ssm_cache_.GetConvState(l);
      std::copy(src.begin(), src.end(), out.begin() + ssm_idx * conv_per_layer);
    }
    return out;
  }

  std::vector<float> FlattenGpuOrderedDeltaNetState() {
    const std::size_t head_elems =
        static_cast<std::size_t>(config_.ssm_state_size) *
        config_.SsmValueSize();
    const std::size_t layer_elems = config_.ssm_time_step_rank * head_elems;
    const std::size_t ssm_layers =
        config_.num_layers - config_.FullAttentionLayerCount();
    std::vector<float> out(ssm_layers * layer_elems, 0.0F);
    for (std::uint32_t l = 0; l < config_.num_layers; ++l) {
      if (weights_.layers[l].is_full_attention)
        continue;
      const std::size_t ssm_idx = config_.SsmLayerIndex(l);
      for (std::uint32_t h = 0; h < config_.ssm_time_step_rank; ++h) {
        auto src = ssm_cache_.GetDeltaNetState(l, h);
        std::copy(src.begin(), src.end(),
                  out.begin() + ssm_idx * layer_elems + h * head_elems);
      }
    }
    return out;
  }

private:
  void RoundKvAtPos(std::uint32_t attn_layer_idx, std::uint32_t pos) {
    for (std::uint32_t kv_h = 0; kv_h < config_.num_key_value_heads; ++kv_h) {
      for (float& x : kv_cache_.GetKeySlice(attn_layer_idx, kv_h, pos)) {
        x = RoundFp16(x);
      }
      for (float& x : kv_cache_.GetValueSlice(attn_layer_idx, kv_h, pos)) {
        x = RoundFp16(x);
      }
    }
  }

  void UpdateStaleFullAttentionKv(const models::QwenLayerWeights& layer,
                                  std::uint32_t layer_idx, std::uint32_t pos) {
    const std::size_t kv_size =
        static_cast<std::size_t>(config_.num_key_value_heads) *
        config_.head_dim;
    models::TensorGEMV(layer.attn_k, arena_.normed, kv_size,
                       config_.hidden_size, arena_.k);
    models::TensorGEMV(layer.attn_v, arena_.normed, kv_size,
                       config_.hidden_size, arena_.v);
    for (std::uint32_t h = 0; h < config_.num_key_value_heads; ++h) {
      auto k_head = arena_.k.subspan(
          static_cast<std::size_t>(h) * config_.head_dim, config_.head_dim);
      models::ForwardRMSNorm(k_head, layer.attn_k_norm, kEps, k_head);
    }
    models::ForwardRoPE({}, arena_.k, /*num_heads=*/0,
                        config_.num_key_value_heads, config_.head_dim,
                        config_.rotary_dim, pos, config_.rope_theta);
    const std::uint32_t attn_layer_idx =
        layer_idx / config_.full_attention_interval;
    for (std::uint32_t kv_h = 0; kv_h < config_.num_key_value_heads; ++kv_h) {
      const auto k_src = arena_.k.subspan(
          static_cast<std::size_t>(kv_h) * config_.head_dim, config_.head_dim);
      const auto v_src = arena_.v.subspan(
          static_cast<std::size_t>(kv_h) * config_.head_dim, config_.head_dim);
      auto k_dst = kv_cache_.GetKeySlice(attn_layer_idx, kv_h, pos);
      auto v_dst = kv_cache_.GetValueSlice(attn_layer_idx, kv_h, pos);
      std::copy(k_src.begin(), k_src.end(), k_dst.begin());
      std::copy(v_src.begin(), v_src.end(), v_dst.begin());
    }
    if (fp16_kv_round_) {
      RoundKvAtPos(attn_layer_idx, pos);
    }
  }

  // Independent GDN conv1d + DeltaNet state-only update (reads ONLY attn_qkv,
  // ssm_alpha, ssm_beta, ssm_conv1d, ssm_a, ssm_dt — never gate/norm/out).
  void UpdateStaleGdnState(const models::QwenLayerWeights& layer,
                           std::uint32_t layer_idx) {
    const std::size_t qkv_dim = config_.SsmQkvSize();
    const std::uint32_t num_k_heads = config_.ssm_group_count;
    const std::uint32_t num_v_heads = config_.ssm_time_step_rank;
    const std::uint32_t key_dim = config_.ssm_state_size;
    const std::uint32_t val_dim = config_.SsmValueSize();
    const std::uint32_t conv_kernel = config_.ssm_conv_kernel;

    models::TensorGEMV(layer.attn_qkv, arena_.normed, qkv_dim,
                       config_.hidden_size, arena_.ssm_qkv);
    std::vector<float> alpha_buf(num_v_heads, 0.0F);
    std::vector<float> beta_buf(num_v_heads, 0.0F);
    models::TensorGEMV(layer.ssm_alpha, arena_.normed, num_v_heads,
                       config_.hidden_size, alpha_buf);
    models::TensorGEMV(layer.ssm_beta, arena_.normed, num_v_heads,
                       config_.hidden_size, beta_buf);

    auto conv_state = ssm_cache_.GetConvState(layer_idx);
    std::vector<float> conv_out(qkv_dim, 0.0F);
    for (std::size_t c = 0; c < qkv_dim; ++c) {
      const std::size_t off = c * conv_kernel;
      for (std::uint32_t k = 1; k < conv_kernel; ++k) {
        conv_state[off + k - 1] = conv_state[off + k];
      }
      conv_state[off + conv_kernel - 1] = arena_.ssm_qkv[c];
      float dot = 0.0F;
      for (std::uint32_t k = 0; k < conv_kernel; ++k) {
        dot += conv_state[off + k] * layer.ssm_conv1d.Get(off + k);
      }
      conv_out[c] = dot / (1.0F + std::exp(-dot));
    }

    const float* k_ptr =
        conv_out.data() + static_cast<std::size_t>(num_k_heads) * key_dim;
    const float* v_ptr =
        conv_out.data() + static_cast<std::size_t>(num_k_heads) * key_dim * 2;

    for (std::uint32_t h = 0; h < num_v_heads; ++h) {
      auto s_matrix = ssm_cache_.GetDeltaNetState(layer_idx, h);
      const std::uint32_t kh_idx = h % num_k_heads;
      const float* k_h = k_ptr + static_cast<std::size_t>(kh_idx) * key_dim;
      const float* v_h = v_ptr + static_cast<std::size_t>(h) * val_dim;

      const float alpha_biased = alpha_buf[h] + layer.ssm_dt.Get(h);
      const float softplus = (alpha_biased > 20.0F)
                                 ? alpha_biased
                                 : std::log1p(std::exp(alpha_biased));
      const float decay = std::exp(softplus * layer.ssm_a.Get(h));
      const float beta_h = 1.0F / (1.0F + std::exp(-beta_buf[h]));

      float k_norm_sq = 0.0F;
      for (std::uint32_t i = 0; i < key_dim; ++i) {
        k_norm_sq += k_h[i] * k_h[i];
      }
      const float inv_k_norm = 1.0F / std::sqrt(k_norm_sq + kEps);

      for (float& s : s_matrix) {
        s *= decay;
      }
      for (std::uint32_t j = 0; j < val_dim; ++j) {
        float* s_row = &s_matrix[static_cast<std::size_t>(j) * key_dim];
        float u_j = 0.0F;
        for (std::uint32_t i = 0; i < key_dim; ++i) {
          u_j += s_row[i] * (k_h[i] * inv_k_norm);
        }
        const float d_j = (v_h[j] - u_j) * beta_h;
        for (std::uint32_t i = 0; i < key_dim; ++i) {
          s_row[i] += d_j * (k_h[i] * inv_k_norm);
        }
      }
    }
  }

  const models::QwenModelWeights& weights_;
  core::ModelConfig config_;
  bool fp16_kv_round_{false};
  models::QwenKvCache kv_cache_;
  models::QwenSsmCache ssm_cache_;
  models::QwenScratchArena arena_;
};

std::vector<float> RunGpuSplit(Executor& exec, std::span<const Token> tokens,
                               std::size_t header_len, std::size_t stale_end,
                               std::uint32_t stale_cut) {
  exec.Reset();
  if (header_len > 0) {
    exec.SetUpperStaleCut(0);
    (void)exec.ForwardPromptBatch(tokens.subspan(0, header_len), 0, false);
  }
  if (stale_end > header_len) {
    exec.SetUpperStaleCut(stale_cut);
    (void)exec.ForwardPromptBatch(
        tokens.subspan(header_len, stale_end - header_len),
        static_cast<std::uint32_t>(header_len), false);
    exec.SetUpperStaleCut(0);
  }
  if (tokens.size() > stale_end) {
    (void)exec.ForwardPromptBatch(tokens.subspan(stale_end),
                                  static_cast<std::uint32_t>(stale_end), true);
  }
  const auto logits = exec.CopyLastLogits();
  return {logits.begin(), logits.end()};
}

std::unique_ptr<void, HipDeleter> PackSubsetRows(
    const hip::QwenGpuModel& model, std::span<const Token> row_ids) {
  const auto& output_w = model.GetWeights().output;
  const std::size_t row_bytes = model.GetConfig().hidden_size * sizeof(float);
  void* d_buf = nullptr;
  HIP_CHECK(hipMalloc(&d_buf, row_ids.size() * row_bytes));
  std::unique_ptr<void, HipDeleter> packed(d_buf);
  const auto* src_base = static_cast<const std::uint8_t*>(output_w.data);
  auto* dst_base = static_cast<std::uint8_t*>(packed.get());
  for (std::size_t i = 0; i < row_ids.size(); ++i) {
    HIP_CHECK(
        hipMemcpy(dst_base + i * row_bytes,
                  src_base + static_cast<std::size_t>(row_ids[i]) * row_bytes,
                  row_bytes, hipMemcpyDeviceToDevice));
  }
  return packed;
}

void RunTests() {
  std::cout << std::scientific << std::setprecision(6);

  // Small context model for tests 1A, 1B, 1C-i, 1D, 1E, 1F.
  const auto bundle = BuildSyntheticModel(/*context_length=*/512);
  const auto& cfg = bundle.config;

  const hip::QwenExecutionPolicy fp32_kv_policy{
      .fuse_qk_norm_rope_kv = true,
      .kv_cache_storage = hip::QwenKvCacheStorage::kFp32,
      .recurrent_state_storage = hip::QwenRecurrentStateStorage::kFp32,
  };
  const hip::QwenExecutionPolicy prod_policy =
      hip::QwenExecutionPolicy::Production();

  std::string err;
  auto exec_fp32 =
      Executor::Create(bundle.gpu_model, &err, 512, fp32_kv_policy);
  Require(exec_fp32 != nullptr, "Executor::Create(fp32_kv) failed: " + err);
  auto exec_prod = Executor::Create(bundle.gpu_model, &err, 512, prod_policy);
  Require(exec_prod != nullptr, "Executor::Create(prod) failed: " + err);

  // -------------------------------------------------------------------------
  // (1A) Row-split GDN stale parity vs independent CPU/FP32 reference
  // -------------------------------------------------------------------------
  const auto tokens_1a = MakeTokens(80, 0x1A001ULL, cfg.vocab_size);
  constexpr std::size_t kHeader1A = 12;
  constexpr std::size_t kStaleEnd1A = 60;  // 48 stale interior tokens

  Require(Access::Arena(*exec_fp32).d_ssm_kq_scales != nullptr &&
              Access::Arena(*exec_fp32).d_ssm_alpha_beta != nullptr,
          "1A requires row-split scratch allocated");

  // Run GPU stale prefix through stale_end to inspect raw conv/DeltaNet states.
  exec_fp32->Reset();
  (void)exec_fp32->ForwardPromptBatch(
      std::span(tokens_1a).subspan(0, kHeader1A), 0, false);
  exec_fp32->SetUpperStaleCut(kStaleCut);
  (void)exec_fp32->ForwardPromptBatch(
      std::span(tokens_1a).subspan(kHeader1A, kStaleEnd1A - kHeader1A),
      static_cast<std::uint32_t>(kHeader1A), false);
  exec_fp32->SetUpperStaleCut(0);
  HIP_CHECK(hipStreamSynchronize(Access::Arena(*exec_fp32).stream));

  CpuUpperStaleReference cpu_ref_state(bundle.host_weights, 512,
                                       /*fp16_kv_round=*/false);
  for (std::size_t pos = 0; pos < kStaleEnd1A; ++pos) {
    cpu_ref_state.StepToken(tokens_1a[pos], static_cast<std::uint32_t>(pos),
                            pos >= kHeader1A ? kStaleCut : 0U, {});
  }
  const auto cpu_conv = cpu_ref_state.FlattenGpuOrderedConvState();
  const auto cpu_dn = cpu_ref_state.FlattenGpuOrderedDeltaNetState();
  std::vector<float> gpu_conv(cpu_conv.size(), 0.0F);
  std::vector<float> gpu_dn(cpu_dn.size(), 0.0F);
  HIP_CHECK(hipMemcpy(gpu_conv.data(),
                      Access::Arena(*exec_fp32).d_ssm_conv_state,
                      gpu_conv.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(gpu_dn.data(),
                      Access::Arena(*exec_fp32).d_ssm_deltanet_state,
                      gpu_dn.size() * sizeof(float), hipMemcpyDeviceToHost));
  const float max_conv_diff = MaxAbsDiff(gpu_conv, cpu_conv);
  const float max_dn_diff = MaxAbsDiff(gpu_dn, cpu_dn);
  Require(max_conv_diff <= kParityTol,
          "1A conv state delta exceeded tolerance: " +
              std::to_string(max_conv_diff));
  Require(max_dn_diff <= kParityTol,
          "1A DeltaNet recurrent state delta exceeded tolerance: " +
              std::to_string(max_dn_diff));

  // Finish exact tail + compare final logits.
  (void)exec_fp32->ForwardPromptBatch(std::span(tokens_1a).subspan(kStaleEnd1A),
                                      static_cast<std::uint32_t>(kStaleEnd1A),
                                      true);
  const auto logits_1a_span = exec_fp32->CopyLastLogits();
  const std::vector<float> gpu_1a_fp32(logits_1a_span.begin(),
                                       logits_1a_span.end());

  CpuUpperStaleReference cpu_ref_fp32(bundle.host_weights, 512,
                                      /*fp16_kv_round=*/false);
  const auto cpu_1a_fp32 =
      cpu_ref_fp32.RunSequence(tokens_1a, kHeader1A, kStaleEnd1A, kStaleCut);
  const float diff_1a_fp32 = MaxAbsDiff(gpu_1a_fp32, cpu_1a_fp32);
  Require(diff_1a_fp32 <= kParityTol, "1A FP32-KV logit delta exceeded 1e-4: " +
                                          std::to_string(diff_1a_fp32));

  // Also check Production (FP16-KV) policy vs FP16-KV CPU reference.
  const auto gpu_1a_prod =
      RunGpuSplit(*exec_prod, tokens_1a, kHeader1A, kStaleEnd1A, kStaleCut);
  CpuUpperStaleReference cpu_ref_fp16kv(bundle.host_weights, 512,
                                        /*fp16_kv_round=*/true);
  const auto cpu_1a_fp16kv =
      cpu_ref_fp16kv.RunSequence(tokens_1a, kHeader1A, kStaleEnd1A, kStaleCut);
  const float diff_1a_prod_vs_fp16ref = MaxAbsDiff(gpu_1a_prod, cpu_1a_fp16kv);
  const float diff_1a_prod_vs_fp32ref = MaxAbsDiff(gpu_1a_prod, cpu_1a_fp32);
  Require(diff_1a_prod_vs_fp16ref <= kParityTol,
          "1A Production(FP16-KV) logit delta exceeded 1e-4 vs FP16-KV ref: " +
              std::to_string(diff_1a_prod_vs_fp16ref));

  // Sanity: stale logits must meaningfully differ from full-exact logits.
  const auto gpu_1a_exact =
      RunGpuSplit(*exec_fp32, tokens_1a, 0, 0, /*stale_cut=*/0);
  const float diff_stale_vs_exact = MaxAbsDiff(gpu_1a_fp32, gpu_1a_exact);
  Require(diff_stale_vs_exact > 1e-3F,
          "1A sanity: stale pass must differ from exact pass");

  std::cout << "[1A] Row-split GDN stale parity PASS: "
            << "conv_max_abs=" << max_conv_diff
            << " deltanet_max_abs=" << max_dn_diff
            << " logit_fp32kv_vs_cpu=" << diff_1a_fp32
            << " logit_prod_vs_fp16ref=" << diff_1a_prod_vs_fp16ref
            << " logit_prod_vs_fp32ref=" << diff_1a_prod_vs_fp32ref
            << " (stale_vs_exact=" << diff_stale_vs_exact << ")\n";

  // -------------------------------------------------------------------------
  // (1B) Forced fallback GDN stale parity (LaunchSSMConvRecurrenceRows)
  // -------------------------------------------------------------------------
  std::vector<float> gpu_1b_fallback;
  {
    ForceSsmFallbackGuard fallback_guard(*exec_fp32);
    gpu_1b_fallback =
        RunGpuSplit(*exec_fp32, tokens_1a, kHeader1A, kStaleEnd1A, kStaleCut);
  }
  const float diff_1b_vs_rowsplit = MaxAbsDiff(gpu_1b_fallback, gpu_1a_fp32);
  const float diff_1b_vs_cpu = MaxAbsDiff(gpu_1b_fallback, cpu_1a_fp32);
  Require(diff_1b_vs_rowsplit <= kParityTol,
          "1B fallback vs row-split delta exceeded 1e-4: " +
              std::to_string(diff_1b_vs_rowsplit));
  Require(diff_1b_vs_cpu <= kParityTol,
          "1B fallback vs CPU delta exceeded 1e-4: " +
              std::to_string(diff_1b_vs_cpu));
  std::cout << "[1B] Fallback GDN stale parity PASS: "
            << "fallback_vs_rowsplit=" << diff_1b_vs_rowsplit
            << " fallback_vs_cpu=" << diff_1b_vs_cpu << "\n";

  // -------------------------------------------------------------------------
  // (1C) Multi-chunk stale invariance
  // -------------------------------------------------------------------------
  // 1C-i: explicit chunk boundaries inside a 160-token stale span vs single
  // pass
  //       and vs CPU/FP32 reference.
  const auto tokens_1c = MakeTokens(192, 0x1C001ULL, cfg.vocab_size);
  constexpr std::size_t kHeader1C = 12;
  constexpr std::size_t kStaleEnd1C = 172;  // 160 stale tokens
  const auto gpu_1c_single =
      RunGpuSplit(*exec_fp32, tokens_1c, kHeader1C, kStaleEnd1C, kStaleCut);

  exec_fp32->Reset();
  (void)exec_fp32->ForwardPromptBatch(
      std::span(tokens_1c).subspan(0, kHeader1C), 0, false);
  exec_fp32->SetUpperStaleCut(kStaleCut);
  (void)exec_fp32->ForwardPromptBatch(
      std::span(tokens_1c).subspan(kHeader1C, 64),
      static_cast<std::uint32_t>(kHeader1C), false);
  (void)exec_fp32->ForwardPromptBatch(
      std::span(tokens_1c).subspan(kHeader1C + 64, 53),
      static_cast<std::uint32_t>(kHeader1C + 64), false);
  (void)exec_fp32->ForwardPromptBatch(
      std::span(tokens_1c).subspan(kHeader1C + 117, 43),
      static_cast<std::uint32_t>(kHeader1C + 117), false);
  exec_fp32->SetUpperStaleCut(0);
  (void)exec_fp32->ForwardPromptBatch(std::span(tokens_1c).subspan(kStaleEnd1C),
                                      static_cast<std::uint32_t>(kStaleEnd1C),
                                      true);
  const auto logits_1c_chunked_span = exec_fp32->CopyLastLogits();
  const std::vector<float> gpu_1c_chunked(logits_1c_chunked_span.begin(),
                                          logits_1c_chunked_span.end());

  CpuUpperStaleReference cpu_ref_1c(bundle.host_weights, 512,
                                    /*fp16_kv_round=*/false);
  const auto cpu_1c =
      cpu_ref_1c.RunSequence(tokens_1c, kHeader1C, kStaleEnd1C, kStaleCut);
  const float diff_1c_chunk_vs_single =
      MaxAbsDiff(gpu_1c_chunked, gpu_1c_single);
  const float diff_1c_chunk_vs_cpu = MaxAbsDiff(gpu_1c_chunked, cpu_1c);
  Require(diff_1c_chunk_vs_single <= kParityTol,
          "1C-i chunked vs single stale delta exceeded 1e-4: " +
              std::to_string(diff_1c_chunk_vs_single));
  Require(diff_1c_chunk_vs_cpu <= kParityTol,
          "1C-i chunked vs CPU delta exceeded 1e-4: " +
              std::to_string(diff_1c_chunk_vs_cpu));

  // 1C-ii: automatic ForwardPromptBatch internal chunk boundary (> 4096 tokens,
  //        crossing kMaxPromptBatch=4096 AND kRowSplitSmallBatch=2048).
  const auto long_bundle = BuildSyntheticModel(/*context_length=*/4300,
                                               /*seed=*/0x51A1E430U);
  auto exec_long =
      Executor::Create(long_bundle.gpu_model, &err, 4300, fp32_kv_policy);
  Require(exec_long != nullptr, "Executor::Create(long) failed: " + err);
  const std::size_t max_batch = exec_long->GetMaxPromptBatch();
  Require(max_batch == 4096, "expected GetMaxPromptBatch() == 4096");
  const auto tokens_4k = MakeTokens(4208, 0x1C4096ULL, cfg.vocab_size);
  constexpr std::size_t kHeader4k = 16;
  constexpr std::size_t kStaleEnd4k = 4176;  // 4160 stale tokens (> 4096)

  // Single ForwardPromptBatch call internally splits 4096 + 64.
  const auto gpu_4k_auto =
      RunGpuSplit(*exec_long, tokens_4k, kHeader4k, kStaleEnd4k, kStaleCut);

  // Explicit split at 2000 + 2160 (exercises both <1,false> and <2,true>
  // tiles).
  exec_long->Reset();
  (void)exec_long->ForwardPromptBatch(
      std::span(tokens_4k).subspan(0, kHeader4k), 0, false);
  exec_long->SetUpperStaleCut(kStaleCut);
  (void)exec_long->ForwardPromptBatch(
      std::span(tokens_4k).subspan(kHeader4k, 2000),
      static_cast<std::uint32_t>(kHeader4k), false);
  (void)exec_long->ForwardPromptBatch(
      std::span(tokens_4k).subspan(kHeader4k + 2000, 2160),
      static_cast<std::uint32_t>(kHeader4k + 2000), false);
  exec_long->SetUpperStaleCut(0);
  (void)exec_long->ForwardPromptBatch(std::span(tokens_4k).subspan(kStaleEnd4k),
                                      static_cast<std::uint32_t>(kStaleEnd4k),
                                      true);
  const auto logits_4k_split_span = exec_long->CopyLastLogits();
  const std::vector<float> gpu_4k_split(logits_4k_split_span.begin(),
                                        logits_4k_split_span.end());
  const float diff_1c_4k = MaxAbsDiff(gpu_4k_auto, gpu_4k_split);
  Require(diff_1c_4k <= kParityTol,
          "1C-ii 4160-token multi-chunk stale delta exceeded 1e-4: " +
              std::to_string(diff_1c_4k));
  std::cout << "[1C] Multi-chunk stale invariance PASS: "
            << "160tok_chunk_vs_single=" << diff_1c_chunk_vs_single
            << " 160tok_chunk_vs_cpu=" << diff_1c_chunk_vs_cpu
            << " 4160tok_auto_vs_split=" << diff_1c_4k << "\n";

  // -------------------------------------------------------------------------
  // (1D) SaveState() + ForwardSharedPrefixSuffixBatch() on stale-prefilled
  //      prefix vs sequential RestoreState() + ForwardPromptBatch() +
  //      ComputeSubsetLogits() (and vs CPU/FP32 reference)
  // -------------------------------------------------------------------------
  constexpr std::size_t kPinLen1D = 76;
  const auto prefix_1d = MakeTokens(kPinLen1D, 0x1D001ULL, cfg.vocab_size);
  const std::vector<std::vector<Token>> suffixes_1d = {
      MakeTokens(8, 0x1D101ULL, cfg.vocab_size),
      MakeTokens(12, 0x1D202ULL, cfg.vocab_size),
      MakeTokens(15, 0x1D303ULL, cfg.vocab_size),
      MakeTokens(10, 0x1D404ULL, cfg.vocab_size),
  };
  const std::vector<Token> noul_rows = {7, 42};
  const std::vector<Token> choice_rows = {3, 19, 88, 131, 240};
  auto d_noul_w = PackSubsetRows(*bundle.gpu_model, noul_rows);
  auto d_choice_w = PackSubsetRows(*bundle.gpu_model, choice_rows);

  exec_fp32->Reset();
  (void)exec_fp32->ForwardPromptBatch(
      std::span(prefix_1d).subspan(0, kHeader1A), 0, false);
  exec_fp32->SetUpperStaleCut(kStaleCut);
  (void)exec_fp32->ForwardPromptBatch(
      std::span(prefix_1d).subspan(kHeader1A, kStaleEnd1A - kHeader1A),
      static_cast<std::uint32_t>(kHeader1A), false);
  exec_fp32->SetUpperStaleCut(0);
  (void)exec_fp32->ForwardPromptBatch(std::span(prefix_1d).subspan(kStaleEnd1A),
                                      static_cast<std::uint32_t>(kStaleEnd1A),
                                      false);
  exec_fp32->SaveState(static_cast<std::uint32_t>(kPinLen1D));

  // Batched shared-prefix suffix forward.
  std::vector<std::span<const Token>> suf_spans;
  std::vector<const void*> weight_ptrs = {d_noul_w.get(), d_choice_w.get(),
                                          d_noul_w.get(), d_choice_w.get()};
  std::vector<std::vector<float>> batched_out(4);
  batched_out[0].resize(noul_rows.size());
  batched_out[1].resize(choice_rows.size());
  batched_out[2].resize(noul_rows.size());
  batched_out[3].resize(choice_rows.size());
  std::vector<std::span<float>> out_spans;
  for (std::size_t i = 0; i < 4; ++i) {
    suf_spans.emplace_back(suffixes_1d[i]);
    out_spans.emplace_back(batched_out[i]);
  }
  exec_fp32->ForwardSharedPrefixSuffixBatch(
      static_cast<std::uint32_t>(kPinLen1D), suf_spans, weight_ptrs,
      core::GgmlType::kF32, out_spans);

  // Sequential RestoreState() + ForwardPromptBatch() + ComputeSubsetLogits()
  // AND independent CPU reference for each suffix.
  float max_1d_vs_seq = 0.0F;
  float max_1d_vs_cpu = 0.0F;
  for (std::size_t i = 0; i < 4; ++i) {
    exec_fp32->RestoreState();
    (void)exec_fp32->ForwardPromptBatch(
        suffixes_1d[i], static_cast<std::uint32_t>(kPinLen1D), false);
    const auto& rows = (i % 2 == 0) ? noul_rows : choice_rows;
    std::vector<float> seq_out(rows.size(), 0.0F);
    exec_fp32->ComputeSubsetLogits(weight_ptrs[i], core::GgmlType::kF32,
                                   seq_out);
    max_1d_vs_seq =
        std::max(max_1d_vs_seq, MaxAbsDiff(batched_out[i], seq_out));

    std::vector<Token> full_seq = prefix_1d;
    full_seq.insert(full_seq.end(), suffixes_1d[i].begin(),
                    suffixes_1d[i].end());
    CpuUpperStaleReference cpu_ref_s(bundle.host_weights, 512,
                                     /*fp16_kv_round=*/false);
    const auto cpu_full_logits =
        cpu_ref_s.RunSequence(full_seq, kHeader1A, kStaleEnd1A, kStaleCut);
    std::vector<float> cpu_subset(rows.size(), 0.0F);
    for (std::size_t r = 0; r < rows.size(); ++r) {
      cpu_subset[r] = cpu_full_logits[rows[r]];
    }
    max_1d_vs_cpu =
        std::max(max_1d_vs_cpu, MaxAbsDiff(batched_out[i], cpu_subset));
  }
  Require(max_1d_vs_seq <= kParityTol,
          "1D suffix batch vs sequential delta exceeded 1e-4: " +
              std::to_string(max_1d_vs_seq));
  Require(max_1d_vs_cpu <= kParityTol,
          "1D suffix batch vs CPU delta exceeded 1e-4: " +
              std::to_string(max_1d_vs_cpu));
  std::cout << "[1D] Shared-prefix suffix batch parity PASS: "
            << "batch_vs_seq=" << max_1d_vs_seq
            << " batch_vs_cpu=" << max_1d_vs_cpu << "\n";

  // -------------------------------------------------------------------------
  // (1E) Invariant guards
  // -------------------------------------------------------------------------
  exec_fp32->Reset();
  const auto tiny = MakeTokens(8, 0x1E001ULL, cfg.vocab_size);
  bool threw_logits = false;
  try {
    exec_fp32->SetUpperStaleCut(kStaleCut);
    (void)exec_fp32->ForwardPromptBatch(tiny, 0, /*compute_logits=*/true);
  } catch (const std::invalid_argument&) {
    threw_logits = true;
  }
  exec_fp32->SetUpperStaleCut(0);
  Require(threw_logits,
          "1E: SetUpperStaleCut(4) with compute_logits=true must throw "
          "std::invalid_argument");

  exec_fp32->Reset();
  bool threw_capture = false;
  try {
    exec_fp32->SetPromptHiddenCapture(true);
    exec_fp32->SetUpperStaleCut(kStaleCut);
    (void)exec_fp32->ForwardPromptBatch(tiny, 0, /*compute_logits=*/false);
  } catch (const std::invalid_argument&) {
    threw_capture = true;
  }
  exec_fp32->SetUpperStaleCut(0);
  exec_fp32->SetPromptHiddenCapture(false);
  Require(threw_capture,
          "1E: SetUpperStaleCut(4) with capture_prompt_hidden_=true must throw "
          "std::invalid_argument");
  std::cout << "[1E] Invariant guards PASS: compute_logits=true threw="
            << threw_logits
            << " capture_prompt_hidden=true threw=" << threw_capture << "\n";

  // -------------------------------------------------------------------------
  // (1F) Reset() hygiene: stale pass -> Reset() -> exact pass matches fresh
  //      exact pass bit-for-bit
  // -------------------------------------------------------------------------
  const auto tokens_1f = MakeTokens(64, 0x1F001ULL, cfg.vocab_size);
  auto exec_fresh = Executor::Create(bundle.gpu_model, &err, 512, prod_policy);
  Require(exec_fresh != nullptr, "Executor::Create(fresh) failed: " + err);
  (void)exec_fresh->ForwardPromptBatch(tokens_1f, 0, /*compute_logits=*/true);
  const auto fresh_span = exec_fresh->CopyLastLogits();
  const std::vector<float> fresh_logits(fresh_span.begin(), fresh_span.end());

  // Dirty executor runs stale pass and leaves upper_stale_cut_=4 active, then
  // calls Reset() directly without manually clearing SetUpperStaleCut(0).
  exec_prod->Reset();
  exec_prod->SetUpperStaleCut(kStaleCut);
  (void)exec_prod->ForwardPromptBatch(std::span(tokens_1f).subspan(0, 48), 0,
                                      /*compute_logits=*/false);
  exec_prod->Reset();
  (void)exec_prod->ForwardPromptBatch(tokens_1f, 0, /*compute_logits=*/true);
  const auto after_reset_span = exec_prod->CopyLastLogits();
  const std::vector<float> after_reset_logits(after_reset_span.begin(),
                                              after_reset_span.end());

  const float diff_1f = MaxAbsDiff(fresh_logits, after_reset_logits);
  const bool bit_exact_1f = BitEqual(fresh_logits, after_reset_logits);
  Require(bit_exact_1f,
          "1F: exact pass after stale->Reset() did not match fresh exact pass "
          "bit-for-bit (max_abs=" +
              std::to_string(diff_1f) + ")");
  std::cout << "[1F] Reset() hygiene PASS: bit_exact=" << bit_exact_1f
            << " max_abs=" << diff_1f << "\n";

  std::cout << "qwen_upper_stale_parity_test: ALL 6 SUB-TESTS PASSED\n";
}

}  // namespace

int main() {
  try {
    RunTests();
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "UNHANDLED EXCEPTION: " << ex.what() << "\n";
    return 1;
  }
}
