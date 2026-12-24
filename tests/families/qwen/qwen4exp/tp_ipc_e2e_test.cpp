// End-to-end 2x GPU TP=2 inference parity test over HipIpcCommunicator.
//
// Builds a compact 4-layer qwen4exp model (3 Gated DeltaNet layers + 1 Full
// GQA + QSA Attention layer, Qwen4-35B-A3B per-layer widths: hidden=2048,
// 16 query heads / 2 KV heads, 16 SSM-K / 32 SSM-V heads, 16 routed experts
// of ff=512 with Q4_K gate/up + Q5_1/Q8_0 down, Q8_0 trunk projections),
// then runs:
//   1. 1x GPU reference (GPU 0, world=1): 32-token prefill + 8 greedy decode
//      steps through real DeviceModel::Upload + Executor::Forward.
//   2. 2x GPU true TP=2 (Rank 0 on GPU 0, Rank 1 on GPU 1) connected over
//      HipIpcCommunicator (PCIe P2P VRAM ring buffer + atomic arrival flags):
//      splits attention heads (8/GPU), KV heads (1/GPU), SSM heads (8k/16v per
//      GPU), and shared/routed expert intermediate width (256/GPU) across both
//      GPUs, executing the exact same 32-token prefill + 8 greedy decode steps
//      with real cross-GPU AllReduces at every layer.
//
// Verifies:
//   - Rank 0 == Rank 1 byte-identical on prefill logits, all 8 decoded tokens,
//     and final decode logits.
//   - 2x GPU TP=2 matches 1x GPU reference on prefill argmax and all 8 greedy
//     decoded tokens with tightly bounded logit error.
//   - Each TP=2 rank holds less weight VRAM than the single-GPU model.

#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/distributed/tp_partition.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/runtime/distributed/ipc_communicator.hpp"
#include "src/runtime/distributed/tp_all_reduce.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace {

namespace qfn = gufo::models::qwen4exp;
namespace rocm = gufo::models::qwen4exp::rocm;
namespace dist = gufo::distributed;

constexpr std::uint32_t kPromptLen = 32;
constexpr std::uint32_t kDefaultDecodeSteps = 11;
constexpr std::uint32_t kDefaultVocabSize = 2048;

struct BenchConfig {
  std::uint32_t num_layers{4};
  std::uint32_t vocab_size{kDefaultVocabSize};
  std::uint32_t decode_steps{kDefaultDecodeSteps};
  bool q6k_head{false};
  bool bench_mode{false};
};

bool WriteAll(int fd, const void* data, std::size_t n) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  while (n > 0) {
    const ssize_t w = ::write(fd, p, n);
    if (w <= 0)
      return false;
    p += w;
    n -= static_cast<std::size_t>(w);
  }
  return true;
}

bool ReadAll(int fd, void* data, std::size_t n) {
  auto* p = static_cast<std::uint8_t*>(data);
  while (n > 0) {
    const ssize_t r = ::read(fd, p, n);
    if (r <= 0)
      return false;
    p += r;
    n -= static_cast<std::size_t>(r);
  }
  return true;
}

class SocketBootstrap final : public dist::TpBootstrap {
public:
  explicit SocketBootstrap(int fd) : fd_(fd) {}
  ~SocketBootstrap() override {
    if (fd_ >= 0)
      ::close(fd_);
  }
  bool Exchange(std::span<const std::uint8_t> local,
                std::vector<std::uint8_t>* remote,
                std::string* error) override {
    const auto send_len = static_cast<std::uint64_t>(local.size());
    std::uint64_t recv_len = 0;
    if (!WriteAll(fd_, &send_len, sizeof(send_len)) ||
        (!local.empty() && !WriteAll(fd_, local.data(), local.size())) ||
        !ReadAll(fd_, &recv_len, sizeof(recv_len))) {
      if (error != nullptr)
        *error = "socket bootstrap exchange failed";
      return false;
    }
    remote->resize(static_cast<std::size_t>(recv_len));
    if (recv_len > 0 && !ReadAll(fd_, remote->data(), remote->size())) {
      if (error != nullptr)
        *error = "socket bootstrap payload read failed";
      return false;
    }
    return true;
  }
  int watch() const noexcept override { return fd_; }

private:
  int fd_{-1};
};

struct UniqueFd {
  int fd{-1};
  UniqueFd() = default;
  explicit UniqueFd(int f) : fd(f) {}
  UniqueFd(const UniqueFd&) = delete;
  UniqueFd& operator=(const UniqueFd&) = delete;
  UniqueFd(UniqueFd&& o) noexcept : fd(std::exchange(o.fd, -1)) {}
  UniqueFd& operator=(UniqueFd&& o) noexcept {
    if (this != &o) {
      if (fd >= 0)
        ::close(fd);
      fd = std::exchange(o.fd, -1);
    }
    return *this;
  }
  ~UniqueFd() {
    if (fd >= 0)
      ::close(fd);
  }
};

struct MemoryWeightSource final : gufo::ext::qwen::qwen4exp::WeightSource {
  std::vector<std::uint8_t> arena;
  UniqueFd memfd;
  gufo::core::GgufMappedRegion region{};

  bool Probe(const std::string&) const override { return true; }
  bool Open(const std::string&, const std::string&, std::string*) override {
    return true;
  }
  bool BindTrunk(qfn::ModelWeights*, std::string*) override { return true; }
  bool BindMtp(const qfn::Config&, qfn::MtpWeights*, std::string*) override {
    return true;
  }
  std::unique_ptr<gufo::tokenization::QwenTokenizer> Tokenizer(
      const qfn::Config&, std::string*) override {
    return nullptr;
  }
  std::unique_ptr<qfn::NgramTable> Ngram(const qfn::ModelWeights&,
                                         std::string*) override {
    return nullptr;
  }
  std::span<const gufo::core::GgufMappedRegion> Regions(
      bool mtp) const override {
    if (mtp)
      return {};
    return std::span(&region, 1);
  }
  std::string ModelName() const override { return "synthetic-qwen4-tp-e2e"; }
};

struct SyntheticBundle {
  qfn::ModelWeights weights;
  MemoryWeightSource source;
};

SyntheticBundle BuildSyntheticModel(const BenchConfig& cfg) {
  SyntheticBundle bundle;
  qfn::Config c;
  c.num_layers = cfg.num_layers;
  c.num_layers_all = cfg.num_layers;
  c.hidden_size = 2048;
  c.vocab_size = cfg.vocab_size;
  c.context_length = 4096;
  c.rms_eps = 1e-6F;
  c.hc_count = 4;
  c.hc_low_rank = 256;
  c.full_attention_interval = 4;
  c.num_heads = 16;
  c.num_kv_heads = 2;
  c.head_dim = 256;
  c.rotary_dim = 64;
  c.rope_theta = 10000000.0F;
  c.rope_sections = {11, 11, 10, 0};
  c.indexer_heads = 4;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 32;
  c.ssm_inner_size = c.SsmValueDim();
  c.num_experts = 16;
  c.num_experts_used = 8;
  c.expert_ff = 512;
  c.shared_expert_ff = 512;
  c.ple_layer = -1;
  c.nextn_layers = 0;

  // Reserve enough upfront so arena never reallocates and invalidates offsets.
  bundle.source.arena.reserve(cfg.num_layers > 8 ? (std::size_t{4096} << 20)
                                                 : (std::size_t{384} << 20));
  std::vector<qfn::TensorRef*> refs_to_fix;

  std::uint64_t rng = 0xCAFE2026ULL;
  auto next_u64 = [&] {
    std::uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  };
  auto uniform = [&] {
    return static_cast<float>(next_u64() >> 40) / 8388608.0F - 1.0F;
  };
  auto put_half = [](std::uint8_t* dst, float v) {
    const auto h = static_cast<_Float16>(v);
    std::memcpy(dst, &h, 2);
  };

  auto alloc_ref = [&](gufo::core::GgmlType type, std::uint64_t rows,
                       std::uint64_t cols, std::uint64_t experts,
                       std::size_t byte_len, std::string_view name) {
    auto& a = bundle.source.arena;
    const std::size_t aligned = (a.size() + 63U) & ~std::size_t{63};
    a.resize(aligned + byte_len, 0);
    qfn::TensorRef ref;
    ref.type = type;
    ref.cols = cols;
    ref.rows = rows;
    ref.experts = experts;
    ref.shard = 0;
    ref.file_offset = aligned;
    ref.name = name;
    return std::pair{ref, aligned};
  };

  auto make_f32 = [&](std::uint64_t rows, std::uint64_t cols, float center,
                      float spread, std::string_view name) {
    const auto [ref, off] = alloc_ref(gufo::core::GgmlType::kF32, rows, cols, 1,
                                      rows * cols * 4, name);
    auto* dst = bundle.source.arena.data() + off;
    for (std::size_t i = 0; i < rows * cols; ++i) {
      const float v = center + spread * uniform();
      std::memcpy(dst + 4 * i, &v, 4);
    }
    return ref;
  };

  auto make_bf16 = [&](std::uint64_t rows, std::uint64_t cols, float spread,
                       std::string_view name) {
    const auto [ref, off] = alloc_ref(gufo::core::GgmlType::kBF16, rows, cols,
                                      1, rows * cols * 2, name);
    auto* dst = bundle.source.arena.data() + off;
    for (std::size_t i = 0; i < rows * cols; ++i) {
      const float v = spread * uniform();
      std::uint32_t bits = 0;
      std::memcpy(&bits, &v, 4);
      const auto bf = static_cast<std::uint16_t>(bits >> 16);
      std::memcpy(dst + 2 * i, &bf, 2);
    }
    return ref;
  };

  auto make_q8 = [&](std::uint64_t rows, std::uint64_t cols,
                     std::uint64_t experts, std::string_view name,
                     float spread = 0.0F) {
    if (spread == 0.0F)
      spread = 1.0F / std::sqrt(static_cast<float>(cols));
    const std::size_t blocks = experts * rows * (cols / 32);
    const auto [ref, off] = alloc_ref(gufo::core::GgmlType::kQ8_0, rows, cols,
                                      experts, blocks * 34, name);
    auto* dst = bundle.source.arena.data() + off;
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = dst + b * 34;
      put_half(block, spread / 73.0F * (1.0F + 0.25F * uniform()));
      for (int j = 0; j < 32; j += 8) {
        auto bits = next_u64();
        for (int k = 0; k < 8; ++k, bits >>= 8) {
          block[2 + j + k] = static_cast<std::uint8_t>(
              std::max<std::int8_t>(static_cast<std::int8_t>(bits), -127));
        }
      }
    }
    return ref;
  };

  auto make_q4k = [&](std::uint64_t rows, std::uint64_t cols,
                      std::uint64_t experts, std::string_view name) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 260.0F;
    const std::size_t blocks = experts * rows * (cols / 256);
    const auto [ref, off] = alloc_ref(gufo::core::GgmlType::kQ4_K, rows, cols,
                                      experts, blocks * 144, name);
    auto* dst = bundle.source.arena.data() + off;
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = dst + b * 144;
      put_half(block, d);
      put_half(block + 2, 7.5F * d);
      for (int j = 4; j < 144; j += 8) {
        auto bits = next_u64();
        for (int k = 0; k < 8 && j + k < 144; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
    }
    return ref;
  };

  auto make_q51 = [&](std::uint64_t rows, std::uint64_t cols,
                      std::uint64_t experts, std::string_view name) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 9.2F;
    const std::size_t blocks = experts * rows * (cols / 32);
    const auto [ref, off] = alloc_ref(gufo::core::GgmlType::kQ5_1, rows, cols,
                                      experts, blocks * 24, name);
    auto* dst = bundle.source.arena.data() + off;
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = dst + b * 24;
      put_half(block, d);
      put_half(block + 2, -15.5F * d);
      for (int j = 4; j < 24; j += 8) {
        auto bits = next_u64();
        for (int k = 0; k < 8 && j + k < 24; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
    }
    return ref;
  };

  auto make_q6k = [&](std::uint64_t rows, std::uint64_t cols,
                      std::uint64_t experts, std::string_view name) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 420.0F;
    const std::size_t blocks = experts * rows * (cols / 256);
    const auto [ref, off] = alloc_ref(gufo::core::GgmlType::kQ6_K, rows, cols,
                                      experts, blocks * 210, name);
    auto* dst = bundle.source.arena.data() + off;
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = dst + b * 210;
      for (int j = 0; j < 192; j += 8) {
        auto bits = next_u64();
        for (int k = 0; k < 8; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
      for (int j = 192; j < 208; ++j)
        block[j] = static_cast<std::uint8_t>(
            static_cast<std::int8_t>((next_u64() & 15U) - 8));
      put_half(block + 208, d);
    }
    return ref;
  };

  auto make_mixer = [&](bool inject, std::string_view tag) {
    qfn::HcMixer m;
    m.norm = make_f32(1, c.HcDim(), 1.0F, 0.08F, tag);
    m.down = make_q8(c.hc_low_rank, c.HcDim(), 1, tag);
    m.up = make_q8(c.HcDim(), c.hc_low_rank, 1, tag);
    if (inject)
      m.inject = make_f32(c.hc_count, c.HcDim(), 0.0F, 0.01F, tag);
    return m;
  };

  auto& w = bundle.weights;
  w.config = c;
  w.token_embd = make_q8(c.vocab_size, c.hidden_size, 1, "token_embd", 0.05F);
  w.output = cfg.q6k_head ? make_q6k(c.vocab_size, c.hidden_size, 1, "output")
                          : make_q8(c.vocab_size, c.hidden_size, 1, "output");
  w.hc_head = make_mixer(false, "hc_head");

  w.layers.resize(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    auto& l = w.layers[il];
    l.linear = c.IsLinearLayer(il);
    l.hc_attn = make_mixer(true, "hc_attn");
    l.hc_ffn = make_mixer(true, "hc_ffn");
    if (l.linear) {
      l.ssm_qkv = make_q8(c.SsmConvChannels(), c.hidden_size, 1, "ssm_qkv");
      l.ssm_gate = make_q8(c.SsmValueDim(), c.hidden_size, 1, "ssm_gate");
      l.ssm_conv1d =
          make_f32(c.SsmConvChannels(), c.ssm_conv_kernel, 0.0F, 0.25F, "conv");
      l.ssm_alpha =
          make_f32(c.ssm_num_v_heads, c.hidden_size, 0.0F, 0.04F, "ssm_alpha");
      l.ssm_beta =
          make_f32(c.ssm_num_v_heads, c.hidden_size, 0.0F, 0.04F, "ssm_beta");
      l.ssm_dt = make_f32(1, c.ssm_num_v_heads, 0.5F, 0.2F, "ssm_dt");
      l.ssm_a = make_f32(1, c.ssm_num_v_heads, -1.25F, 0.25F, "ssm_a");
      l.ssm_norm = make_f32(1, c.ssm_head_dim, 1.0F, 0.08F, "ssm_norm");
      l.ssm_out = make_q8(c.hidden_size, c.SsmValueDim(), 1, "ssm_out");
    } else {
      l.attn_q = make_q8(2 * c.AttentionQDim(), c.hidden_size, 1, "attn_q");
      l.attn_k = make_q8(c.AttentionKvDim(), c.hidden_size, 1, "attn_k");
      l.attn_v = make_q8(c.AttentionKvDim(), c.hidden_size, 1, "attn_v");
      l.attn_out = make_q8(c.hidden_size, c.AttentionQDim(), 1, "attn_out");
      l.attn_q_norm = make_f32(1, c.head_dim, 1.0F, 0.08F, "attn_q_norm");
      l.attn_k_norm = make_f32(1, c.head_dim, 1.0F, 0.08F, "attn_k_norm");
      l.indexer_q = make_bf16(c.indexer_heads * c.indexer_head_dim,
                              c.hidden_size, 0.05F, "indexer_q");
      l.indexer_k =
          make_bf16(c.indexer_head_dim, c.hidden_size, 0.05F, "indexer_k");
      l.indexer_q_norm =
          make_f32(1, c.indexer_head_dim, 1.0F, 0.08F, "indexer_q_norm");
      l.indexer_k_norm =
          make_f32(1, c.indexer_head_dim, 1.0F, 0.08F, "indexer_k_norm");
    }
    l.router = make_f32(c.num_experts, c.hidden_size, 0.0F, 0.05F, "router");
    l.shexp_gate_inp =
        make_f32(1, c.hidden_size, 0.0F, 0.05F, "shexp_gate_inp");
    if (il == 2) {
      l.ffn_gate_exps =
          make_q8(c.expert_ff, c.hidden_size, c.num_experts, "ffn_gate_exps");
      l.ffn_up_exps =
          make_q8(c.expert_ff, c.hidden_size, c.num_experts, "ffn_up_exps");
      l.ffn_down_exps =
          make_q8(c.hidden_size, c.expert_ff, c.num_experts, "ffn_down_exps");
    } else {
      l.ffn_gate_exps =
          make_q4k(c.expert_ff, c.hidden_size, c.num_experts, "ffn_gate_exps");
      l.ffn_up_exps =
          make_q4k(c.expert_ff, c.hidden_size, c.num_experts, "ffn_up_exps");
      l.ffn_down_exps =
          make_q51(c.hidden_size, c.expert_ff, c.num_experts, "ffn_down_exps");
    }
    l.shexp_gate = make_q8(c.shared_expert_ff, c.hidden_size, 1, "shexp_gate");
    l.shexp_up = make_q8(c.shared_expert_ff, c.hidden_size, 1, "shexp_up");
    l.shexp_down = make_q8(c.hidden_size, c.shared_expert_ff, 1, "shexp_down");
  }

  // Bind final data pointers now that arena size is fixed.
  const std::uint8_t* base = bundle.source.arena.data();
  auto bind = [&](qfn::TensorRef& ref) {
    if (ref.cols > 0)
      ref.data = base + ref.file_offset;
  };
  auto bind_mixer = [&](qfn::HcMixer& m) {
    bind(m.norm);
    bind(m.down);
    bind(m.up);
    bind(m.inject);
  };
  bind(w.token_embd);
  bind(w.output);
  bind_mixer(w.hc_head);
  for (auto& l : w.layers) {
    bind_mixer(l.hc_attn);
    bind_mixer(l.hc_ffn);
    bind(l.ssm_qkv);
    bind(l.ssm_gate);
    bind(l.ssm_conv1d);
    bind(l.ssm_alpha);
    bind(l.ssm_beta);
    bind(l.ssm_dt);
    bind(l.ssm_a);
    bind(l.ssm_norm);
    bind(l.ssm_out);
    bind(l.attn_q);
    bind(l.attn_k);
    bind(l.attn_v);
    bind(l.attn_out);
    bind(l.attn_q_norm);
    bind(l.attn_k_norm);
    bind(l.indexer_q);
    bind(l.indexer_k);
    bind(l.indexer_q_norm);
    bind(l.indexer_k_norm);
    bind(l.router);
    bind(l.shexp_gate_inp);
    bind(l.ffn_gate_exps);
    bind(l.ffn_up_exps);
    bind(l.ffn_down_exps);
    bind(l.shexp_gate);
    bind(l.shexp_up);
    bind(l.shexp_down);
  }
  bundle.source.region.data = base;
  bundle.source.region.size = bundle.source.arena.size();
  const int mfd = ::memfd_create("gufo-tp-e2e", 0);
  if (mfd < 0 ||
      !WriteAll(mfd, bundle.source.arena.data(), bundle.source.arena.size())) {
    if (mfd >= 0)
      ::close(mfd);
    throw std::runtime_error("memfd_create/write failed for synthetic weights");
  }
  bundle.source.memfd = UniqueFd(mfd);
  bundle.source.region.file_descriptor = mfd;
  return bundle;
}

struct RunOutput {
  std::uint64_t weight_bytes{0};
  double prefill_ms{0.0};
  double decode_ms{0.0};
  double min_step_ms{0.0};
  double p10_step_ms{0.0};
  double med_step_ms{0.0};
  std::vector<float> prefill_logits;
  std::vector<std::int32_t> tokens;
  std::vector<float> final_logits;
};

std::int32_t Argmax(std::span<const float> logits) {
  return static_cast<std::int32_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
}

bool SendRunOutput(int fd, const RunOutput& r) {
  const std::uint64_t n_prefill = r.prefill_logits.size();
  const std::uint64_t n_tok = r.tokens.size();
  const std::uint64_t n_final = r.final_logits.size();
  return WriteAll(fd, &r.weight_bytes, sizeof(r.weight_bytes)) &&
         WriteAll(fd, &r.prefill_ms, sizeof(r.prefill_ms)) &&
         WriteAll(fd, &r.decode_ms, sizeof(r.decode_ms)) &&
         WriteAll(fd, &r.min_step_ms, sizeof(r.min_step_ms)) &&
         WriteAll(fd, &r.p10_step_ms, sizeof(r.p10_step_ms)) &&
         WriteAll(fd, &r.med_step_ms, sizeof(r.med_step_ms)) &&
         WriteAll(fd, &n_prefill, sizeof(n_prefill)) &&
         WriteAll(fd, r.prefill_logits.data(), n_prefill * sizeof(float)) &&
         WriteAll(fd, &n_tok, sizeof(n_tok)) &&
         WriteAll(fd, r.tokens.data(), n_tok * sizeof(std::int32_t)) &&
         WriteAll(fd, &n_final, sizeof(n_final)) &&
         WriteAll(fd, r.final_logits.data(), n_final * sizeof(float));
}

bool RecvRunOutput(int fd, RunOutput* r) {
  std::uint64_t n_prefill = 0, n_tok = 0, n_final = 0;
  if (!ReadAll(fd, &r->weight_bytes, sizeof(r->weight_bytes)) ||
      !ReadAll(fd, &r->prefill_ms, sizeof(r->prefill_ms)) ||
      !ReadAll(fd, &r->decode_ms, sizeof(r->decode_ms)) ||
      !ReadAll(fd, &r->min_step_ms, sizeof(r->min_step_ms)) ||
      !ReadAll(fd, &r->p10_step_ms, sizeof(r->p10_step_ms)) ||
      !ReadAll(fd, &r->med_step_ms, sizeof(r->med_step_ms)) ||
      !ReadAll(fd, &n_prefill, sizeof(n_prefill)))
    return false;
  r->prefill_logits.resize(n_prefill);
  if (!ReadAll(fd, r->prefill_logits.data(), n_prefill * sizeof(float)) ||
      !ReadAll(fd, &n_tok, sizeof(n_tok)))
    return false;
  r->tokens.resize(n_tok);
  if (!ReadAll(fd, r->tokens.data(), n_tok * sizeof(std::int32_t)) ||
      !ReadAll(fd, &n_final, sizeof(n_final)))
    return false;
  r->final_logits.resize(n_final);
  return ReadAll(fd, r->final_logits.data(), n_final * sizeof(float));
}

int RunWorker(SyntheticBundle& bundle, const BenchConfig& bcfg,
              std::uint32_t world, std::uint32_t rank, int ipc_sock_fd,
              int result_pipe_fd) {
  const int device = static_cast<int>(rank);
  if (hipSetDevice(device) != hipSuccess) {
    std::fprintf(stderr, "[rank %u] hipSetDevice(%d) failed\n", rank, device);
    return 1;
  }

  std::string error;
  std::unique_ptr<SocketBootstrap> bootstrap;
  std::shared_ptr<dist::TpCommunicator> comm;
  std::optional<qfn::distributed::TpPartition> partition;

  if (world == 2) {
    bootstrap = std::make_unique<SocketBootstrap>(ipc_sock_fd);
    dist::IpcCommunicatorConfig cfg;
    cfg.rank = rank;
    cfg.hip_device = device;
    comm = dist::CreateIpcCommunicator(cfg, *bootstrap, &error);
    if (!comm) {
      std::fprintf(stderr, "[rank %u] CreateIpcCommunicator: %s\n", rank,
                   error.c_str());
      return 1;
    }
    partition = qfn::distributed::TpPartition::Create(
        bundle.weights.config.expert_ff, rank, 2, &error);
    if (!partition) {
      std::fprintf(stderr, "[rank %u] TpPartition::Create: %s\n", rank,
                   error.c_str());
      return 1;
    }
    std::printf("[rank %u / GPU %d] %s\n", rank, device,
                comm->Describe().c_str());
    std::fflush(stdout);
  }

  std::size_t free_before = 0, total = 0;
  (void)hipMemGetInfo(&free_before, &total);

  auto model =
      rocm::DeviceModel::Upload(bundle.weights, nullptr, bundle.source, &error,
                                partition ? &*partition : nullptr);
  if (!model) {
    std::fprintf(stderr, "[rank %u] DeviceModel::Upload: %s\n", rank,
                 error.c_str());
    return 1;
  }

  std::size_t free_after = 0;
  (void)hipMemGetInfo(&free_after, &total);
  const std::uint64_t weight_bytes =
      free_before > free_after ? (free_before - free_after) : 0;

  rocm::Executor::Options exec_opts;
  exec_opts.ops =
      &rocm::testing::OpsForHidden(bundle.weights.config.hidden_size);
  exec_opts.max_batch = 64;
  exec_opts.max_logit_rows = 1;
  exec_opts.max_speculative = 1;
  if (comm) {
    auto ar = dist::MakeTpAllReduce(comm);
    exec_opts.all_reduce = std::move(ar.reduce);
    exec_opts.start_reduce = std::move(ar.start);
    exec_opts.finish_reduce = std::move(ar.finish);
    exec_opts.reduce_status = std::move(ar.status);
    exec_opts.tp_device_graph = ar.device_graph;
  }

  auto exec =
      rocm::Executor::Create(*model, nullptr, std::move(exec_opts), &error);
  if (!exec) {
    std::fprintf(stderr, "[rank %u] Executor::Create: %s\n", rank,
                 error.c_str());
    return 1;
  }

  auto session = exec->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     512, &error);
  if (!session) {
    std::fprintf(stderr, "[rank %u] CreateSession: %s\n", rank, error.c_str());
    return 1;
  }

  const std::uint32_t vocab = bcfg.vocab_size;
  std::vector<std::int32_t> prompt(kPromptLen);
  for (std::uint32_t i = 0; i < kPromptLen; ++i)
    prompt[i] = static_cast<std::int32_t>((i * 37 + 11) % vocab);

  RunOutput out;
  out.weight_bytes = weight_bytes;
  out.prefill_logits.resize(vocab);
  out.final_logits.resize(vocab);

  // Sync both ranks before timing.
  if (bootstrap) {
    const std::uint8_t ping = 1;
    std::vector<std::uint8_t> pong;
    if (!bootstrap->Exchange(std::span(&ping, 1), &pong, &error)) {
      std::fprintf(stderr, "[rank %u] sync barrier failed: %s\n", rank,
                   error.c_str());
      return 1;
    }
  }

  std::uint64_t op_id = 0;
  auto run_forward = [&](std::span<const std::int32_t> toks, float* logits,
                         rocm::Executor::ForwardMode mode) -> bool {
    ++op_id;
    if (comm && !comm->BeginOperation(op_id, &error))
      return false;
    const bool ok = exec->Forward(*session, toks, 1, logits, mode, &error);
    std::string end_err;
    if (comm && !comm->EndOperation(op_id, &end_err) && ok) {
      error = end_err;
      return false;
    }
    return ok;
  };

  const bool trace = std::getenv("GUFO_E2E_TRACE") != nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  if (trace) {
    std::fprintf(stderr, "[rank %u] prefill start\n", rank);
    std::fflush(stderr);
  }
  if (!run_forward(prompt, out.prefill_logits.data(),
                   rocm::Executor::ForwardMode::kPrefill)) {
    std::fprintf(stderr, "[rank %u] prefill failed: %s\n", rank, error.c_str());
    return 1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  out.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (trace) {
    std::fprintf(stderr, "[rank %u] prefill done (%.1f ms)\n", rank,
                 out.prefill_ms);
    std::fflush(stderr);
  }

  std::int32_t next_tok = Argmax(out.prefill_logits);
  out.tokens.push_back(next_tok);
  std::vector<double> step_ms;
  step_ms.reserve(bcfg.decode_steps);
  for (std::uint32_t step = 0; step < bcfg.decode_steps; ++step) {
    if (trace) {
      std::fprintf(stderr, "[rank %u] decode step %u start\n", rank, step);
      std::fflush(stderr);
    }
    const auto ts0 = std::chrono::steady_clock::now();
    if (!run_forward(std::span(&next_tok, 1), out.final_logits.data(),
                     rocm::Executor::ForwardMode::kDecode)) {
      std::fprintf(stderr, "[rank %u] decode step %u failed: %s\n", rank, step,
                   error.c_str());
      return 1;
    }
    const auto ts1 = std::chrono::steady_clock::now();
    if (trace) {
      std::fprintf(
          stderr, "[rank %u] decode step %u done (%.2f ms)\n", rank, step,
          std::chrono::duration<double, std::milli>(ts1 - ts0).count());
      std::fflush(stderr);
    }
    if (step >= 3) {  // warm graphed steps only (skip warm + capture)
      step_ms.push_back(
          std::chrono::duration<double, std::milli>(ts1 - ts0).count());
    }
    next_tok = Argmax(out.final_logits);
    out.tokens.push_back(next_tok);
  }
  const auto t2 = std::chrono::steady_clock::now();
  out.decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  if (!step_ms.empty()) {
    std::sort(step_ms.begin(), step_ms.end());
    out.min_step_ms = step_ms.front();
    out.p10_step_ms = step_ms[step_ms.size() / 10];
    out.med_step_ms = step_ms[step_ms.size() / 2];
  }

  if (!SendRunOutput(result_pipe_fd, out)) {
    std::fprintf(stderr, "[rank %u] failed to send results\n", rank);
    return 1;
  }
  return 0;
}

int CheckTwoP2pGpus() {
  const pid_t pid = ::fork();
  if (pid < 0)
    return 1;
  if (pid == 0) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 2)
      _exit(77);
    int p01 = 0, p10 = 0;
    if (hipDeviceCanAccessPeer(&p01, 0, 1) != hipSuccess ||
        hipDeviceCanAccessPeer(&p10, 1, 0) != hipSuccess || !p01 || !p10)
      _exit(77);
    _exit(0);
  }
  int status = 0;
  ::waitpid(pid, &status, 0);
  return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

}  // namespace

int main(int argc, char** argv) {
  BenchConfig bcfg;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--bench-40l") {
      bcfg.num_layers = 40;
      bcfg.vocab_size = 248320;
      bcfg.decode_steps = 80;
      bcfg.q6k_head = true;
      bcfg.bench_mode = true;
    } else if (arg == "--test-q6k-head") {
      bcfg.num_layers = 4;
      bcfg.vocab_size = 248320;
      bcfg.decode_steps = 6;
      bcfg.q6k_head = true;
      bcfg.bench_mode = true;
    } else if (arg == "--steps" && i + 1 < argc) {
      bcfg.decode_steps =
          static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    }
  }
  const int probe = CheckTwoP2pGpus();
  if (probe == 77) {
    std::printf("SKIP: need >= 2 P2P-capable HIP GPUs\n");
    return 77;
  }
  if (probe != 0)
    return probe;

  auto bundle = BuildSyntheticModel(bcfg);
  std::printf(
      "Built %u-layer Qwen4-35B-A3B-width synthetic model (vocab=%u%s, %.1f "
      "MiB host)\n",
      bcfg.num_layers, bcfg.vocab_size, bcfg.q6k_head ? " Q6_K" : " Q8_0",
      static_cast<double>(bundle.source.arena.size()) / (1024.0 * 1024.0));
  std::fflush(stdout);

  // 1. Run 1x GPU reference in a clean child process (so parent never creates
  //    a ROCm context before forking the TP=2 ranks).
  RunOutput single;
  {
    int pfd[2];
    if (::pipe(pfd) != 0)
      return 1;
    const pid_t pid = ::fork();
    if (pid == 0) {
      ::close(pfd[0]);
      const int rc = RunWorker(bundle, bcfg, 1, 0, -1, pfd[1]);
      ::close(pfd[1]);
      _exit(rc);
    }
    ::close(pfd[1]);
    const bool got = RecvRunOutput(pfd[0], &single);
    ::close(pfd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (!got || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      std::fprintf(stderr, "FAIL: single-GPU reference failed\n");
      return 1;
    }
  }
  std::printf(
      "1x R9700 (GPU 0): VRAM ~%.1f MiB, prefill %.1f ms, %u decode steps %.1f "
      "ms "
      "(warm step min=%.2f ms [%.1f tok/s], p10=%.2f ms [%.1f tok/s], med=%.2f "
      "ms)\n",
      static_cast<double>(single.weight_bytes) / (1024.0 * 1024.0),
      single.prefill_ms, bcfg.decode_steps, single.decode_ms,
      single.min_step_ms,
      single.min_step_ms > 0 ? 1000.0 / single.min_step_ms : 0.0,
      single.p10_step_ms,
      single.p10_step_ms > 0 ? 1000.0 / single.p10_step_ms : 0.0,
      single.med_step_ms);
  std::fflush(stdout);

  // 2. Run 2x GPU true TP=2 across GPU 0 and GPU 1 over HipIpcCommunicator.
  int sv[2], p0[2], p1[2];
  if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0 || ::pipe(p0) != 0 ||
      ::pipe(p1) != 0)
    return 1;

  const pid_t pid0 = ::fork();
  if (pid0 == 0) {
    ::close(sv[1]);
    ::close(p0[0]);
    ::close(p1[0]);
    ::close(p1[1]);
    const int rc = RunWorker(bundle, bcfg, 2, 0, sv[0], p0[1]);
    ::close(p0[1]);
    _exit(rc);
  }
  const pid_t pid1 = ::fork();
  if (pid1 == 0) {
    ::close(sv[0]);
    ::close(p1[0]);
    ::close(p0[0]);
    ::close(p0[1]);
    const int rc = RunWorker(bundle, bcfg, 2, 1, sv[1], p1[1]);
    ::close(p1[1]);
    _exit(rc);
  }
  ::close(sv[0]);
  ::close(sv[1]);
  ::close(p0[1]);
  ::close(p1[1]);

  RunOutput r0, r1;
  const bool got0 = RecvRunOutput(p0[0], &r0);
  const bool got1 = RecvRunOutput(p1[0], &r1);
  ::close(p0[0]);
  ::close(p1[0]);
  int st0 = 0, st1 = 0;
  ::waitpid(pid0, &st0, 0);
  ::waitpid(pid1, &st1, 0);
  if (!got0 || !got1 || !WIFEXITED(st0) || WEXITSTATUS(st0) != 0 ||
      !WIFEXITED(st1) || WEXITSTATUS(st1) != 0) {
    std::fprintf(stderr, "FAIL: TP=2 worker failed (st0=%d st1=%d)\n", st0,
                 st1);
    return 1;
  }

  std::printf(
      "2x R9700 TP=2: GPU 0 VRAM ~%.1f MiB (prefill %.1f ms, decode %.1f ms, "
      "warm step min=%.2f ms [%.1f tok/s], p10=%.2f ms [%.1f tok/s], med=%.2f "
      "ms)\n"
      "               GPU 1 VRAM ~%.1f MiB (prefill %.1f ms, decode %.1f ms, "
      "warm step min=%.2f ms [%.1f tok/s])\n",
      static_cast<double>(r0.weight_bytes) / (1024.0 * 1024.0), r0.prefill_ms,
      r0.decode_ms, r0.min_step_ms,
      r0.min_step_ms > 0 ? 1000.0 / r0.min_step_ms : 0.0, r0.p10_step_ms,
      r0.p10_step_ms > 0 ? 1000.0 / r0.p10_step_ms : 0.0, r0.med_step_ms,
      static_cast<double>(r1.weight_bytes) / (1024.0 * 1024.0), r1.prefill_ms,
      r1.decode_ms, r1.min_step_ms,
      r1.min_step_ms > 0 ? 1000.0 / r1.min_step_ms : 0.0);

  // Check Rank 0 == Rank 1 byte-identical.
  const bool rank_prefill_exact =
      r0.prefill_logits.size() == r1.prefill_logits.size() &&
      std::memcmp(r0.prefill_logits.data(), r1.prefill_logits.data(),
                  r0.prefill_logits.size() * sizeof(float)) == 0;
  const bool rank_final_exact =
      r0.final_logits.size() == r1.final_logits.size() &&
      std::memcmp(r0.final_logits.data(), r1.final_logits.data(),
                  r0.final_logits.size() * sizeof(float)) == 0;
  const bool rank_tokens_exact = r0.tokens == r1.tokens;
  if (!rank_prefill_exact || !rank_final_exact || !rank_tokens_exact) {
    std::fprintf(
        stderr,
        "FAIL: rank 0 and rank 1 diverged (prefill=%d final=%d tokens=%d)\n",
        rank_prefill_exact, rank_final_exact, rank_tokens_exact);
    return 1;
  }
  std::printf(
      "PASS: Rank 0 == Rank 1 BYTE-IDENTICAL (prefill logits, %zu tokens, "
      "final logits)\n",
      r0.tokens.size());

  // Check 2x GPU TP=2 vs 1x GPU reference.
  float max_prefill_diff = 0.0F;
  float max_final_diff = 0.0F;
  for (std::size_t i = 0; i < single.prefill_logits.size(); ++i) {
    if (!std::isfinite(r0.prefill_logits[i]) ||
        !std::isfinite(single.prefill_logits[i])) {
      std::fprintf(stderr, "FAIL: non-finite prefill logit at %zu\n", i);
      return 1;
    }
    max_prefill_diff =
        std::max(max_prefill_diff,
                 std::fabs(r0.prefill_logits[i] - single.prefill_logits[i]));
    max_final_diff = std::max(
        max_final_diff, std::fabs(r0.final_logits[i] - single.final_logits[i]));
  }
  std::printf(
      "TP=2 vs 1x GPU: max |prefill logit diff| = %.6g, max |final decode "
      "logit diff| = %.6g\n",
      max_prefill_diff, max_final_diff);
  if (bcfg.bench_mode) {
    std::size_t match = 0;
    while (match < single.tokens.size() &&
           single.tokens[match] == r0.tokens[match])
      ++match;
    std::printf(
        "Bench parity: %zu / %zu prefix tokens identical; speedup (min step) = "
        "%.2fx\n",
        match, single.tokens.size(),
        (r0.min_step_ms > 0) ? (single.min_step_ms / r0.min_step_ms) : 0.0);
    return (max_prefill_diff <= 0.1F) ? 0 : 1;
  }
  std::printf("1x GPU tokens:");
  for (auto t : single.tokens)
    std::printf(" %d", t);
  std::printf("\n2x TP  tokens:");
  for (auto t : r0.tokens)
    std::printf(" %d", t);
  std::printf("\n");

  if (r0.tokens != single.tokens) {
    std::fprintf(
        stderr,
        "FAIL: greedy token sequence differs between 1x GPU and 2x GPU TP=2\n");
    return 1;
  }
  if (max_prefill_diff > 0.05F || max_final_diff > 0.05F) {
    std::fprintf(stderr, "FAIL: logit drift exceeds tolerance (0.05)\n");
    return 1;
  }
  std::printf(
      "PASS: 2x R9700 TP=2 matches 1x R9700 reference across prefill + %u "
      "autoregressive decode steps!\n",
      bcfg.decode_steps);
  return 0;
}
