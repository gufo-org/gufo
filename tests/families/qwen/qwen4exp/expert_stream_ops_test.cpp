// Verify qwen4exp SSD routed-expert streaming:
// 1. Provider option parsing (--stream-experts, --expert-cache-bytes).
// 2. Direct MoE kernel bit-exact parity between contiguous resident weights
//    and scrambled indirect pointer tables + split hit/miss passes
//    (zero_dropped=0) across MMVQ fused-down, MMVQ gated, MMVQ Wave32-split,
//    MMQ grouped, and WMMA F16 routed GEMMs.
// 3. ExpertStore multi-shard loading, histogram ranking, eviction and overlap.
// 4. End-to-end Executor bit-exact parity (prefill, 1-token AR decode, 4-token
//    speculative verify, and 2-session batched decode) between a resident
//    DeviceModel and a streamed DeviceModel with a small expert cache forcing
//    cold misses, split hit/miss overlap, eviction, and next-layer prefetch.

#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_store.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/streaming_options.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/platform/os/mapped_file.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"
#include "tests/support/temporary_directory.hpp"

namespace gufo::models::qwen4exp::rocm {

using core::GgmlType;

struct DeviceModelTestAccess {
  DeviceModel& model;
  std::uint64_t state;

  std::uint64_t Next() {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  float Uniform() {
    return static_cast<float>(Next() >> 40) / 8388608.0F - 1.0F;
  }

  void* Upload(const std::vector<std::uint8_t>& bytes) {
    void* p = nullptr;
    constexpr std::size_t kTail = 4096;
    if (hipMalloc(&p, bytes.size() + kTail) != hipSuccess ||
        hipMemcpy(p, bytes.data(), bytes.size(), hipMemcpyHostToDevice) !=
            hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(p) + bytes.size(), 0, kTail) !=
            hipSuccess) {
      throw std::runtime_error("synthetic weight upload failed");
    }
    model.allocations_.push_back(p);
    return p;
  }
  static void PutHalf(std::uint8_t* dst, float value) {
    const auto h = static_cast<_Float16>(value);
    std::memcpy(dst, &h, 2);
  }

  DeviceTensor Make(GgmlType type, std::uint32_t rows, std::uint32_t cols,
                    std::vector<std::uint8_t> bytes, std::uint32_t experts,
                    bool upload = true) {
    DeviceTensor t;
    t.data = upload ? Upload(bytes) : nullptr;
    t.type = type;
    t.rows = rows;
    t.cols = cols;
    t.experts = experts;
    if (type == GgmlType::kF16 || type == GgmlType::kBF16)
      model.max_half_cols_ = std::max<std::size_t>(model.max_half_cols_, cols);
    if (type == GgmlType::kQ8_0 && experts == 1)
      model.max_q8_cols_ = std::max<std::size_t>(model.max_q8_cols_, cols);
    return t;
  }

  std::vector<std::uint8_t> GenF32(std::uint32_t rows, std::uint32_t cols,
                                   float center, float spread) {
    std::vector<std::uint8_t> bytes(std::size_t{rows} * cols * 4);
    for (std::size_t i = 0; i < bytes.size() / 4; ++i) {
      const float v = center + spread * Uniform();
      std::memcpy(bytes.data() + 4 * i, &v, 4);
    }
    return bytes;
  }
  DeviceTensor F32(std::uint32_t rows, std::uint32_t cols, float center,
                   float spread) {
    return Make(GgmlType::kF32, rows, cols, GenF32(rows, cols, center, spread),
                1);
  }
  DeviceTensor Half(GgmlType type, std::uint32_t rows, std::uint32_t cols,
                    float spread) {
    std::vector<std::uint8_t> bytes(std::size_t{rows} * cols * 2);
    for (std::size_t i = 0; i < bytes.size() / 2; ++i) {
      const float v = spread * Uniform();
      if (type == GgmlType::kF16) {
        PutHalf(bytes.data() + 2 * i, v);
      } else {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        const auto bf = static_cast<std::uint16_t>(bits >> 16);
        std::memcpy(bytes.data() + 2 * i, &bf, 2);
      }
    }
    return Make(type, rows, cols, std::move(bytes), 1);
  }
  std::vector<std::uint8_t> GenQ8(std::uint32_t rows, std::uint32_t cols,
                                  std::uint32_t experts = 1,
                                  float spread = 0.0F) {
    if (spread == 0.0F)
      spread = 1.0F / std::sqrt(static_cast<float>(cols));
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 32);
    std::vector<std::uint8_t> bytes(blocks * 34);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 34;
      PutHalf(block, spread / 73.0F * (1.0F + 0.25F * Uniform()));
      for (int j = 0; j < 32; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8; ++k, bits >>= 8)
          block[2 + j + k] = static_cast<std::uint8_t>(
              std::max<std::int8_t>(static_cast<std::int8_t>(bits), -127));
      }
    }
    return bytes;
  }
  DeviceTensor Q8(std::uint32_t rows, std::uint32_t cols,
                  std::uint32_t experts = 1, float spread = 0.0F,
                  bool upload = true,
                  std::vector<std::uint8_t>* raw_out = nullptr) {
    auto bytes = GenQ8(rows, cols, experts, spread);
    if (raw_out)
      *raw_out = bytes;
    return Make(GgmlType::kQ8_0, rows, cols, std::move(bytes), experts, upload);
  }
  std::vector<std::uint8_t> GenQ4K(std::uint32_t rows, std::uint32_t cols,
                                   std::uint32_t experts) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 260.0F;
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 256);
    std::vector<std::uint8_t> bytes(blocks * 144);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 144;
      PutHalf(block, d);
      PutHalf(block + 2, 7.5F * d);
      for (int j = 4; j < 144; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8 && j + k < 144; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
    }
    return bytes;
  }
  DeviceTensor Q4K(std::uint32_t rows, std::uint32_t cols,
                   std::uint32_t experts, bool upload = true,
                   std::vector<std::uint8_t>* raw_out = nullptr) {
    auto bytes = GenQ4K(rows, cols, experts);
    if (raw_out)
      *raw_out = bytes;
    return Make(GgmlType::kQ4_K, rows, cols, std::move(bytes), experts, upload);
  }
  std::vector<std::uint8_t> GenQ5K(std::uint32_t rows, std::uint32_t cols,
                                   std::uint32_t experts) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 520.0F;
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 256);
    std::vector<std::uint8_t> bytes(blocks * 176);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 176;
      PutHalf(block, d);
      PutHalf(block + 2, 15.5F * d);
      for (int j = 4; j < 176; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8 && j + k < 176; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
    }
    return bytes;
  }
  std::vector<std::uint8_t> GenQ51(std::uint32_t rows, std::uint32_t cols,
                                   std::uint32_t experts) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 9.2F;
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 32);
    std::vector<std::uint8_t> bytes(blocks * 24);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 24;
      PutHalf(block, d);
      PutHalf(block + 2, -15.5F * d);
      for (int j = 4; j < 24; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8 && j + k < 24; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
    }
    return bytes;
  }
  DeviceTensor Q51(std::uint32_t rows, std::uint32_t cols,
                   std::uint32_t experts, bool upload = true,
                   std::vector<std::uint8_t>* raw_out = nullptr) {
    auto bytes = GenQ51(rows, cols, experts);
    if (raw_out)
      *raw_out = bytes;
    return Make(GgmlType::kQ5_1, rows, cols, std::move(bytes), experts, upload);
  }
  std::vector<std::uint8_t> GenQ6K(std::uint32_t rows, std::uint32_t cols,
                                   std::uint32_t experts) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 64.0F;
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 256);
    std::vector<std::uint8_t> bytes(blocks * 210);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 210;
      for (int j = 0; j < 208; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8 && j + k < 208; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
      PutHalf(block + 208, d);
    }
    return bytes;
  }

  DeviceMixer Mixer(const Config& c, bool inject, bool q8_inject) {
    DeviceMixer m;
    m.norm = F32(1, c.HcDim(), 1.0F, 0.1F);
    m.down = Q8(c.hc_low_rank, c.HcDim());
    m.up = Q8(c.HcDim(), c.hc_low_rank);
    if (inject)
      m.inject = q8_inject ? Q8(c.hc_count, c.HcDim())
                           : F32(c.hc_count, c.HcDim(), 0.0F, 0.01F);
    return m;
  }
  void Attention(const Config& c, DeviceLayer& l) {
    l.attn_qkv =
        Q8(2 * c.AttentionQDim() + 2 * c.AttentionKvDim(), c.hidden_size);
    l.attn_out = Q8(c.hidden_size, c.AttentionQDim());
    l.attn_q_norm = F32(1, c.head_dim, 1.0F, 0.1F);
    l.attn_k_norm = F32(1, c.head_dim, 1.0F, 0.1F);
    l.indexer_q = Half(GgmlType::kBF16, c.indexer_heads * c.indexer_head_dim,
                       c.hidden_size, 0.05F);
    l.indexer_k =
        Half(GgmlType::kBF16, c.indexer_head_dim, c.hidden_size, 0.05F);
    l.indexer_q_norm = F32(1, c.indexer_head_dim, 1.0F, 0.1F);
    l.indexer_k_norm = F32(1, c.indexer_head_dim, 1.0F, 0.1F);
  }

  struct ExpertBlobs {
    std::array<std::vector<std::uint8_t>, 3> pieces;
    std::array<GgmlType, 3> types{};
  };

  struct BuiltPair {
    std::unique_ptr<DeviceModel> model;
    std::vector<ExpertBlobs> layer_experts;
  };

  static std::unique_ptr<DeviceModel> Empty() {
    return std::unique_ptr<DeviceModel>(new DeviceModel());
  }

  static BuiltPair Build(const Config& c, bool streamed) {
    std::unique_ptr<DeviceModel> m(new DeviceModel());
    DeviceModelTestAccess b{*m, 0x5EED42ULL};
    m->config_ = c;
    m->streamed_experts_ = streamed;
    const MixerHeads all = MixerHeads::All(c);
    m->trunk_heads_ = all;
    m->token_embd_ = b.Q8(c.vocab_size, c.hidden_size, 1, 0.05F);
    m->output_ = b.Q8(c.vocab_size, c.hidden_size);
    m->output_bytes_ = std::size_t{c.vocab_size} * (c.hidden_size / 32 * 34);
    m->hc_head_ = b.Mixer(c, false, false);
    std::vector<ExpertBlobs> blobs(c.num_layers);
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      DeviceLayer l;
      l.linear = c.IsLinearLayer(il);
      l.heads = all;
      l.hc_attn = b.Mixer(c, true, false);
      l.hc_ffn = b.Mixer(c, true, false);
      if (l.linear) {
        l.ssm_in = b.Q8(c.SsmConvChannels() + c.SsmValueDim(), c.hidden_size);
        l.ssm_alpha_beta =
            b.Half(GgmlType::kF16, 2 * c.ssm_num_v_heads, c.hidden_size, 0.05F);
        l.ssm_conv1d =
            b.F32(c.SsmConvChannels(), c.ssm_conv_kernel, 0.0F, 0.5F);
        l.ssm_dt = b.F32(1, c.ssm_num_v_heads, 0.5F, 0.5F);
        l.ssm_a = b.F32(1, c.ssm_num_v_heads, -1.25F, 0.75F);
        l.ssm_norm = b.F32(1, c.ssm_head_dim, 1.0F, 0.1F);
        l.ssm_out = b.Q8(c.hidden_size, c.SsmValueDim());
      } else {
        b.Attention(c, l);
      }
      const auto e = c.num_experts;
      l.router = b.Half(GgmlType::kF16, e + 1, c.hidden_size, 0.05F);
      const bool upload_exps = !streamed;
      if (il == 2) {
        l.ffn_gate_exps = b.Q8(c.expert_ff, c.hidden_size, e, 0.0F, upload_exps,
                               &blobs[il].pieces[0]);
        l.ffn_up_exps = b.Q8(c.expert_ff, c.hidden_size, e, 0.0F, upload_exps,
                             &blobs[il].pieces[1]);
        l.ffn_down_exps = b.Q8(c.hidden_size, c.expert_ff, e, 0.0F, upload_exps,
                               &blobs[il].pieces[2]);
        blobs[il].types = {GgmlType::kQ8_0, GgmlType::kQ8_0, GgmlType::kQ8_0};
      } else {
        l.ffn_gate_exps = b.Q4K(c.expert_ff, c.hidden_size, e, upload_exps,
                                &blobs[il].pieces[0]);
        l.ffn_up_exps = b.Q4K(c.expert_ff, c.hidden_size, e, upload_exps,
                              &blobs[il].pieces[1]);
        l.ffn_down_exps = b.Q51(c.hidden_size, c.expert_ff, e, upload_exps,
                                &blobs[il].pieces[2]);
        blobs[il].types = {GgmlType::kQ4_K, GgmlType::kQ4_K, GgmlType::kQ5_1};
      }
      l.shexp_gate = b.Q8(c.shared_expert_ff, c.hidden_size);
      l.shexp_up = b.Q8(c.shared_expert_ff, c.hidden_size);
      l.shexp_down = b.Q8(c.hidden_size, c.shared_expert_ff);
      m->layers_.push_back(l);
    }
    DeviceLayer& mtp = m->mtp_;
    mtp.heads = all;
    mtp.hc_attn = b.Mixer(c, true, true);
    mtp.hc_ffn = b.Mixer(c, true, true);
    b.Attention(c, mtp);
    mtp.router =
        b.Half(GgmlType::kF16, c.num_experts + 1, c.hidden_size, 0.05F);
    mtp.ffn_gate_exps = b.Q8(c.expert_ff, c.hidden_size, c.num_experts);
    mtp.ffn_up_exps = b.Q8(c.expert_ff, c.hidden_size, c.num_experts);
    mtp.ffn_down_exps = b.Q8(c.hidden_size, c.expert_ff, c.num_experts);
    mtp.shexp_gate = b.Q8(c.shared_expert_ff, c.hidden_size);
    mtp.shexp_up = b.Q8(c.shared_expert_ff, c.hidden_size);
    mtp.shexp_down = b.Q8(c.hidden_size, c.shared_expert_ff);
    mtp.nextn_enorm = b.F32(1, c.hidden_size, 1.0F, 0.1F);
    mtp.nextn_hnorm = b.F32(1, c.HcDim(), 1.0F, 0.1F);
    mtp.nextn_fc_embedding = b.Q8(c.hidden_size, c.hidden_size);
    mtp.nextn_fc_hidden = b.Q8(c.hidden_size, c.hidden_size);
    mtp.nextn_head = b.Mixer(c, false, false);
    m->has_mtp_ = true;
    if (hipDeviceSynchronize() != hipSuccess)
      throw std::runtime_error("synthetic model upload failed");
    return {std::move(m), std::move(blobs)};
  }
};

}  // namespace gufo::models::qwen4exp::rocm

namespace {

namespace qfn = gufo::models::qwen4exp;
namespace rocm = qfn::rocm;
using gufo::core::GgmlType;

void CheckHip(hipError_t error, const char* what) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(error));
  }
}

void Require(bool condition, const std::string& what) {
  if (!condition)
    throw std::runtime_error("assertion failed: " + what);
}

void RequireBitExact(std::span<const float> expected,
                     std::span<const float> actual, const std::string& what) {
  Require(expected.size() == actual.size(), what + " (size mismatch)");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (!std::isfinite(expected[i]) || !std::isfinite(actual[i])) {
      throw std::runtime_error(what + " (non-finite at " + std::to_string(i) +
                               ")");
    }
    if (std::memcmp(&expected[i], &actual[i], sizeof(float)) != 0) {
      throw std::runtime_error(what + " (mismatch at " + std::to_string(i) +
                               ": expected=" + std::to_string(expected[i]) +
                               " actual=" + std::to_string(actual[i]) + ")");
    }
  }
}

void RequireBitExactHalf(std::span<const __half> expected,
                         std::span<const __half> actual,
                         const std::string& what) {
  Require(expected.size() == actual.size(), what + " (half size mismatch)");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    std::uint16_t a = 0, b = 0;
    std::memcpy(&a, &expected[i], 2);
    std::memcpy(&b, &actual[i], 2);
    if (a != b) {
      throw std::runtime_error(
          what + " (half mismatch at " + std::to_string(i) +
          ": expected=" + std::to_string(__half2float(expected[i])) +
          " actual=" + std::to_string(__half2float(actual[i])) + ")");
    }
  }
}

struct DeviceBuf {
  void* ptr{nullptr};
  DeviceBuf() = default;
  explicit DeviceBuf(std::size_t bytes) {
    CheckHip(hipMalloc(&ptr, bytes), "hipMalloc");
  }
  ~DeviceBuf() {
    if (ptr)
      (void)hipFree(ptr);
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
  DeviceBuf(DeviceBuf&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)) {}
  DeviceBuf& operator=(DeviceBuf&& o) noexcept {
    if (this != &o) {
      if (ptr)
        (void)hipFree(ptr);
      ptr = std::exchange(o.ptr, nullptr);
    }
    return *this;
  }
  template<typename T>
  T* As() const noexcept {
    return static_cast<T*>(ptr);
  }
};

// Allocates each expert independently in scrambled order (with 4 KiB read
// margin) and uploads the device pointer table, ensuring indirect kernels
// never assume contiguous stride between experts.
struct ScrambledExpertTable {
  std::vector<DeviceBuf> slabs;
  DeviceBuf table;

  ScrambledExpertTable(std::span<const std::uint8_t> contiguous,
                       std::uint32_t experts) {
    Require(experts > 0 && contiguous.size() % experts == 0,
            "scrambled table size");
    const std::size_t per_expert = contiguous.size() / experts;
    constexpr std::size_t kMargin = 4096;
    std::vector<const void*> ptrs(experts, nullptr);
    slabs.reserve(experts);
    for (std::uint32_t i = 0; i < experts; ++i) {
      // Permutation coprime to power-of-two experts.
      const std::uint32_t e = (i * 7u + 3u) % experts;
      DeviceBuf slab(per_expert + kMargin);
      CheckHip(hipMemcpy(slab.ptr, contiguous.data() + e * per_expert,
                         per_expert, hipMemcpyHostToDevice),
               "scrambled expert upload");
      CheckHip(hipMemset(static_cast<std::uint8_t*>(slab.ptr) + per_expert, 0,
                         kMargin),
               "scrambled margin zero");
      ptrs[e] = slab.ptr;
      slabs.push_back(std::move(slab));
    }
    table = DeviceBuf(experts * sizeof(const void*));
    CheckHip(hipMemcpy(table.ptr, ptrs.data(), experts * sizeof(const void*),
                       hipMemcpyHostToDevice),
             "scrambled table upload");
  }

  const void* const* DevicePtr() const noexcept {
    return static_cast<const void* const*>(table.ptr);
  }
};

void CheckProviderOptions() {
  qfn::ModelOptions opts;
  gufo::ext::ParsedOptions empty;
  qfn::ApplyProviderOptions(empty, opts);
  Require(!opts.stream_experts && opts.expert_cache_bytes == 0,
          "default provider options");

  gufo::ext::ParsedOptions valid;
  valid["--stream-experts"] = true;
  valid["--expert-cache-bytes"] = std::int64_t{64LL << 20};
  qfn::ApplyProviderOptions(valid, opts);
  Require(opts.stream_experts && opts.expert_cache_bytes == (64ULL << 20),
          "applied provider options");

  gufo::ext::ParsedOptions invalid;
  invalid["--expert-cache-bytes"] = std::int64_t{0};
  bool threw = false;
  try {
    qfn::ApplyProviderOptions(invalid, opts);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Require(threw, "non-positive --expert-cache-bytes must throw");
}

void CheckKernelTableAndSplitParity() {
  constexpr std::uint32_t E = 16;
  constexpr std::uint32_t K = 512;
  constexpr std::uint32_t FF = 512;
  constexpr std::uint32_t TOP_K = 4;

  auto dummy_storage = rocm::DeviceModelTestAccess::Empty();
  rocm::DeviceModelTestAccess gen{*dummy_storage, 0xCAFEBABEULL};

  auto check_format_combo = [&](GgmlType gate_type, GgmlType down_type,
                                const std::string& tag) {
    const auto make_bytes = [&](GgmlType type, std::uint32_t rows,
                                std::uint32_t cols) {
      switch (type) {
        case GgmlType::kQ4_K:
          return gen.GenQ4K(rows, cols, E);
        case GgmlType::kQ5_K:
          return gen.GenQ5K(rows, cols, E);
        case GgmlType::kQ5_1:
          return gen.GenQ51(rows, cols, E);
        case GgmlType::kQ6_K:
          return gen.GenQ6K(rows, cols, E);
        case GgmlType::kQ8_0:
          return gen.GenQ8(rows, cols, E);
        default:
          throw std::runtime_error("unexpected test quant type");
      }
    };

    const auto gate_bytes = make_bytes(gate_type, FF, K);
    const auto up_bytes = make_bytes(gate_type, FF, K);
    const auto down_bytes = make_bytes(down_type, K, FF);

    DeviceBuf gate_contig(gate_bytes.size() + 4096);
    DeviceBuf up_contig(up_bytes.size() + 4096);
    DeviceBuf down_contig(down_bytes.size() + 4096);
    CheckHip(hipMemcpy(gate_contig.ptr, gate_bytes.data(), gate_bytes.size(),
                       hipMemcpyHostToDevice),
             "gate contig");
    CheckHip(hipMemcpy(up_contig.ptr, up_bytes.data(), up_bytes.size(),
                       hipMemcpyHostToDevice),
             "up contig");
    CheckHip(hipMemcpy(down_contig.ptr, down_bytes.data(), down_bytes.size(),
                       hipMemcpyHostToDevice),
             "down contig");

    ScrambledExpertTable gate_tbl(gate_bytes, E);
    ScrambledExpertTable up_tbl(up_bytes, E);
    ScrambledExpertTable down_tbl(down_bytes, E);

    // 1. Single-token fused gate+up+SwiGLU+down
    // (qwen4exp_mmq_moe_gated_down_vec)
    //    split across hit/miss passes with zero_dropped = 0.
    {
      std::vector<float> x_host(K);
      for (float& v : x_host)
        v = gen.Uniform() * 0.5F;
      DeviceBuf x_dev(K * sizeof(float));
      DeviceBuf x_q8(qwen4exp_mmq_q8_1_bytes(1, K));
      CheckHip(hipMemcpy(x_dev.ptr, x_host.data(), K * sizeof(float),
                         hipMemcpyHostToDevice),
               "x1");
      Require(qwen4exp_mmq_quantize_q8_1(x_dev.As<float>(), x_q8.ptr, 1, K,
                                         nullptr) == 0,
              tag + " quantize x1");

      const std::vector<std::int32_t> full_ids{1, 5, 9, 14};
      const std::vector<std::int32_t> hit_ids{1, -1, 9, -1};
      const std::vector<std::int32_t> miss_ids{-1, 5, -1, 14};
      DeviceBuf ids_full(TOP_K * sizeof(std::int32_t));
      DeviceBuf ids_hit(TOP_K * sizeof(std::int32_t));
      DeviceBuf ids_miss(TOP_K * sizeof(std::int32_t));
      CheckHip(hipMemcpy(ids_full.ptr, full_ids.data(),
                         TOP_K * sizeof(std::int32_t), hipMemcpyHostToDevice),
               "ids_full");
      CheckHip(hipMemcpy(ids_hit.ptr, hit_ids.data(),
                         TOP_K * sizeof(std::int32_t), hipMemcpyHostToDevice),
               "ids_hit");
      CheckHip(hipMemcpy(ids_miss.ptr, miss_ids.data(),
                         TOP_K * sizeof(std::int32_t), hipMemcpyHostToDevice),
               "ids_miss");

      DeviceBuf gate_ref(TOP_K * FF * sizeof(float));
      DeviceBuf down_ref(TOP_K * K * sizeof(float));
      DeviceBuf gate_split(TOP_K * FF * sizeof(float));
      DeviceBuf down_split(TOP_K * K * sizeof(float));
      DeviceBuf counters(TOP_K * (FF / 32) * sizeof(std::uint32_t));
      CheckHip(
          hipMemset(counters.ptr, 0, TOP_K * (FF / 32) * sizeof(std::uint32_t)),
          "counters");
      // Poison split outputs to catch any missed slot write.
      CheckHip(hipMemset(down_split.ptr, 0x7F, TOP_K * K * sizeof(float)),
               "poison down_split");

      Require(qwen4exp_mmq_moe_gated_down_vec(
                  static_cast<int>(gate_type), gate_contig.ptr, up_contig.ptr,
                  x_q8.ptr, ids_full.As<std::int32_t>(), gate_ref.As<float>(),
                  static_cast<int>(down_type), down_contig.ptr,
                  down_ref.As<float>(), FF, K, E, TOP_K,
                  counters.As<std::uint32_t>(), nullptr) == 0,
              tag + " fused_down resident");

      Require(qwen4exp_mmq_moe_gated_down_vec(
                  static_cast<int>(gate_type), nullptr, nullptr, x_q8.ptr,
                  ids_hit.As<std::int32_t>(), gate_split.As<float>(),
                  static_cast<int>(down_type), nullptr, down_split.As<float>(),
                  FF, K, E, TOP_K, counters.As<std::uint32_t>(), nullptr,
                  gate_tbl.DevicePtr(), up_tbl.DevicePtr(),
                  down_tbl.DevicePtr(), 0) == 0,
              tag + " fused_down hit pass");

      Require(qwen4exp_mmq_moe_gated_down_vec(
                  static_cast<int>(gate_type), nullptr, nullptr, x_q8.ptr,
                  ids_miss.As<std::int32_t>(), gate_split.As<float>(),
                  static_cast<int>(down_type), nullptr, down_split.As<float>(),
                  FF, K, E, TOP_K, counters.As<std::uint32_t>(), nullptr,
                  gate_tbl.DevicePtr(), up_tbl.DevicePtr(),
                  down_tbl.DevicePtr(), 0) == 0,
              tag + " fused_down miss pass");

      CheckHip(hipDeviceSynchronize(), "sync fused_down");
      std::vector<float> ref_h(TOP_K * K), split_h(TOP_K * K);
      CheckHip(hipMemcpy(ref_h.data(), down_ref.ptr,
                         ref_h.size() * sizeof(float), hipMemcpyDeviceToHost),
               "read ref");
      CheckHip(hipMemcpy(split_h.data(), down_split.ptr,
                         split_h.size() * sizeof(float), hipMemcpyDeviceToHost),
               "read split");
      RequireBitExact(ref_h, split_h, tag + " fused_down split table parity");
    }

    // 2. Multi-token (4 rows verify + 16 rows Wave32 split batch for Q4_K/Q5_K)
    //    gated + down split hit/miss parity.
    for (const std::uint32_t n_tok : {4u, 16u}) {
      if (n_tok == 16u && gate_type == GgmlType::kQ8_0)
        continue;  // Wave32 split batch handles Q4_K and Q5_K.
      std::vector<float> x_host(n_tok * K);
      for (float& v : x_host)
        v = gen.Uniform() * 0.5F;
      std::vector<std::int32_t> full_ids(n_tok * TOP_K);
      std::vector<std::int32_t> hit_ids(n_tok * TOP_K, -1);
      std::vector<std::int32_t> miss_ids(n_tok * TOP_K, -1);
      for (std::size_t i = 0; i < full_ids.size(); ++i) {
        const auto e = static_cast<std::int32_t>((i * 5u + 2u) % E);
        full_ids[i] = e;
        if (e < 8)
          hit_ids[i] = e;
        else
          miss_ids[i] = e;
      }
      DeviceBuf x_dev(x_host.size() * sizeof(float));
      DeviceBuf ids_full(full_ids.size() * sizeof(std::int32_t));
      DeviceBuf ids_hit(hit_ids.size() * sizeof(std::int32_t));
      DeviceBuf ids_miss(miss_ids.size() * sizeof(std::int32_t));
      CheckHip(hipMemcpy(x_dev.ptr, x_host.data(),
                         x_host.size() * sizeof(float), hipMemcpyHostToDevice),
               "x_tok");
      CheckHip(hipMemcpy(ids_full.ptr, full_ids.data(),
                         full_ids.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice),
               "ids_full_tok");
      CheckHip(hipMemcpy(ids_hit.ptr, hit_ids.data(),
                         hit_ids.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice),
               "ids_hit_tok");
      CheckHip(hipMemcpy(ids_miss.ptr, miss_ids.data(),
                         miss_ids.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice),
               "ids_miss_tok");

      const std::size_t gate_elems = std::size_t{n_tok} * TOP_K * FF;
      DeviceBuf gate_ref(gate_elems * sizeof(float));
      DeviceBuf gate_split(gate_elems * sizeof(float));
      CheckHip(hipMemset(gate_split.ptr, 0x7F, gate_elems * sizeof(float)),
               "poison gate_split");

      Require(qwen4exp_mmq_moe_gated_vec(
                  static_cast<int>(gate_type), gate_contig.ptr, up_contig.ptr,
                  x_dev.As<float>(), ids_full.As<std::int32_t>(),
                  gate_ref.As<float>(), FF, K, n_tok, E, TOP_K, nullptr) == 0,
              tag + " gated_vec resident n=" + std::to_string(n_tok));
      Require(qwen4exp_mmq_moe_gated_vec(
                  static_cast<int>(gate_type), nullptr, nullptr,
                  x_dev.As<float>(), ids_hit.As<std::int32_t>(),
                  gate_split.As<float>(), FF, K, n_tok, E, TOP_K, nullptr,
                  gate_tbl.DevicePtr(), up_tbl.DevicePtr(), 0) == 0,
              tag + " gated_vec hit n=" + std::to_string(n_tok));
      Require(qwen4exp_mmq_moe_gated_vec(
                  static_cast<int>(gate_type), nullptr, nullptr,
                  x_dev.As<float>(), ids_miss.As<std::int32_t>(),
                  gate_split.As<float>(), FF, K, n_tok, E, TOP_K, nullptr,
                  gate_tbl.DevicePtr(), up_tbl.DevicePtr(), 0) == 0,
              tag + " gated_vec miss n=" + std::to_string(n_tok));
      CheckHip(hipDeviceSynchronize(), "sync gated_vec");

      std::vector<float> ref_g(gate_elems), split_g(gate_elems);
      CheckHip(hipMemcpy(ref_g.data(), gate_ref.ptr, gate_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "read ref_g");
      CheckHip(hipMemcpy(split_g.data(), gate_split.ptr,
                         gate_elems * sizeof(float), hipMemcpyDeviceToHost),
               "read split_g");
      RequireBitExact(ref_g, split_g,
                      tag + " gated_vec split n=" + std::to_string(n_tok));

      if (n_tok == 4u && down_type != GgmlType::kQ6_K) {
        const std::size_t down_elems = std::size_t{n_tok} * TOP_K * K;
        DeviceBuf down_ref(down_elems * sizeof(float));
        DeviceBuf down_split(down_elems * sizeof(float));
        CheckHip(hipMemset(down_split.ptr, 0x7F, down_elems * sizeof(float)),
                 "poison down_split4");
        Require(qwen4exp_mmq_moe_vec(
                    static_cast<int>(down_type), down_contig.ptr,
                    gate_ref.As<float>(), ids_full.As<std::int32_t>(),
                    down_ref.As<float>(), K, FF, n_tok, E, TOP_K, nullptr) == 0,
                tag + " moe_vec resident");
        Require(qwen4exp_mmq_moe_vec(
                    static_cast<int>(down_type), nullptr,
                    gate_split.As<float>(), ids_hit.As<std::int32_t>(),
                    down_split.As<float>(), K, FF, n_tok, E, TOP_K, nullptr,
                    nullptr, nullptr, down_tbl.DevicePtr(), nullptr, 0) == 0,
                tag + " moe_vec hit");
        Require(qwen4exp_mmq_moe_vec(
                    static_cast<int>(down_type), nullptr,
                    gate_split.As<float>(), ids_miss.As<std::int32_t>(),
                    down_split.As<float>(), K, FF, n_tok, E, TOP_K, nullptr,
                    nullptr, nullptr, down_tbl.DevicePtr(), nullptr, 0) == 0,
                tag + " moe_vec miss");
        CheckHip(hipDeviceSynchronize(), "sync moe_vec");
        std::vector<float> ref_d(down_elems), split_d(down_elems);
        CheckHip(hipMemcpy(ref_d.data(), down_ref.ptr,
                           down_elems * sizeof(float), hipMemcpyDeviceToHost),
                 "read ref_d");
        CheckHip(hipMemcpy(split_d.data(), down_split.ptr,
                           down_elems * sizeof(float), hipMemcpyDeviceToHost),
                 "read split_d");
        RequireBitExact(ref_d, split_d, tag + " moe_vec split parity");
      }
    }

    // 3. Grouped MMQ prefill (qwen4exp_mmq_*_moe_raw) indirect table parity.
    {
      constexpr std::uint32_t N = 24;
      std::vector<float> x_host(N * K);
      for (float& v : x_host)
        v = gen.Uniform() * 0.5F;
      std::vector<std::int32_t> ids_host(N * TOP_K);
      for (std::size_t i = 0; i < ids_host.size(); ++i)
        ids_host[i] = static_cast<std::int32_t>((i * 3u + 1u) % E);
      DeviceBuf x_dev(x_host.size() * sizeof(float));
      DeviceBuf ids_dev(ids_host.size() * sizeof(std::int32_t));
      CheckHip(hipMemcpy(x_dev.ptr, x_host.data(),
                         x_host.size() * sizeof(float), hipMemcpyHostToDevice),
               "x_mmq");
      CheckHip(hipMemcpy(ids_dev.ptr, ids_host.data(),
                         ids_host.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice),
               "ids_mmq");
      const std::size_t out_elems = std::size_t{N} * TOP_K * FF;
      DeviceBuf out_ref(out_elems * sizeof(float));
      DeviceBuf out_tbl(out_elems * sizeof(float));
      auto run_raw = [&](const void* w, const void* const* wt, float* out) {
        if (gate_type == GgmlType::kQ4_K) {
          return qwen4exp_mmq_q4_K_moe_raw(w, x_dev.As<float>(),
                                           ids_dev.As<std::int32_t>(), out, FF,
                                           K, N, E, TOP_K, nullptr, wt);
        }
        if (gate_type == GgmlType::kQ5_K) {
          return qwen4exp_mmq_q5_K_moe_raw(w, x_dev.As<float>(),
                                           ids_dev.As<std::int32_t>(), out, FF,
                                           K, N, E, TOP_K, nullptr, wt);
        }
        return qwen4exp_mmq_q8_0_moe_raw(w, x_dev.As<float>(),
                                         ids_dev.As<std::int32_t>(), out, FF, K,
                                         N, E, TOP_K, nullptr, wt);
      };
      Require(run_raw(gate_contig.ptr, nullptr, out_ref.As<float>()) == 0,
              tag + " mmq_raw resident");
      Require(run_raw(nullptr, gate_tbl.DevicePtr(), out_tbl.As<float>()) == 0,
              tag + " mmq_raw table");
      CheckHip(hipDeviceSynchronize(), "sync mmq_raw");
      std::vector<float> ref_h(out_elems), tbl_h(out_elems);
      CheckHip(hipMemcpy(ref_h.data(), out_ref.ptr, out_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "read mmq ref");
      CheckHip(hipMemcpy(tbl_h.data(), out_tbl.ptr, out_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "read mmq tbl");
      RequireBitExact(ref_h, tbl_h, tag + " mmq_raw table parity");
    }

    // 4. WMMA F16 routed GEMM (RoutedGatedF16Gemm + RoutedF16Gemm) table
    //    parity.
    {
      constexpr std::uint32_t N = 24;
      constexpr std::uint32_t TILE = 128;
      std::vector<__half> x_host(N * K);
      for (__half& v : x_host)
        v = __float2half(gen.Uniform() * 0.5F);
      // Group rows into 16 experts with simple deterministic slots.
      std::vector<std::int32_t> bounds(E + 1, 0);
      std::vector<std::int32_t> rows_in(N * TOP_K);
      std::vector<std::int32_t> rows_out(N * TOP_K);
      std::vector<std::int32_t> tiles;
      const std::uint32_t per_e = (N * TOP_K) / E;
      for (std::uint32_t e = 0; e < E; ++e) {
        bounds[e + 1] = bounds[e] + static_cast<std::int32_t>(per_e);
        tiles.push_back(static_cast<std::int32_t>(e));
        for (std::uint32_t r = 0; r < per_e; ++r) {
          const std::uint32_t idx = e * per_e + r;
          rows_in[idx] = static_cast<std::int32_t>(idx % N);
          rows_out[idx] = static_cast<std::int32_t>(idx);
        }
      }
      DeviceBuf x_dev(x_host.size() * sizeof(__half));
      DeviceBuf bounds_dev(bounds.size() * sizeof(std::int32_t));
      DeviceBuf tiles_dev(tiles.size() * sizeof(std::int32_t));
      DeviceBuf rin_dev(rows_in.size() * sizeof(std::int32_t));
      DeviceBuf rout_dev(rows_out.size() * sizeof(std::int32_t));
      CheckHip(hipMemcpy(x_dev.ptr, x_host.data(),
                         x_host.size() * sizeof(__half), hipMemcpyHostToDevice),
               "wmma x");
      CheckHip(hipMemcpy(bounds_dev.ptr, bounds.data(),
                         bounds.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice),
               "wmma bounds");
      CheckHip(
          hipMemcpy(tiles_dev.ptr, tiles.data(),
                    tiles.size() * sizeof(std::int32_t), hipMemcpyHostToDevice),
          "wmma tiles");
      CheckHip(hipMemcpy(rin_dev.ptr, rows_in.data(),
                         rows_in.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice),
               "wmma rin");
      CheckHip(hipMemcpy(rout_dev.ptr, rows_out.data(),
                         rows_out.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice),
               "wmma rout");

      const std::size_t mid_elems = std::size_t{N} * TOP_K * FF;
      DeviceBuf mid_ref(mid_elems * sizeof(__half));
      DeviceBuf mid_tbl(mid_elems * sizeof(__half));
      CheckHip(hipMemset(mid_ref.ptr, 0x7F, mid_elems * sizeof(__half)),
               "poison wmma mid ref");
      CheckHip(hipMemset(mid_tbl.ptr, 0x7F, mid_elems * sizeof(__half)),
               "poison wmma mid tbl");
      const auto gwt = static_cast<rocm::WeightType>(gate_type);
      const auto dwt = static_cast<rocm::WeightType>(down_type);

      if (gate_type == GgmlType::kQ4_K || gate_type == GgmlType::kQ5_K ||
          gate_type == GgmlType::kQ8_0) {
        Require(
            rocm::RoutedGatedF16Gemm(
                gate_contig.ptr, up_contig.ptr, gwt, x_dev.As<__half>(),
                tiles_dev.As<std::int32_t>(), E, bounds_dev.As<std::int32_t>(),
                rin_dev.As<std::int32_t>(), rout_dev.As<std::int32_t>(),
                mid_ref.As<__half>(), FF, K, nullptr),
            tag + " RoutedGatedF16Gemm resident");
        Require(rocm::RoutedGatedF16Gemm(
                    nullptr, nullptr, gwt, x_dev.As<__half>(),
                    tiles_dev.As<std::int32_t>(), E,
                    bounds_dev.As<std::int32_t>(), rin_dev.As<std::int32_t>(),
                    rout_dev.As<std::int32_t>(), mid_tbl.As<__half>(), FF, K,
                    nullptr, gate_tbl.DevicePtr(), up_tbl.DevicePtr()),
                tag + " RoutedGatedF16Gemm table");
        CheckHip(hipDeviceSynchronize(), "sync wmma gated");
        std::vector<__half> ref_m(mid_elems), tbl_m(mid_elems);
        CheckHip(hipMemcpy(ref_m.data(), mid_ref.ptr,
                           mid_elems * sizeof(__half), hipMemcpyDeviceToHost),
                 "read wmma mid ref");
        CheckHip(hipMemcpy(tbl_m.data(), mid_tbl.ptr,
                           mid_elems * sizeof(__half), hipMemcpyDeviceToHost),
                 "read wmma mid tbl");
        RequireBitExactHalf(ref_m, tbl_m, tag + " RoutedGatedF16Gemm table");
      }

      if (down_type == GgmlType::kQ5_1 || down_type == GgmlType::kQ6_K ||
          down_type == GgmlType::kQ8_0) {
        const std::size_t down_elems = std::size_t{N} * TOP_K * K;
        // RoutedF16GEMMKernel (tile_rows = 48, F32 output; Q5_1/Q8_0)
        if (down_type != GgmlType::kQ6_K) {
          DeviceBuf down_ref(down_elems * sizeof(float));
          DeviceBuf down_tbl_out(down_elems * sizeof(float));
          Require(rocm::RoutedF16Gemm(
                      down_contig.ptr, dwt, mid_ref.As<__half>(),
                      tiles_dev.As<std::int32_t>(), E, 48,
                      bounds_dev.As<std::int32_t>(),
                      rout_dev.As<std::int32_t>(), rout_dev.As<std::int32_t>(),
                      nullptr, down_ref.As<float>(), nullptr, K, FF, nullptr),
                  tag + " RoutedF16Gemm48 resident");
          Require(rocm::RoutedF16Gemm(nullptr, dwt, mid_tbl.As<__half>(),
                                      tiles_dev.As<std::int32_t>(), E, 48,
                                      bounds_dev.As<std::int32_t>(),
                                      rout_dev.As<std::int32_t>(),
                                      rout_dev.As<std::int32_t>(), nullptr,
                                      down_tbl_out.As<float>(), nullptr, K, FF,
                                      nullptr, down_tbl.DevicePtr()),
                  tag + " RoutedF16Gemm48 table");
          CheckHip(hipDeviceSynchronize(), "sync wmma down48");
          std::vector<float> ref_d(down_elems), tbl_d(down_elems);
          CheckHip(hipMemcpy(ref_d.data(), down_ref.ptr,
                             down_elems * sizeof(float), hipMemcpyDeviceToHost),
                   "read wmma down ref");
          CheckHip(hipMemcpy(tbl_d.data(), down_tbl_out.ptr,
                             down_elems * sizeof(float), hipMemcpyDeviceToHost),
                   "read wmma down tbl");
          RequireBitExact(ref_d, tbl_d, tag + " RoutedF16Gemm48 table");
        }
        // RoutedDownF16Kernel (tile_rows = 128, F16 output)
        DeviceBuf down_half_ref(down_elems * sizeof(__half));
        DeviceBuf down_half_tbl(down_elems * sizeof(__half));
        Require(rocm::RoutedF16Gemm(
                    down_contig.ptr, dwt, mid_ref.As<__half>(),
                    tiles_dev.As<std::int32_t>(), E, TILE,
                    bounds_dev.As<std::int32_t>(), rout_dev.As<std::int32_t>(),
                    rout_dev.As<std::int32_t>(), nullptr, nullptr,
                    down_half_ref.As<__half>(), K, FF, nullptr),
                tag + " RoutedDownF16 resident");
        Require(rocm::RoutedF16Gemm(nullptr, dwt, mid_tbl.As<__half>(),
                                    tiles_dev.As<std::int32_t>(), E, TILE,
                                    bounds_dev.As<std::int32_t>(),
                                    rout_dev.As<std::int32_t>(),
                                    rout_dev.As<std::int32_t>(), nullptr,
                                    nullptr, down_half_tbl.As<__half>(), K, FF,
                                    nullptr, down_tbl.DevicePtr()),
                tag + " RoutedDownF16 table");
        CheckHip(hipDeviceSynchronize(), "sync wmma down");
        std::vector<__half> ref_dh(down_elems), tbl_dh(down_elems);
        CheckHip(hipMemcpy(ref_dh.data(), down_half_ref.ptr,
                           down_elems * sizeof(__half), hipMemcpyDeviceToHost),
                 "read wmma down half ref");
        CheckHip(hipMemcpy(tbl_dh.data(), down_half_tbl.ptr,
                           down_elems * sizeof(__half), hipMemcpyDeviceToHost),
                 "read wmma down half tbl");
        RequireBitExactHalf(ref_dh, tbl_dh, tag + " RoutedDownF16 table");
      }
    }
  };

  check_format_combo(GgmlType::kQ4_K, GgmlType::kQ5_1, "Q4_K+Q5_1");
  check_format_combo(GgmlType::kQ5_K, GgmlType::kQ6_K, "Q5_K+Q6_K");
  check_format_combo(GgmlType::kQ8_0, GgmlType::kQ8_0, "Q8_0+Q8_0");
}

qfn::Config SyntheticQwen4Config() {
  qfn::Config c;
  c.num_layers = 4;  // 3 DeltaNet + 1 full attention
  c.num_layers_all = 5;
  c.nextn_layers = 1;
  c.hidden_size = 2048;
  c.vocab_size = 4096;
  c.context_length = 4096;
  c.rms_eps = 1e-6F;
  c.hc_count = 4;
  c.hc_low_rank = 256;
  c.full_attention_interval = 4;
  c.num_heads = 16;
  c.num_kv_heads = 2;
  c.head_dim = 256;
  c.rotary_dim = 64;
  c.rope_theta = 1e7F;
  c.rope_sections = {11, 11, 10, 0};
  c.indexer_heads = 4;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 32;
  c.ssm_inner_size = 4096;
  c.num_experts = 32;
  c.num_experts_used = 8;
  c.expert_ff = 512;
  c.shared_expert_ff = 512;
  c.ple_layer = -1;
  return c;
}

void CheckExecutorEndToEndParity() {
  const qfn::Config c = SyntheticQwen4Config();
  auto resident_built = rocm::DeviceModelTestAccess::Build(c, false);
  auto streamed_built = rocm::DeviceModelTestAccess::Build(c, true);
  Require(!resident_built.model->streamed_experts(), "resident flag");
  Require(streamed_built.model->streamed_experts(), "streamed flag");

  // Write the 4 layers' routed expert blobs across two unaligned shard files.
  TemporaryDirectory dir("qwen4exp-expert-stream");
  const auto shard0_path = dir.path() / "shard0.bin";
  const auto shard1_path = dir.path() / "shard1.bin";
  std::array<std::vector<std::uint8_t>, 2> shard_data;
  // Deliberately unaligned header offsets to exercise aligned direct reads.
  shard_data[0].resize(64, 0);
  shard_data[1].resize(96, 0);

  qfn::ModelWeights meta;
  meta.config = c;
  meta.layers.resize(c.num_layers);
  std::uint64_t total_expert_bytes = 0;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const std::size_t shard = il >= 2 ? 1 : 0;
    auto& lw = meta.layers[il];
    qfn::TensorRef* refs[3] = {&lw.ffn_gate_exps, &lw.ffn_up_exps,
                               &lw.ffn_down_exps};
    const std::uint32_t rows[3] = {c.expert_ff, c.expert_ff, c.hidden_size};
    const std::uint32_t cols[3] = {c.hidden_size, c.hidden_size, c.expert_ff};
    for (int p = 0; p < 3; ++p) {
      const auto& blob = streamed_built.layer_experts[il].pieces[p];
      refs[p]->shard = shard;
      refs[p]->file_offset = shard_data[shard].size();
      refs[p]->type = streamed_built.layer_experts[il].types[p];
      refs[p]->rows = rows[p];
      refs[p]->cols = cols[p];
      refs[p]->experts = c.num_experts;
      shard_data[shard].insert(shard_data[shard].end(), blob.begin(),
                               blob.end());
      total_expert_bytes += blob.size();
    }
  }
  const auto write_file = [](const std::filesystem::path& path,
                             const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    Require(static_cast<bool>(out), "write shard " + path.string());
  };
  write_file(shard0_path, shard_data[0]);
  write_file(shard1_path, shard_data[1]);

  std::string map_err;
  auto map0 = gufo::platform::ReadOnlyMappedFile::Open(shard0_path, &map_err);
  auto map1 = gufo::platform::ReadOnlyMappedFile::Open(shard1_path, &map_err);
  Require(map0.valid() && map1.valid(), "open shards: " + map_err);
  std::array<gufo::core::GgufMappedRegion, 2> regions{};
  regions[0].data = map0.data();
  regions[0].size = map0.size();
  regions[0].file_descriptor = map0.PlatformHandle();
  regions[1].data = map1.data();
  regions[1].size = map1.size();
  regions[1].file_descriptor = map1.PlatformHandle();
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    auto& lw = meta.layers[il];
    for (qfn::TensorRef* ref :
         {&lw.ffn_gate_exps, &lw.ffn_up_exps, &lw.ffn_down_exps}) {
      ref->data = static_cast<const std::uint8_t*>(regions[ref->shard].data) +
                  ref->file_offset;
    }
  }

  // Check valid and invalid QWEN4EXP_EXPERT_HISTOGRAM_V1 handling.
  const auto hist_path = dir.path() / "model.expert-histogram";
  {
    std::ofstream out(hist_path, std::ios::trunc);
    out << "QWEN4EXP_EXPERT_HISTOGRAM_V1\n"
        << "0 7 500\n"
        << "0 3 400\n"
        << "1 12 300\n";
  }
  std::string err;
  // Cap cache to ~30% of routed expert bytes so every pass sees mixed hits,
  // cold misses, split hit/miss overlap, eviction, and layer-ahead prefetch.
  const std::uint64_t small_cache = total_expert_bytes / 3;
  constexpr std::uint64_t kAmpleGrant = std::uint64_t{1} << 40;
  {
    auto seeded = rocm::ExpertStore::Create(meta, regions, small_cache, 64,
                                            hist_path.string(), "", &err);
    Require(seeded != nullptr, "seeded store: " + err);
    Require(seeded->Handle()->Fit(kAmpleGrant), "seeded fit");
    const auto after_fit = seeded->GetStats();
    // Querying ranked experts 7 and 3 in layer 0 must hit immediately.
    std::vector<std::int32_t> probe_ids(c.num_experts_used, 7);
    probe_ids[1] = 3;
    DeviceBuf probe_dev(probe_ids.size() * sizeof(std::int32_t));
    CheckHip(hipMemcpy(probe_dev.ptr, probe_ids.data(),
                       probe_ids.size() * sizeof(std::int32_t),
                       hipMemcpyHostToDevice),
             "probe routes");
    const void* const* g = nullptr;
    const void* const* u = nullptr;
    const void* const* d = nullptr;
    Require(seeded->Prepare(0, probe_dev.As<std::int32_t>(), 1, &g, &u, &d),
            "seeded prepare");
    const auto stats = seeded->GetStats();
    Require(stats.hits == c.num_experts_used &&
                stats.bytes_read == after_fit.bytes_read,
            "histogram-seeded experts should hit with zero extra disk reads");
  }
  const auto bad_hist_path = dir.path() / "bad.expert-histogram";
  {
    std::ofstream out(bad_hist_path, std::ios::trunc);
    out << "NOT_A_HISTOGRAM\n0 0 1\n";
  }
  auto store = rocm::ExpertStore::Create(meta, regions, small_cache, 64,
                                         bad_hist_path.string(), "", &err);
  Require(store != nullptr, "fallback store: " + err);
  Require(store->Handle()->Fit(kAmpleGrant), "store fit");

  rocm::Executor::Options base_opts;
  base_opts.ops = &rocm::testing::OpsForHidden(c.hidden_size);
  base_opts.max_batch = 64;
  base_opts.narrow_batch = 64;
  base_opts.max_logit_rows = 16;
  base_opts.max_speculative = 8;
  base_opts.max_context = 256;

  auto res_exec =
      rocm::Executor::Create(*resident_built.model, nullptr, base_opts, &err);
  Require(res_exec != nullptr, "resident executor: " + err);

  auto str_opts = base_opts;
  str_opts.expert_store = store.get();
  auto str_exec =
      rocm::Executor::Create(*streamed_built.model, nullptr, str_opts, &err);
  Require(str_exec != nullptr, "streamed executor: " + err);

  auto res_s0 =
      res_exec->CreateSession(gufo::core::SessionMode::kSpeculative, 256, &err);
  auto str_s0 =
      str_exec->CreateSession(gufo::core::SessionMode::kSpeculative, 256, &err);
  auto res_s1 =
      res_exec->CreateSession(gufo::core::SessionMode::kSpeculative, 256, &err);
  auto str_s1 =
      str_exec->CreateSession(gufo::core::SessionMode::kSpeculative, 256, &err);
  Require(res_s0 && str_s0 && res_s1 && str_s1, "sessions: " + err);

  // 1. Prefill 24 tokens (exercises WMMA/MMQ prefill + Expect(0) + prefetch).
  std::vector<std::int32_t> prompt0(24);
  std::vector<std::int32_t> prompt1(20);
  for (std::size_t i = 0; i < prompt0.size(); ++i)
    prompt0[i] = static_cast<std::int32_t>((i * 37u + 11u) % c.vocab_size);
  for (std::size_t i = 0; i < prompt1.size(); ++i)
    prompt1[i] = static_cast<std::int32_t>((i * 53u + 19u) % c.vocab_size);

  std::vector<float> res_logits(c.vocab_size), str_logits(c.vocab_size);
  Require(res_exec->Forward(*res_s0, prompt0, 1, res_logits.data(),
                            rocm::Executor::ForwardMode::kPrefill, &err),
          "res prefill0: " + err);
  Require(str_exec->Forward(*str_s0, prompt0, 1, str_logits.data(),
                            rocm::Executor::ForwardMode::kPrefill, &err),
          "str prefill0: " + err);
  RequireBitExact(res_logits, str_logits, "prefill24 bit-exact parity");

  Require(res_exec->Forward(*res_s1, prompt1, 1, res_logits.data(),
                            rocm::Executor::ForwardMode::kPrefill, &err),
          "res prefill1: " + err);
  Require(str_exec->Forward(*str_s1, prompt1, 1, str_logits.data(),
                            rocm::Executor::ForwardMode::kPrefill, &err),
          "str prefill1: " + err);
  RequireBitExact(res_logits, str_logits, "prefill20 bit-exact parity");

  // 2. Four 1-token AR decode steps (exercises fused_single + hit/miss overlap
  //    + layer-ahead router prefetch + cache eviction).
  std::int32_t next_tok = 42;
  for (int step = 0; step < 4; ++step) {
    const std::array<std::int32_t, 1> one{next_tok};
    Require(res_exec->Forward(*res_s0, one, 1, res_logits.data(),
                              rocm::Executor::ForwardMode::kDecode, &err),
            "res decode: " + err);
    Require(str_exec->Forward(*str_s0, one, 1, str_logits.data(),
                              rocm::Executor::ForwardMode::kDecode, &err),
            "str decode: " + err);
    RequireBitExact(res_logits, str_logits,
                    "decode step " + std::to_string(step) + " parity");
    next_tok = static_cast<std::int32_t>(
        std::max_element(res_logits.begin(), res_logits.end()) -
        res_logits.begin());
  }

  // 3. Multi-token speculative verify (4 tokens -> fused_gated_vec + split).
  const std::array<std::int32_t, 4> verify_toks{next_tok, 17, 293, 1021};
  std::vector<float> res_v(4 * c.vocab_size), str_v(4 * c.vocab_size);
  Require(res_exec->Forward(*res_s0, verify_toks, 4, res_v.data(),
                            rocm::Executor::ForwardMode::kVerify, &err),
          "res verify: " + err);
  Require(str_exec->Forward(*str_s0, verify_toks, 4, str_v.data(),
                            rocm::Executor::ForwardMode::kVerify, &err),
          "str verify: " + err);
  RequireBitExact(res_v, str_v, "verify4 bit-exact parity");

  // 4. Batched decode (2 sessions x 4 tokens = 8 rows, then 2 x 8 = 16 rows
  //    -> exercises MoeBatch + Wave32 split hit/miss overlap).
  const std::array<std::int32_t, 4> b0_4{11, 22, 33, 44};
  const std::array<std::int32_t, 4> b1_4{55, 66, 77, 88};
  const std::array<rocm::Executor::BatchItem, 2> res_batch4{
      {{res_s0.get(), b0_4, true}, {res_s1.get(), b1_4, true}}};
  const std::array<rocm::Executor::BatchItem, 2> str_batch4{
      {{str_s0.get(), b0_4, true}, {str_s1.get(), b1_4, true}}};
  Require(res_exec->ForwardBatch(res_batch4, &err), "res batch8: " + err);
  Require(str_exec->ForwardBatch(str_batch4, &err), "str batch8: " + err);
  std::vector<float> res_b(8 * c.vocab_size), str_b(8 * c.vocab_size);
  Require(res_exec->SelectBatchLogits(0, 8, res_b.data(), &err),
          "res select8: " + err);
  Require(str_exec->SelectBatchLogits(0, 8, str_b.data(), &err),
          "str select8: " + err);
  RequireBitExact(res_b, str_b, "ForwardBatch 8-row bit-exact parity");

  const std::array<std::int32_t, 8> b0_8{101, 202, 303, 404,
                                         505, 606, 707, 808};
  const std::array<std::int32_t, 8> b1_8{909,  1001, 1102, 1203,
                                         1304, 1405, 1506, 1607};
  const std::array<rocm::Executor::BatchItem, 2> res_batch8{
      {{res_s0.get(), b0_8, false}, {res_s1.get(), b1_8, false}}};
  const std::array<rocm::Executor::BatchItem, 2> str_batch8{
      {{str_s0.get(), b0_8, false}, {str_s1.get(), b1_8, false}}};
  if (!res_exec->ForwardBatch(res_batch8, &err))
    throw std::runtime_error("res batch16: " + err);
  if (!str_exec->ForwardBatch(str_batch8, &err))
    throw std::runtime_error("str batch16: " + err);
  std::vector<float> res_b16(16 * c.vocab_size), str_b16(16 * c.vocab_size);
  Require(res_exec->SelectBatchLogits(0, 16, res_b16.data(), &err),
          "res select16: " + err);
  Require(str_exec->SelectBatchLogits(0, 16, str_b16.data(), &err),
          "str select16: " + err);
  RequireBitExact(res_b16, str_b16, "ForwardBatch 16-row bit-exact parity");

  const auto stats = store->GetStats();
  Require(stats.uses > 0 && stats.hits > 0 && stats.bytes_read > 0,
          "expected non-trivial cache hits and SSD reads during streaming");
  str_exec.reset();
  store->Log();
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    return 77;
  }
  try {
    if (qwen4exp_mmq_init(0) != 0) {
      throw std::runtime_error("qwen4exp_mmq_init failed");
    }
    CheckProviderOptions();
    CheckKernelTableAndSplitParity();
    CheckExecutorEndToEndParity();
  } catch (const std::exception& e) {
    std::cerr << "qwen4exp_expert_stream_ops_test FAILED: " << e.what() << '\n';
    return 1;
  }
  std::cout << "qwen4exp_expert_stream_ops_test PASSED\n";
  return 0;
}
