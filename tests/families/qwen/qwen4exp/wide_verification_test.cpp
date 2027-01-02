// A wide copy verification (Executor::ForwardWide) must give every row the
// logits of consecutive verification passes of at most eight rows, and a
// rollback to any kept prefix must continue exactly as those passes cut back
// at the same token. A small synthetic model keeps the production layer
// geometry and weight formats (Q8_0 projections, Q4_K/Q5_1 experts, BF16
// indexer, F16 router, PLE and the Q8_0 MTP block) with four trunk layers
// and a reduced vocabulary and expert count, so no model file is loaded.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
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

#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/platform/os/fs.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"
#include "tests/support/temporary_directory.hpp"

namespace gufo::models::qwen4exp::rocm {

using core::GgmlType;

struct DeviceModelTestAccess {
  DeviceModel& model;
  std::uint64_t state;

  std::uint64_t Next() {
    // splitmix64
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  float Uniform() {  // [-1, 1)
    return static_cast<float>(Next() >> 40) / 8388608.0F - 1.0F;
  }

  void* Upload(const std::vector<std::uint8_t>& bytes) {
    void* p = nullptr;
    constexpr std::size_t kTail = 4096;
    if (hipMalloc(&p, bytes.size() + kTail) != hipSuccess ||
        hipMemcpy(p, bytes.data(), bytes.size(), hipMemcpyHostToDevice) !=
            hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(p) + bytes.size(), 0, kTail) !=
            hipSuccess)
      throw std::runtime_error("synthetic weight upload failed");
    model.allocations_.push_back(p);
    return p;
  }
  static void PutHalf(std::uint8_t* dst, float value) {
    const auto h = static_cast<_Float16>(value);
    std::memcpy(dst, &h, 2);
  }

  DeviceTensor Make(GgmlType type, std::uint32_t rows, std::uint32_t cols,
                    std::vector<std::uint8_t> bytes, std::uint32_t experts) {
    DeviceTensor t;
    t.data = Upload(bytes);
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
  DeviceTensor F32(std::uint32_t rows, std::uint32_t cols, float center,
                   float spread) {
    std::vector<std::uint8_t> bytes(std::size_t{rows} * cols * 4);
    for (std::size_t i = 0; i < bytes.size() / 4; ++i) {
      const float v = center + spread * Uniform();
      std::memcpy(bytes.data() + 4 * i, &v, 4);
    }
    return Make(GgmlType::kF32, rows, cols, std::move(bytes), 1);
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
  /// Uniform int8 quants have a standard deviation of about 73.
  DeviceTensor Q8(std::uint32_t rows, std::uint32_t cols,
                  std::uint32_t experts = 1, float spread = 0.0F) {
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
    return Make(GgmlType::kQ8_0, rows, cols, std::move(bytes), experts);
  }
  /// Random 6-bit scales and minimums; dmin = 7.5 d centres the weights.
  DeviceTensor Q4K(std::uint32_t rows, std::uint32_t cols,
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
    return Make(GgmlType::kQ4_K, rows, cols, std::move(bytes), experts);
  }
  DeviceTensor Q51(std::uint32_t rows, std::uint32_t cols,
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
    return Make(GgmlType::kQ5_1, rows, cols, std::move(bytes), experts);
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
  void Ffn(const Config& c, DeviceLayer& l, bool q8_experts) {
    const auto e = c.num_experts;
    l.router = Half(GgmlType::kF16, e + 1, c.hidden_size, 0.05F);
    if (q8_experts) {
      l.ffn_gate_exps = Q8(c.expert_ff, c.hidden_size, e);
      l.ffn_up_exps = Q8(c.expert_ff, c.hidden_size, e);
      l.ffn_down_exps = Q8(c.hidden_size, c.expert_ff, e);
    } else {
      l.ffn_gate_exps = Q4K(c.expert_ff, c.hidden_size, e);
      l.ffn_up_exps = Q4K(c.expert_ff, c.hidden_size, e);
      l.ffn_down_exps = Q51(c.hidden_size, c.expert_ff, e);
    }
    l.shexp_gate = Q8(c.shared_expert_ff, c.hidden_size);
    l.shexp_up = Q8(c.shared_expert_ff, c.hidden_size);
    l.shexp_down = Q8(c.hidden_size, c.shared_expert_ff);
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

  static std::unique_ptr<DeviceModel> Build(const Config& c) {
    std::unique_ptr<DeviceModel> m(new DeviceModel());
    DeviceModelTestAccess b{*m, 0x5EED};
    m->config_ = c;
    const MixerHeads all = MixerHeads::All(c);
    if (all.SsmKeyDim() != c.SsmKeyDim() ||
        all.SsmValueDim() != c.SsmValueDim() ||
        all.SsmConvChannels() != c.SsmConvChannels() ||
        all.AttentionQDim() != c.AttentionQDim() ||
        all.AttentionKvDim() != c.AttentionKvDim()) {
      throw std::runtime_error("MixerHeads::All does not match Config");
    }
    m->trunk_heads_ = all;
    m->token_embd_ = b.Q8(c.vocab_size, c.hidden_size, 1, 0.05F);
    m->output_ = b.Q8(c.vocab_size, c.hidden_size);
    m->output_bytes_ = std::size_t{c.vocab_size} * (c.hidden_size / 32 * 34);
    m->hc_head_ = b.Mixer(c, false, false);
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
      if (c.IsPleLayer(il)) {
        l.ple_key = b.Q8(c.HcDim(), c.PleEmbeddingDim());
        l.ple_value = b.Q8(c.hidden_size, c.PleEmbeddingDim());
        l.ple_norm_key = b.F32(1, c.HcDim(), 1.0F, 0.1F);
        l.ple_norm_query = b.F32(1, c.HcDim(), 1.0F, 0.1F);
        l.ple_norm_conv = b.F32(1, c.HcDim(), 1.0F, 0.1F);
        l.ple_conv1d = b.F32(c.HcDim(), c.ple_conv_kernel, 0.0F, 0.5F);
      }
      b.Ffn(c, l, il == 2);  // one Q8_0 expert layer, as the artifact has
      m->layers_.push_back(l);
    }
    DeviceLayer& mtp = m->mtp_;
    mtp.heads = all;
    mtp.hc_attn = b.Mixer(c, true, true);
    mtp.hc_ffn = b.Mixer(c, true, true);
    b.Attention(c, mtp);
    b.Ffn(c, mtp, true);
    mtp.nextn_enorm = b.F32(1, c.hidden_size, 1.0F, 0.1F);
    mtp.nextn_hnorm = b.F32(1, c.HcDim(), 1.0F, 0.1F);
    mtp.nextn_fc_embedding = b.Q8(c.hidden_size, c.hidden_size);
    mtp.nextn_fc_hidden = b.Q8(c.hidden_size, c.hidden_size);
    mtp.nextn_head = b.Mixer(c, false, false);
    m->has_mtp_ = true;
    if (hipDeviceSynchronize() != hipSuccess)
      throw std::runtime_error("synthetic model upload failed");
    return m;
  }
};

// Test-only access: production has no switch for disabling graphs or overlap.
struct ExecutorTestAccess {
  static void EagerNext(Session& session) { session.warmed_.clear(); }
  static std::size_t Graphs(const Session& session) {
    return session.graphs_.size();
  }
  static bool Capturing(const Executor& exec) { return exec.capturing_; }
  /// Forces a decode layout; returns the one Create calibrated.
  static bool SetDecodeOverlap(const Executor& exec, bool overlap) {
    return std::exchange(const_cast<Executor&>(exec).decode_overlap_, overlap);
  }
  static void RequireIdle(const Executor& exec) {
    for (const auto stream : {exec.stream_, exec.side_stream_}) {
      hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
      if (hipStreamIsCapturing(stream, &status) != hipSuccess ||
          status != hipStreamCaptureStatusNone)
        throw std::runtime_error("failed pass left a HIP capture active");
    }
    if (exec.capturing_ || exec.side_pending_)
      throw std::runtime_error("failed pass left capture or side work pending");
  }
  static bool FusesDownInput(const Executor& exec) {
    const auto& layers = exec.model_->layers();
    return std::all_of(layers.begin(), layers.end(), [&](const auto& layer) {
      return exec.FusedDownInput(layer);
    });
  }
  static bool HasPendingPle(const Executor& exec) { return exec.ple_pending_; }
  /// Without default stages a decode batch takes per-session attention.
  static bool SetDefaultStages(const Executor& exec, bool on) {
    return std::exchange(const_cast<Executor&>(exec).default_stages_, on);
  }
  static std::uint64_t AttentionBatches(const Executor& exec) {
    return exec.attention_batches_;
  }
  static void PoisonShared(const Executor& exec, std::uint32_t rows) {
    if (hipMemsetAsync(exec.s_.shexp_out, 0xff,
                       std::size_t{rows} * exec.config().hidden_size * 4,
                       exec.stream_) != hipSuccess)
      throw std::runtime_error("shared-expert poison failed");
  }
  static bool MayReadCopies(const Executor& exec, const Session& session) {
    return exec.MayReadCopies(session);
  }
  /// A copy read without its screened head, which needs a real head's sketch.
  static bool ReadAndKeep(const Executor& exec, Session& session,
                          std::span<const std::int32_t> chain,
                          std::uint32_t keep, std::string* error) {
    if (!exec.ReserveCopyRead(session) ||
        !exec.StartCopyRead(session, chain, error))
      return false;
    exec.reading_copies_ = true;
    const HiddenSink none = [](const HiddenRows&, std::string*) {
      return true;
    };
    const bool ok = exec.Forward(session, chain, 0, nullptr,
                                 Executor::ForwardMode::kPrefill, error, {}, {},
                                 nullptr, &none);
    exec.reading_copies_ = false;
    if (!ok)
      return false;
    // The head input of the last kept row has to become the session's row 0.
    constexpr std::uint64_t kPass = 1;
    session.read_pass_ = kPass;
    std::vector<std::uint8_t> input(exec.ScreenInputBytes(1)), kept(input);
    for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = static_cast<std::uint8_t>(i * 31 + keep);
    auto* row = const_cast<void*>(exec.ReadInput(session, kPass, keep - 1));
    if (row == nullptr ||
        hipMemcpy(row, input.data(), input.size(), hipMemcpyHostToDevice) !=
            hipSuccess ||
        !exec.KeepCopies(session, keep, error) ||
        hipMemcpy(kept.data(), session.screen_inputs_, kept.size(),
                  hipMemcpyDeviceToHost) != hipSuccess)
      return false;
    if (kept != input || exec.ReadInput(session, kPass, 0) != nullptr) {
      *error = "the last kept row's head input was not handed over";
      return false;
    }
    return true;
  }
  /// Every recurrent layer's state and history, then the PLE history.
  static std::vector<float> Recurrent(const Executor& exec,
                                      const Session& session) {
    const auto& c = exec.config();
    const std::size_t state =
        std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
    const std::size_t conv =
        std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
    std::vector<float> out;
    const auto add = [&](const float* device, std::size_t floats) {
      const auto at = out.size();
      out.resize(at + floats);
      if (hipDeviceSynchronize() != hipSuccess ||
          hipMemcpy(out.data() + at, device, floats * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess)
        throw std::runtime_error("recurrent state download failed");
    };
    for (const auto& l : session.linear_)
      if (l.state != nullptr) {
        add(l.state, state);
        add(l.conv_state, conv);
      }
    if (session.ple_history_ != nullptr)
      add(session.ple_history_, std::size_t{c.PleConvHistory()} * c.HcDim());
    return out;
  }
  static std::uint32_t Blocks(const Session& session) {
    return session.blocks_;
  }
  /// RecurrenceInParts must not depend on where a long pass is cut: every
  /// split gives the output rows, final state and checkpoints of one part.
  /// Forward cuts only passes of complete known models, so this calls it
  /// directly, on random activations and a random starting state.
  static void CheckRecurrenceParts(const Executor& exec) {
    constexpr std::uint32_t kTokens = 1995;
    const auto& c = exec.config();
    const auto& l = exec.model_->layers().front();
    std::string error;
    auto session =
        exec.CreateSession(core::SessionMode::kAutoregressive, 128, &error);
    if (!session)
      throw std::runtime_error("recurrence parts session: " + error);
    auto& s = session->linear_.front();
    const std::size_t state_values =
        std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
    const std::size_t history_values =
        std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
    const std::size_t output_values = std::size_t{kTokens} * c.hidden_size;
    const auto check = [](hipError_t status) {
      if (status != hipSuccess)
        throw std::runtime_error("recurrence parts buffers");
    };
    const auto buffer = [&](std::size_t values) {
      void* data = nullptr;
      check(hipMalloc(&data, values * sizeof(float)));
      return std::unique_ptr<float, decltype(&hipFree)>(
          static_cast<float*>(data), &hipFree);
    };
    std::uint32_t seed = 0x2586;
    const auto uniform = [&] {
      seed = seed * 1664525U + 1013904223U;
      return static_cast<float>(seed >> 8) / 8388608.0F - 1.0F;
    };
    const auto random = [&](std::size_t values, float scale) {
      std::vector<float> v(values);
      for (float& x : v)
        x = scale * uniform();
      return v;
    };
    const auto upload = [&](void* to, const auto& from) {
      check(hipMemcpy(to, from.data(), from.size() * sizeof(from[0]),
                      hipMemcpyHostToDevice));
    };

    const std::size_t x_stride = exec.HalfStride(l.ssm_in.cols) != 0
                                     ? exec.HalfStride(l.ssm_in.cols)
                                     : l.ssm_in.cols;
    std::vector<_Float16> x(kTokens * x_stride);
    for (auto& v : x)
      v = static_cast<_Float16>(uniform());
    upload(exec.s_.x_half, x);
    upload(exec.s_.alpha_beta,
           random(std::size_t{kTokens} * 2 * c.ssm_num_v_heads, 1.0F));
    const auto state = random(state_values, 0.1F);
    const auto history = random(history_values, 1.0F);
    const auto half_stride = static_cast<std::uint32_t>(
        DenseF16PaddedStride(kTokens, l.ssm_out.rows, l.ssm_out.cols));

    // Checkpoints inside, at the end and at the first token of a part.
    constexpr std::array<std::uint32_t, 4> kEnds{100, 640, 897, kTokens - 1};
    static_assert(kEnds.size() <= kMaxPassCheckpoints);
    const auto output = buffer(output_values);
    const auto states = buffer(kEnds.size() * state_values);
    const auto histories = buffer(kEnds.size() * history_values);
    GdnCheckpoint checkpoint;
    for (const std::uint32_t end : kEnds) {
      const auto i = checkpoint.count++;
      checkpoint.state[i] = states.get() + i * state_values;
      checkpoint.history[i] = histories.get() + i * history_values;
      checkpoint.tokens[i] = end;
    }
    const auto run = [&](std::uint32_t part) {
      upload(s.state, state);
      upload(s.conv_state, history);
      if (!exec.RecurrenceInParts(l, s, output.get(), kTokens, part,
                                  reinterpret_cast<__half*>(exec.s_.gdn_out),
                                  half_stride, checkpoint, &error))
        throw std::runtime_error("recurrence parts: " + error);
      check(hipStreamSynchronize(exec.stream_));
      std::vector<float> result;
      for (const auto& [data, values] :
           {std::pair{output.get(), output_values},
            std::pair{s.state, state_values},
            std::pair{s.conv_state, history_values},
            std::pair{states.get(), kEnds.size() * state_values},
            std::pair{histories.get(), kEnds.size() * history_values}}) {
        const auto at = result.size();
        result.resize(at + values);
        check(hipMemcpy(result.data() + at, data, values * sizeof(float),
                        hipMemcpyDeviceToHost));
      }
      return result;
    };
    const auto whole = run(kTokens);
    if (!std::all_of(whole.begin(), whole.end(),
                     [](float v) { return std::isfinite(v); }))
      throw std::runtime_error("recurrence parts: not finite");
    // Two parts as Forward cuts them, then two uneven ones and three.
    for (const std::uint32_t part : {kTokens / 256 * 128, 768U, 640U}) {
      const auto parts = run(part);
      if (std::memcmp(whole.data(), parts.data(),
                      whole.size() * sizeof(float)) != 0)
        throw std::runtime_error("recurrence in parts of " +
                                 std::to_string(part) +
                                 " tokens differs from one part");
    }
  }
  static void CheckPartialRoutes(const Executor& exec) {
    constexpr std::uint32_t rows = 128;
    const std::size_t count = std::size_t{rows} * exec.config().hidden_size;
    std::vector<float> input(count, 0.0625F);
    input.back() = std::numeric_limits<float>::quiet_NaN();
    if (hipMemcpy(exec.s_.mixed, input.data(), count * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess)
      throw std::runtime_error("partial route fixture upload");
    exec.DropReadyQ8();
    exec.q8t_src_ = nullptr;
    exec.half_src_ = nullptr;
    std::string error;
    const bool ok = exec.Moe(exec.model_->layers().front(), exec.s_.mixed,
                             exec.s_.block_out, rows, &error);
    if (hipStreamSynchronize(exec.stream_) != hipSuccess)
      throw std::runtime_error("partial route fixture synchronization");
    if (ok || error.find("non-finite router logits") == std::string::npos)
      throw std::runtime_error("partial expert routing was not rejected: " +
                               error);
    RequireIdle(exec);
  }
  static void CheckMoeCapture(const Executor& exec, std::uint32_t rows,
                              bool throw_in_capture = false) {
    std::string error;
    auto session =
        exec.CreateSession(core::SessionMode::kAutoregressive, 128, &error);
    if (!session)
      throw std::runtime_error(error);
    const std::size_t count = std::size_t{rows} * exec.config().hidden_size;
    std::vector<float> input(count);
    for (std::size_t i = 0; i < count; ++i)
      input[i] = 0.1F * std::sin(static_cast<float>(i) * 0.13F);
    if (hipMemcpy(exec.s_.mixed, input.data(), count * 4,
                  hipMemcpyHostToDevice) != hipSuccess)
      throw std::runtime_error("MoE input upload failed");
    bool checked = false;
    const auto body = [&] {
      exec.DropReadyQ8();
      exec.q8t_src_ = nullptr;
      exec.half_src_ = nullptr;
      if (!exec.Moe(exec.model_->layers().front(), exec.s_.mixed,
                    exec.s_.block_out, rows, &error))
        throw std::runtime_error(error);
      if (exec.capturing_) {
        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(exec.side_stream_, &status) != hipSuccess ||
            status != (rows <= 8 && exec.decode_overlap_
                           ? hipStreamCaptureStatusActive
                           : hipStreamCaptureStatusNone))
          throw std::runtime_error("unexpected MoE overlap shape");
        checked = true;
        if (throw_in_capture)
          throw std::runtime_error("injected capture failure");
      }
      return true;
    };
    const auto read = [&](std::vector<float>& out) {
      if (hipStreamSynchronize(exec.stream_) != hipSuccess ||
          hipMemcpy(out.data(), exec.s_.block_out, count * 4,
                    hipMemcpyDeviceToHost) != hipSuccess)
        throw std::runtime_error("MoE output download failed");
    };
    // The first pass warms the shape eagerly; the second captures and
    // launches; the third replays. Comparing the eager and replayed block
    // output catches a graph that dropped the shared expert, which poisoning
    // its scratch makes visible.
    constexpr std::uint64_t key = std::uint64_t{1} << 63;
    std::vector<float> expected(count), actual(count);
    if (!exec.Run(*session, key, true, body, &error, false))
      throw std::runtime_error(error);
    read(expected);
    const auto main = exec.stream_;
    bool threw = false;
    try {
      if (!exec.Run(*session, key, true, body, &error, false))
        throw std::runtime_error(error);
    } catch (const std::runtime_error& e) {
      if (!throw_in_capture ||
          std::string_view(e.what()) != "injected capture failure")
        throw;
      threw = true;
    }
    if (!checked || threw != throw_in_capture || exec.stream_ != main)
      throw std::runtime_error("capture failure was not exercised or restored");
    RequireIdle(exec);
    if (throw_in_capture) {
      throw_in_capture = false;
      if (Graphs(*session) != 0 ||
          !exec.Run(*session, key, true, body, &error, false))
        throw std::runtime_error("capture did not recover after exception");
    }
    if (Graphs(*session) != 1)
      throw std::runtime_error("MoE capture did not install a usable graph");
    PoisonShared(exec, rows);
    if (!exec.Run(*session, key, true, body, &error, false))
      throw std::runtime_error(error);
    read(actual);
    if (std::memcmp(expected.data(), actual.data(), count * 4) != 0)
      throw std::runtime_error("MoE graph replay changed the block output");
    RequireIdle(exec);
  }
};

}  // namespace gufo::models::qwen4exp::rocm

namespace {

namespace qfn = gufo::models::qwen4exp;
namespace rocm = qfn::rocm;
using rocm::Executor;
using rocm::Session;

qfn::Config SyntheticConfig() {
  qfn::Config c;
  c.num_layers = 4;  // three DeltaNet layers, then attention
  c.num_layers_all = 5;
  c.nextn_layers = 1;
  c.hidden_size = 2560;
  c.vocab_size = 8192;
  c.context_length = 4096;
  c.rms_eps = 1e-6F;
  c.hc_count = 4;
  c.hc_low_rank = 320;
  c.full_attention_interval = 4;
  c.num_heads = 24;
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
  c.ssm_num_v_heads = 48;
  c.ssm_inner_size = 6144;
  c.num_experts = 16;
  c.num_experts_used = 10;
  c.expert_ff = 640;
  c.shared_expert_ff = 640;
  c.ple_layer = 1;  // after layer 0: graphs split into prefix and suffix
  c.ple_ngram_size = 3;
  c.ple_heads_per_ngram = 8;
  c.ple_heads = 16;
  c.ple_head_dim = 160;
  c.ple_conv_kernel = 4;
  c.ple_eos_token = 8191;
  c.ple_multipliers = {1000003ULL, 998244353ULL, 1000000007ULL};
  for (std::uint32_t h = 0; h < c.ple_heads; ++h) {
    c.ple_head_offsets[h] = h * 1024;
    c.ple_head_vocab[h] = 1021;
  }
  c.ple_rows = 16 * 1024;
  return c;
}

[[noreturn]] void Throw(const std::string& what, const std::string& error) {
  throw std::runtime_error(what + ": " + error);
}

std::int32_t Argmax(std::span<const float> row) {
  return static_cast<std::int32_t>(std::max_element(row.begin(), row.end()) -
                                   row.begin());
}

void RequireExact(std::span<const float> expected,
                  std::span<const float> actual, const std::string& what) {
  const auto finite = [](float v) { return std::isfinite(v); };
  if (expected.size() != actual.size() ||
      !std::all_of(expected.begin(), expected.end(), finite) ||
      !std::all_of(actual.begin(), actual.end(), finite) ||
      std::memcmp(expected.data(), actual.data(), expected.size_bytes()) != 0)
    throw std::runtime_error(what);
}

// Each width warms, captures and replays twice with different token histories.
// Poisoning the shared output prevents an earlier eager/reference pass from
// concealing a graph that omits the shared expert. The oracle is forced eager
// without adding a production dispatch switch.
void DecodeGraphChecks(const Executor& exec) {
  using Access = rocm::ExecutorTestAccess;
  const auto& c = exec.config();
  std::string error;
  // Both decode layouts must replay exactly, whichever one Create picked.
  const bool calibrated = Access::SetDecodeOverlap(exec, false);
  std::cout << "calibrated decode overlap=" << calibrated << '\n';
  for (const bool overlap : {false, true}) {
    Access::SetDecodeOverlap(exec, overlap);
    for (const auto prompt_size : {4U, c.indexer_top_k + 8}) {
      for (std::uint32_t width = 1; width <= 8; ++width) {
        auto eager = exec.CreateSession(gufo::core::SessionMode::kSpeculative,
                                        128, &error);
        auto replay = exec.CreateSession(gufo::core::SessionMode::kSpeculative,
                                         128, &error);
        if (!eager || !replay)
          Throw("graph sessions", error);
        std::vector<std::int32_t> prompt(prompt_size);
        for (std::uint32_t i = 0; i < prompt_size; ++i)
          prompt[i] = static_cast<std::int32_t>((i * 17 + 3) % c.vocab_size);
        for (auto* session : {eager.get(), replay.get()}) {
          if (!exec.Forward(*session, prompt, 0, nullptr,
                            Executor::ForwardMode::kPrefill, &error))
            Throw("graph prefill", error);
        }
        std::size_t graphs = 0;
        for (std::uint32_t pass = 0; pass < 4; ++pass) {
          std::vector<std::int32_t> tokens(width);
          for (std::uint32_t i = 0; i < width; ++i)
            tokens[i] = static_cast<std::int32_t>(
                (pass * 53 + i * 23 + prompt_size) % c.vocab_size);
          std::vector<float> expected(std::size_t{width} * c.vocab_size);
          std::vector<float> actual(expected.size());
          const auto mode = width == 1 ? Executor::ForwardMode::kDecode
                                       : Executor::ForwardMode::kVerify;
          Access::EagerNext(*eager);
          if (!exec.Forward(*eager, tokens, width, expected.data(), mode,
                            &error))
            Throw("eager graph oracle", error);
          Access::PoisonShared(exec, width);
          if (!exec.Forward(*replay, tokens, width, actual.data(), mode,
                            &error))
            Throw("graph candidate", error);
          RequireExact(
              expected, actual,
              "eager/replay logits differ: width=" + std::to_string(width) +
                  " pass=" + std::to_string(pass));
          const auto count = Access::Graphs(*replay);
          if ((pass == 0 && count != 0) || (pass == 1 && count == 0) ||
              (pass > 1 && count != graphs))
            throw std::runtime_error("fixture did not warm/capture/replay");
          graphs = count;
        }
        std::cout << "decode graph width=" << width
                  << " sparse=" << (prompt_size > c.indexer_top_k)
                  << " overlap=" << overlap << " eager/replay logits exact\n";
      }
    }
    for (const auto rows : {1U, 8U, 9U, 32U})
      Access::CheckMoeCapture(exec, rows);
    Access::CheckMoeCapture(exec, 1, true);
  }

  // Cancel the suffix capture after at least one layer has recorded MoE side
  // work (the overlapped layout is still forced). Prefix capture and
  // eager-before-capture execution stay enabled.
  auto failed =
      exec.CreateSession(gufo::core::SessionMode::kAutoregressive, 128, &error);
  auto peer =
      exec.CreateSession(gufo::core::SessionMode::kAutoregressive, 128, &error);
  if (!failed || !peer)
    Throw("capture cancellation sessions", error);
  const std::array<std::int32_t, 4> prompt{3, 7, 11, 19};
  std::vector<float> expected(c.vocab_size), actual(c.vocab_size);
  const std::int32_t token = 23;
  if (!exec.Forward(*failed, prompt, 0, nullptr,
                    Executor::ForwardMode::kPrefill, &error) ||
      !exec.Forward(*failed, std::span(&token, 1), 1, actual.data(),
                    Executor::ForwardMode::kDecode, &error))
    Throw("capture cancellation warmup", error);
  unsigned captured_checks = 0;
  failed->SetCancellationCheck(
      [&] { return Access::Capturing(exec) && ++captured_checks == 3; });
  if (exec.Forward(*failed, std::span(&token, 1), 1, actual.data(),
                   Executor::ForwardMode::kDecode, &error) ||
      captured_checks != 3)
    throw std::runtime_error("fixture did not cancel during capture");
  Access::RequireIdle(exec);
  failed->SetCancellationCheck({});
  failed->Reset();
  for (auto* session : {peer.get(), failed.get()}) {
    if (!exec.Forward(*session, prompt, 0, nullptr,
                      Executor::ForwardMode::kPrefill, &error))
      Throw("post-cancellation prefill", error);
  }
  if (!exec.Forward(*peer, std::span(&token, 1), 1, expected.data(),
                    Executor::ForwardMode::kDecode, &error) ||
      !exec.Forward(*failed, std::span(&token, 1), 1, actual.data(),
                    Executor::ForwardMode::kDecode, &error))
    Throw("post-cancellation decode", error);
  RequireExact(expected, actual, "cancelled capture changed reused executor");
  Access::RequireIdle(exec);
  Access::SetDecodeOverlap(exec, calibrated);
  std::cout << "capture exception/cancellation recovery exact\n";
}

/// A prompt pass over copied tokens that is cut back (ReadCopies, KeepCopies)
/// must leave the session where a prompt pass over the kept tokens alone does.
int CopyReadChecks(const Executor& exec) {
  using Access = rocm::ExecutorTestAccess;
  const auto vocab = exec.config().vocab_size;
  std::string error;
  int failures = 0;
  {
    // Another session must not read copies between two layers of a prompt.
    const auto session = [&] {
      auto made = exec.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     2304, &error);
      if (!made)
        Throw("copy read session", error);
      return made;
    };
    auto prompt = session();
    auto other = session();
    int between = 0;
    int refused = 0;
    exec.SetLayerHook(exec.LayerHookBoundaries(exec.config().num_layers), [&] {
      ++between;
      refused += !Access::MayReadCopies(exec, *other);
    });
    const std::vector<std::int32_t> tokens(64, 11);
    if (!exec.Forward(*prompt, tokens, 0, nullptr,
                      Executor::ForwardMode::kPrefill, &error))
      Throw("prompt with a layer hook", error);
    exec.SetLayerHook({}, {});
    const bool ok = between > 0 && refused == between &&
                    Access::MayReadCopies(exec, *other);
    std::cout << "copy reads refused between layers: " << refused << " of "
              << between << (ok ? "" : "  FAILED") << '\n';
    failures += !ok;
  }
  for (const std::uint32_t prompt : {5U, 300U, 1100U}) {
    const auto prefill = [&] {
      auto session = exec.CreateSession(
          gufo::core::SessionMode::kAutoregressive, 2304, &error);
      if (!session)
        Throw("copy read session", error);
      std::vector<std::int32_t> tokens(prompt);
      for (std::uint32_t t = 0; t < prompt; ++t)
        tokens[t] =
            static_cast<std::int32_t>((t * 2246822519U + 29U) % (vocab - 2));
      if (!exec.Forward(*session, tokens, 0, nullptr,
                        Executor::ForwardMode::kPrefill, &error))
        Throw("copy read prefill", error);
      return session;
    };
    for (const std::uint32_t n : {33U, 200U, 512U}) {
      std::vector<std::int32_t> chain(n);
      for (std::uint32_t t = 0; t < n; ++t)
        chain[t] =
            static_cast<std::int32_t>((t * 40503U + prompt) % (vocab - 2));
      for (const std::uint32_t keep :
           {1U, 2U, 7U, 8U, 9U, 31U, 32U, 130U, 199U, 333U, n - 1, n}) {
        if (keep > n)
          continue;
        auto read = prefill();
        if (!Access::ReadAndKeep(exec, *read, chain, keep, &error))
          Throw("copy read", error);
        auto again = prefill();
        if (!exec.Forward(*again, std::span(chain).first(keep), 0, nullptr,
                          Executor::ForwardMode::kPrefill, &error))
          Throw("kept tokens", error);
        const auto a = Access::Recurrent(exec, *read);
        const auto b = Access::Recurrent(exec, *again);
        double apart = 0, size = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
          apart += (a[i] - b[i]) * static_cast<double>(a[i] - b[i]);
          size += b[i] * static_cast<double>(b[i]);
        }
        const double state = std::sqrt(apart / size);
        double logits = 0;
        for (const std::int32_t token : {11, 12, 13}) {
          std::vector<float> x(vocab), y(vocab);
          if (!exec.Forward(*read, std::span(&token, 1), 1, x.data(),
                            Executor::ForwardMode::kDecode, &error) ||
              !exec.Forward(*again, std::span(&token, 1), 1, y.data(),
                            Executor::ForwardMode::kDecode, &error))
            Throw("step after a copy read", error);
          for (std::size_t i = 0; i < vocab; ++i)
            logits = std::max<double>(logits, std::abs(x[i] - y[i]));
        }
        const bool ok = read->position() == again->position() &&
                        Access::Blocks(*read) == Access::Blocks(*again) &&
                        state == 0 && logits == 0;
        std::cout << "copy read prompt=" << prompt << " rows=" << n
                  << " keep=" << keep << ": state " << state << ", logits "
                  << logits << (ok ? "" : "  FAILED") << '\n';
        failures += !ok;
      }
    }
  }
  return failures == 0 ? 0 : 1;
}

/// A wide copy verification (ForwardWide) must give every row the logits of
/// consecutive verification passes of at most eight rows, and a rollback to
/// any kept prefix must continue exactly as those passes cut back at the
/// same token. Chains cross segment boundaries, end mid-segment and, from
/// the longer prompt, cross the sparse attention budget.
int WideChecks(const Executor& exec) {
  const auto vocab = exec.config().vocab_size;
  std::string error;
  int failures = 0;
  const auto prefill = [&](std::uint32_t length) {
    auto session =
        exec.CreateSession(gufo::core::SessionMode::kSpeculative, 2304, &error);
    if (!session)
      Throw("wide session", error);
    std::vector<std::int32_t> prompt(length);
    for (std::uint32_t t = 0; t < length; ++t)
      prompt[t] =
          static_cast<std::int32_t>((t * 2246822519U + 29U) % (vocab - 2));
    std::vector<float> logits(vocab);
    if (!exec.Forward(*session, prompt, 1, logits.data(),
                      Executor::ForwardMode::kPrefill, &error))
      Throw("wide prefill", error);
    return session;
  };
  // Three decode steps after the kept prefix, greedy from its last row.
  const auto continue_from = [&](Session& session, std::int32_t token) {
    std::vector<float> out;
    std::vector<float> logits(vocab);
    for (int step = 0; step < 3; ++step) {
      if (!exec.Forward(session, std::span<const std::int32_t>(&token, 1), 1,
                        logits.data(), Executor::ForwardMode::kDecode, &error))
        Throw("wide continuation", error);
      out.insert(out.end(), logits.begin(), logits.end());
      token = Argmax(logits);
    }
    return out;
  };
  for (const std::uint32_t prompt : {300U, 2030U}) {
    for (const std::uint32_t n : {64U, 20U, 9U}) {
      std::vector<std::int32_t> chain(n);
      for (std::uint32_t t = 0; t < n; ++t)
        chain[t] =
            static_cast<std::int32_t>((t * 40503U + prompt) % (vocab - 2));
      for (const std::uint32_t keep :
           {n, 1U, 7U, 8U, 9U, 16U, 17U, 40U, 56U, 57U, n - 1}) {
        if (keep == 0 || keep > n)
          continue;
        auto wide = prefill(prompt);
        std::vector<float> wide_rows(std::size_t{n} * vocab);
        if (!exec.ForwardWide(*wide, chain, &error) ||
            !exec.SelectBatchLogits(0, n, wide_rows.data(), &error))
          Throw("wide verification", error);
        if (keep < n && !exec.Rollback(*wide, keep, &error))
          Throw("wide rollback", error);
        // Consecutive passes of at most eight rows, the one holding the
        // last kept token cut back to it.
        auto reference = prefill(prompt);
        std::vector<float> rows;
        for (std::uint32_t first = 0; first < keep; first += 8) {
          const auto count = std::min(8U, n - first);
          std::vector<float> logits(std::size_t{count} * vocab);
          if (!exec.Forward(
                  *reference,
                  std::span<const std::int32_t>(chain).subspan(first, count),
                  count, logits.data(), Executor::ForwardMode::kVerify,
                  &error) ||
              !exec.Rollback(*reference, std::min(count, keep - first), &error))
            Throw("reference verification", error);
          rows.insert(rows.end(), logits.begin(), logits.end());
        }
        const bool same_rows =
            std::memcmp(
                rows.data(), wide_rows.data(),
                std::min(rows.size(), wide_rows.size()) * sizeof(float)) == 0;
        const auto next = Argmax(std::span<const float>(wide_rows).subspan(
            std::size_t{keep - 1} * vocab, vocab));
        const bool same_state =
            wide->position() == reference->position() &&
            continue_from(*wide, next) == continue_from(*reference, next);
        std::cout << "wide prompt=" << prompt << " rows=" << n
                  << " keep=" << keep << ": logits "
                  << (same_rows ? "exact" : "DIFFER") << ", continuation "
                  << (same_state ? "exact" : "DIFFERS") << '\n';
        failures += !same_rows + !same_state;
      }
    }
  }
  return failures == 0 ? 0 : 1;
}

/// A sampled wide verification must draw from the distributions of the complete
/// rows wherever the reasoning budget ends: its compact candidates, and the
/// rows it leaves empty once the end of reasoning is forced. Neither may move
/// the selected rows, which later reads start from.
void WideBudgetChecks(const Executor& exec) {
  const auto vocab = exec.config().vocab_size;
  std::string error;
  for (const std::uint32_t n : {9U, 16U, 32U}) {
    std::vector<std::int32_t> chain(n);
    for (std::uint32_t t = 0; t < n; ++t)
      chain[t] = static_cast<std::int32_t>((t * 40503U + 7) % (vocab - 2));
    auto session =
        exec.CreateSession(gufo::core::SessionMode::kSpeculative, 256, &error);
    if (!session)
      Throw("wide budget session", error);
    std::vector<float> first(vocab);
    const std::array<std::int32_t, 4> prompt{3, 7, 11, 19};
    std::vector<float> rows(std::size_t{n} * vocab);
    if (!exec.Forward(*session, prompt, 1, first.data(),
                      Executor::ForwardMode::kPrefill, &error) ||
        !exec.ForwardWide(*session, chain, &error) ||
        !exec.SelectBatchLogits(0, n, rows.data(), &error))
      Throw("wide budget verification", error);
    const auto drafts = std::span<const std::int32_t>(chain).subspan(1);
    std::size_t empty_rows = 0;
    for (std::uint32_t tokens = 1; tokens <= n; ++tokens) {
      auto budget = std::make_shared<gufo::sampling::ReasoningBudget>();
      budget->tokens = tokens;
      budget->forced = {5, 6, 9};
      gufo::sampling::SamplerState sampler({.temperature = 0.8F,
                                            .top_k = 20,
                                            .top_p = 0.95F,
                                            .presence_penalty = 0.5F,
                                            .reasoning_budget = budget});
      const auto what =
          " rows=" + std::to_string(n) + " budget=" + std::to_string(tokens);
      std::vector<std::span<const gufo::sampling::LogitCandidate>> candidates(
          n - 1);
      if (!exec.SampledMtpCandidates(candidates, sampler, drafts, &error))
        Throw("wide candidates" + what, error);
      std::vector<float> row(vocab);
      for (std::uint32_t i = 0; i + 1 < n; ++i) {
        const auto complete =
            std::span<const float>(rows).subspan(std::size_t{i} * vocab, vocab);
        if (!exec.ReadVerificationRows(i, row, &error))
          Throw("wide row" + what, error);
        RequireExact(complete, row, "wide verification moved its rows" + what);
        if (candidates[i].empty()) {
          ++empty_rows;
        } else {
          const auto expected = sampler.Distribution(complete);
          const auto actual = sampler.TryDistributionFromCandidates(
              candidates[i], gufo::models::qwen4exp::kMtpCandidates);
          const auto same = [](const auto& a, const auto& b) {
            return a.token == b.token && a.value == b.value;
          };
          if (!actual ||
              !std::ranges::equal(expected.entries(), actual->entries(), same))
            throw std::runtime_error("wide candidates differ" + what +
                                     " row=" + std::to_string(i));
        }
        sampler.Accept(static_cast<gufo::sampling::TokenId>(drafts[i]));
      }
    }
    if (empty_rows == 0)
      throw std::runtime_error("no budget ended at a piece boundary");
  }
}

/// A wide verification cancelled between two layers must fail, as a cancelled
/// narrow pass does: the caller would otherwise verify its chain against an
/// earlier pass's rows and keep the half-written state.
void WideCancellationChecks(const Executor& exec) {
  const auto vocab = exec.config().vocab_size;
  std::string error;
  for (const std::uint32_t n : {9U, 16U, 32U}) {
    std::vector<std::int32_t> chain(n);
    for (std::uint32_t t = 0; t < n; ++t)
      chain[t] = static_cast<std::int32_t>((t * 40503U + 7) % (vocab - 2));
    // Polls of a whole pass, then a cancellation at a middle one, the first
    // and the last of them.
    unsigned whole = 0;
    for (const unsigned part : {0U, 2U, 1U, 4U}) {
      auto session = exec.CreateSession(gufo::core::SessionMode::kSpeculative,
                                        256, &error);
      if (!session)
        Throw("wide cancellation session", error);
      std::vector<float> logits(vocab);
      const std::array<std::int32_t, 4> prompt{3, 7, 11, 19};
      if (!exec.Forward(*session, prompt, 1, logits.data(),
                        Executor::ForwardMode::kPrefill, &error))
        Throw("wide cancellation prefill", error);
      const unsigned at = part == 1 ? 1 : std::max(1U, whole * part / 4);
      unsigned polls = 0;
      session->SetCancellationCheck([&] { return ++polls == at && part != 0; });
      error.clear();
      const bool ok = exec.ForwardWide(*session, chain, &error);
      if (part == 0) {
        if (!ok || polls < 4)
          Throw("an uncancelled wide pass failed", error);
        whole = polls;
      } else if (ok || polls < at) {
        throw std::runtime_error(
            "a cancelled wide pass of " + std::to_string(n) +
            " rows was reported as complete (poll " + std::to_string(at) +
            " of " + std::to_string(whole) + ")");
      }
    }
    std::cout << "wide rows=" << n << ": cancelled passes fail (" << whole
              << " polls)\n";
  }
}

/// A decode batch whose sessions are all past the sparse budget, or all
/// before it, runs their attention in one launch per kernel. Every session's
/// logits, and the state later passes read (K/V, indexer ring and pooled
/// blocks), must equal the per-session launches.
int BatchAttentionChecks(const Executor& exec) {
  using Access = rocm::ExecutorTestAccess;
  const auto vocab = exec.config().vocab_size;
  std::string error;
  struct Case {
    std::vector<std::uint32_t> prompts;
    std::vector<std::vector<std::uint32_t>> passes;  // rows per session
  };
  // Three sessions of 12 rows (the wide shared projections), two of 16, two
  // of 3 rows, then single rows across pooled blocks; four sessions before
  // the budget (dense sweeps, the last pass reaching it exactly); one session
  // short of the budget beside one past it sends the batch to the
  // per-session route.
  const std::vector<Case> cases{
      {{2041, 2044, 2047}, {{8, 6, 2}, {1, 3, 8}, {1, 1, 1}, {4, 4, 4}}},
      {{2045, 2046}, {{8, 8}, {8, 8}, {2, 1}}},
      {{37, 300, 1023, 2040}, {{1, 1, 1, 1}, {2, 3, 8, 1}, {1, 1, 1, 7}}},
      {std::vector<std::uint32_t>{2041, 2042, 2043, 2044, 2045, 2046, 2047,
                                  2041, 2042, 2043, 2044, 2045, 2046, 2047,
                                  2043, 2045},
       {std::vector<std::uint32_t>(16, 8),
        {1, 2, 3, 4, 5, 6, 7, 8, 8, 7, 6, 5, 4, 3, 2, 1},
        std::vector<std::uint32_t>(16, 1),
        std::vector<std::uint32_t>(16, 5)}},
      {{300, 2047}, {{4, 4}, {1, 1}}},
  };
  const auto run = [&](const Case& test, bool batched) {
    const bool restore = Access::SetDefaultStages(exec, batched);
    std::vector<std::unique_ptr<Session>> sessions;
    std::vector<float> logits(vocab);
    for (const auto length : test.prompts) {
      auto session = exec.CreateSession(
          gufo::core::SessionMode::kAutoregressive, 2304, &error);
      if (!session)
        Throw("batch attention session", error);
      std::vector<std::int32_t> prompt(length);
      for (std::uint32_t t = 0; t < length; ++t)
        prompt[t] =
            static_cast<std::int32_t>((t * 2654435761U + length) % (vocab - 2));
      if (!exec.Forward(*session, prompt, 1, logits.data(),
                        Executor::ForwardMode::kPrefill, &error))
        Throw("batch attention prefill", error);
      sessions.push_back(std::move(session));
    }
    std::vector<float> out;
    std::uint32_t step = 0;
    for (const auto& pass : test.passes) {
      std::vector<std::vector<std::int32_t>> tokens(pass.size());
      std::vector<Executor::BatchItem> items;
      std::uint32_t rows = 0;
      for (std::size_t i = 0; i < pass.size(); ++i) {
        for (std::uint32_t t = 0; t < pass[i]; ++t)
          tokens[i].push_back(
              static_cast<std::int32_t>((step++ * 40503U + 17U) % (vocab - 2)));
        items.push_back({sessions[i].get(), tokens[i], false});
        rows += pass[i];
      }
      if (!exec.ForwardBatch(items, &error))
        Throw("batch attention pass", error);
      // Logit rows download a session (at most eight rows) at a time.
      std::vector<float> pass_logits(std::size_t{rows} * vocab);
      for (std::uint32_t i = 0, offset = 0; i < pass.size(); ++i) {
        if (!exec.SelectBatchLogits(
                offset, pass[i],
                pass_logits.data() + std::size_t{offset} * vocab, &error))
          Throw("batch attention logits", error);
        offset += pass[i];
      }
      out.insert(out.end(), pass_logits.begin(), pass_logits.end());
    }
    Access::SetDefaultStages(exec, restore);
    return out;
  };
  int failures = 0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const auto before = Access::AttentionBatches(exec);
    const auto batched = run(cases[i], true);
    const bool took = Access::AttentionBatches(exec) != before;
    const auto reference = run(cases[i], false);
    const bool same = batched.size() == reference.size() &&
                      std::memcmp(batched.data(), reference.data(),
                                  batched.size() * sizeof(float)) == 0;
    // Only the case with a session short of the budget stays per session.
    const bool route = took == (i + 1 != cases.size());
    std::cout << "batched attention case " << i << ": logits "
              << (same ? "exact" : "DIFFER") << ", route "
              << (route ? "as expected" : "UNEXPECTED") << '\n';
    failures += !same + !route;
  }
  return failures == 0 ? 0 : 1;
}

/// Sixteen sessions in one batch against the same sessions in batches of eight,
/// four and one: every row's logits must be equal, below, across and above the
/// sparse budget.
int WideBatchChecks(const Executor& exec) {
  const auto vocab = exec.config().vocab_size;
  std::string error;
  const auto run = [&](std::size_t group, std::uint32_t base) {
    std::vector<std::unique_ptr<Session>> sessions;
    std::vector<float> logits(vocab), out;
    for (std::uint32_t s = 0; s < 16; ++s) {
      auto session = exec.CreateSession(
          gufo::core::SessionMode::kAutoregressive, 2304, &error);
      if (!session)
        Throw("wide batch session", error);
      std::vector<std::int32_t> prompt(base + s);
      for (std::uint32_t t = 0; t < prompt.size(); ++t)
        prompt[t] =
            static_cast<std::int32_t>((t * 2654435761U + s) % (vocab - 2));
      if (!exec.Forward(*session, prompt, 1, logits.data(),
                        Executor::ForwardMode::kPrefill, &error))
        Throw("wide batch prefill", error);
      sessions.push_back(std::move(session));
    }
    for (const std::uint32_t pass : {8U, 0U, 1U, 5U}) {
      std::vector<std::vector<std::int32_t>> tokens(16);
      for (std::uint32_t s = 0; s < 16; ++s)
        for (std::uint32_t t = 0; t < (pass ? pass : s % 8 + 1); ++t)
          tokens[s].push_back(static_cast<std::int32_t>(
              ((pass * 100 + s * 10 + t) * 40503U + 17U) % (vocab - 2)));
      for (std::size_t first = 0; first < 16; first += group) {
        std::vector<Executor::BatchItem> items;
        for (std::size_t s = first; s < first + group; ++s)
          items.push_back({sessions[s].get(), tokens[s], false});
        if (!exec.ForwardBatch(items, &error))
          Throw("wide batch pass", error);
        std::uint32_t offset = 0;
        for (std::size_t s = first; s < first + group; ++s) {
          const auto n = static_cast<std::uint32_t>(tokens[s].size());
          std::vector<float> rows(std::size_t{n} * vocab);
          if (!exec.SelectBatchLogits(offset, n, rows.data(), &error))
            Throw("wide batch logits", error);
          out.insert(out.end(), rows.begin(), rows.end());
          offset += n;
        }
      }
    }
    return out;
  };
  int failures = 0;
  for (const std::uint32_t base : {40U, 1000U, 2033U}) {
    const auto wide = run(16, base);
    for (const std::size_t group : {8U, 4U, 1U}) {
      const auto narrow = run(group, base);
      std::size_t differ = 0;
      for (std::size_t i = 0; i < wide.size(); ++i)
        differ += std::memcmp(&wide[i], &narrow[i], 4) != 0;
      std::cout << "prompts of " << base << "+: sixteen sessions vs batches of "
                << group << ": "
                << (differ ? "DIFFER " + std::to_string(differ) + "/" +
                                 std::to_string(wide.size())
                           : std::string("exact"))
                << std::endl;
      failures += differ != 0;
    }
  }
  return failures == 0 ? 0 : 1;
}

void InvalidRouterChecks(Executor& exec, const rocm::DeviceModel& model) {
  const auto& config = model.config();
  const auto& router = model.layers().front().router;
  const std::vector<std::int32_t> prompt(128, 7);
  const auto prefill = [&](std::string* error, std::span<float> logits) {
    auto session = exec.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      256, error);
    if (!session)
      Throw("router regression session", *error);
    const bool ok = exec.Forward(*session, prompt, 1, logits.data(),
                                 Executor::ForwardMode::kPrefill, error);
    if (rocm::ExecutorTestAccess::HasPendingPle(exec))
      throw std::runtime_error("prefill returned with an n-gram read pending");
    return ok;
  };
  std::string error;
  std::vector<float> expected(config.vocab_size);
  std::vector<float> actual(config.vocab_size);
  if (!prefill(&error, expected) || !prefill(&error, actual))
    Throw("finite router control", error);
  RequireExact(expected, actual, "finite router controls differ");

  // A single non-finite expert logit poisons the token's softmax.
  auto* weight = const_cast<void*>(router.data);
  std::uint16_t original = 0;
  const std::uint16_t nan = 0x7e00;
  if (hipMemcpy(&original, weight, sizeof(original), hipMemcpyDeviceToHost) !=
          hipSuccess ||
      hipMemcpy(weight, &nan, sizeof(nan), hipMemcpyHostToDevice) != hipSuccess)
    throw std::runtime_error("router fixture setup");
  error.clear();
  const bool succeeded = prefill(&error, actual);
  if (hipMemcpy(weight, &original, sizeof(original), hipMemcpyHostToDevice) !=
      hipSuccess)
    throw std::runtime_error("router fixture restore");
  if (succeeded || error.find("non-finite router logits") == std::string::npos)
    Throw("non-finite router was not diagnosed before expert GEMM", error);

  error.clear();
  if (!prefill(&error, actual))
    Throw("prefill after router failure", error);
  RequireExact(expected, actual, "routing failure changed subsequent logits");
}

// Regression for #1796 and #1818: upload a synthetic Qwen4-35B-A3B-geometry
// model through DeviceModel::Upload() whose ple_key/ple_value and routed
// ffn_gate_exps/ffn_up_exps/ffn_down_exps are Q6_K, verify that PLE weights
// re-encode to Q8_0 while routed experts stay Q6_K, and run decode (1),
// verify (4), batch (12), and wide prefill (1024) with finite logits.
void CheckQ6KUploadAndExecution() {
  qfn::Config c;
  c.num_layers = 1;
  c.num_layers_all = 1;
  c.nextn_layers = 0;
  c.hidden_size = 2048;
  c.vocab_size = 256;
  c.context_length = 2048;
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
  c.indexer_top_k = 64;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 32;
  c.ssm_inner_size = 4096;
  c.num_experts = 16;
  c.num_experts_used = 8;
  c.expert_ff = 512;
  c.shared_expert_ff = 512;
  c.ple_layer = 0;
  c.ple_ngram_size = 3;
  c.ple_heads_per_ngram = 8;
  c.ple_heads = 16;
  c.ple_head_dim = 128;
  c.ple_conv_kernel = 4;
  c.ple_eos_token = 255;
  c.ple_multipliers = {1000003ULL, 998244353ULL, 1000000007ULL};
  for (std::uint32_t h = 0; h < c.ple_heads; ++h) {
    c.ple_head_offsets[h] = h * 1024;
    c.ple_head_vocab[h] = 1021;
  }
  c.ple_rows = c.ple_heads * 1024;

  struct HostSource final : gufo::ext::qwen::qwen4exp::WeightSource {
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
    std::span<const gufo::core::GgufMappedRegion> Regions(bool) const override {
      return {};
    }
    std::string ModelName() const override { return "synthetic-q6k"; }
  };

  std::uint64_t rng_state = 0x6C6B1796ULL;
  auto next_u64 = [&] {
    std::uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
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
  std::vector<std::vector<std::uint8_t>> owned;
  auto make_ref = [&](gufo::core::GgmlType type, std::uint64_t rows,
                      std::uint64_t cols, std::uint64_t experts,
                      std::vector<std::uint8_t> bytes, std::string_view name) {
    owned.push_back(std::move(bytes));
    qfn::TensorRef ref;
    ref.data = owned.back().data();
    ref.type = type;
    ref.cols = cols;
    ref.rows = rows;
    ref.experts = experts;
    ref.shard = qfn::kHostShard;
    ref.name = name;
    return ref;
  };
  auto make_f32 = [&](std::uint64_t rows, std::uint64_t cols, float center,
                      float spread, std::string_view name) {
    std::vector<std::uint8_t> bytes(rows * cols * 4);
    for (std::size_t i = 0; i < rows * cols; ++i) {
      const float v = center + spread * uniform();
      std::memcpy(bytes.data() + 4 * i, &v, 4);
    }
    return make_ref(gufo::core::GgmlType::kF32, rows, cols, 1, std::move(bytes),
                    name);
  };
  auto make_q8 = [&](std::uint64_t rows, std::uint64_t cols,
                     std::string_view name) {
    const float spread = 1.0F / std::sqrt(static_cast<float>(cols));
    const std::size_t blocks = rows * (cols / 32);
    std::vector<std::uint8_t> bytes(blocks * 34);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 34;
      put_half(block, spread / 73.0F * (1.0F + 0.2F * uniform()));
      for (int j = 0; j < 32; ++j)
        block[2 + j] = static_cast<std::uint8_t>(
            static_cast<std::int8_t>((next_u64() % 127) - 63));
    }
    return make_ref(gufo::core::GgmlType::kQ8_0, rows, cols, 1,
                    std::move(bytes), name);
  };
  auto make_q6k = [&](std::uint64_t rows, std::uint64_t cols,
                      std::uint64_t experts, std::string_view name) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 400.0F;
    const std::size_t blocks = experts * rows * (cols / 256);
    std::vector<std::uint8_t> bytes(blocks * 210);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 210;
      for (int j = 0; j < 192; j += 8) {
        auto bits = next_u64();
        for (int k = 0; k < 8; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
      for (int j = 0; j < 16; ++j)
        block[192 + j] = static_cast<std::uint8_t>(
            static_cast<std::int8_t>((next_u64() % 15) - 7));
      put_half(block + 208, d);
    }
    return make_ref(gufo::core::GgmlType::kQ6_K, rows, cols, experts,
                    std::move(bytes), name);
  };
  auto make_mixer = [&](bool inject, std::string_view tag) {
    qfn::HcMixer m;
    m.norm = make_f32(1, c.HcDim(), 1.0F, 0.05F, tag);
    m.down = make_q8(c.hc_low_rank, c.HcDim(), tag);
    m.up = make_q8(c.HcDim(), c.hc_low_rank, tag);
    if (inject)
      m.inject = make_f32(c.hc_count, c.HcDim(), 0.0F, 0.01F, tag);
    return m;
  };

  qfn::ModelWeights w;
  w.config = c;
  w.token_embd = make_q8(c.vocab_size, c.hidden_size, "token_embd");
  w.output = make_q8(c.vocab_size, c.hidden_size, "output");
  w.hc_head = make_mixer(false, "hc_head");
  qfn::LayerWeights l;
  l.linear = true;
  l.hc_attn = make_mixer(true, "hc_attn");
  l.hc_ffn = make_mixer(true, "hc_ffn");
  l.ssm_qkv = make_q8(c.SsmConvChannels(), c.hidden_size, "ssm_qkv");
  l.ssm_gate = make_q8(c.SsmValueDim(), c.hidden_size, "ssm_gate");
  l.ssm_conv1d =
      make_f32(c.SsmConvChannels(), c.ssm_conv_kernel, 0.0F, 0.2F, "ssm_conv");
  l.ssm_alpha =
      make_f32(c.ssm_num_v_heads, c.hidden_size, 0.0F, 0.05F, "ssm_alpha");
  l.ssm_beta =
      make_f32(c.ssm_num_v_heads, c.hidden_size, 0.0F, 0.05F, "ssm_beta");
  l.ssm_dt = make_f32(1, c.ssm_num_v_heads, 0.5F, 0.2F, "ssm_dt");
  l.ssm_a = make_f32(1, c.ssm_num_v_heads, -1.25F, 0.2F, "ssm_a");
  l.ssm_norm = make_f32(1, c.ssm_head_dim, 1.0F, 0.05F, "ssm_norm");
  l.ssm_out = make_q8(c.hidden_size, c.SsmValueDim(), "ssm_out");
  l.ple_key = make_q6k(c.HcDim(), c.PleEmbeddingDim(), 1, "ple_key");
  l.ple_value = make_q6k(c.hidden_size, c.PleEmbeddingDim(), 1, "ple_value");
  l.ple_norm_key = make_f32(1, c.HcDim(), 1.0F, 0.05F, "ple_nk");
  l.ple_norm_query = make_f32(1, c.HcDim(), 1.0F, 0.05F, "ple_nq");
  l.ple_norm_conv = make_f32(1, c.HcDim(), 1.0F, 0.05F, "ple_nc");
  l.ple_conv1d = make_f32(c.HcDim(), c.ple_conv_kernel, 0.0F, 0.2F, "ple_conv");
  l.router = make_f32(c.num_experts, c.hidden_size, 0.0F, 0.05F, "router");
  l.shexp_gate_inp = make_f32(1, c.hidden_size, 0.0F, 0.05F, "shexp_gate_inp");
  l.ffn_gate_exps =
      make_q6k(c.expert_ff, c.hidden_size, c.num_experts, "ffn_gate_exps");
  l.ffn_up_exps =
      make_q6k(c.expert_ff, c.hidden_size, c.num_experts, "ffn_up_exps");
  l.ffn_down_exps =
      make_q6k(c.hidden_size, c.expert_ff, c.num_experts, "ffn_down_exps");
  l.shexp_gate = make_q8(c.shared_expert_ff, c.hidden_size, "shexp_gate");
  l.shexp_up = make_q8(c.shared_expert_ff, c.hidden_size, "shexp_up");
  l.shexp_down = make_q8(c.hidden_size, c.shared_expert_ff, "shexp_down");
  w.layers.push_back(l);

  HostSource source;
  std::string error;
  auto model = rocm::DeviceModel::Upload(w, nullptr, source, &error);
  if (!model)
    Throw("Q6_K DeviceModel::Upload", error);
  if (model->layers()[0].ple_key.type != gufo::core::GgmlType::kQ8_0 ||
      model->layers()[0].ple_value.type != gufo::core::GgmlType::kQ8_0)
    throw std::runtime_error("Q6_K ple_key/ple_value were not re-encoded Q8_0");
  if (model->layers()[0].ffn_gate_exps.type != gufo::core::GgmlType::kQ6_K ||
      model->layers()[0].ffn_up_exps.type != gufo::core::GgmlType::kQ6_K ||
      model->layers()[0].ffn_down_exps.type != gufo::core::GgmlType::kQ6_K)
    throw std::runtime_error("Q6_K routed experts did not stay Q6_K");

  TemporaryDirectory temp("qfn-q6k-upload");
  const auto path = temp.path() / "ngram.bin";
  {
    std::vector<std::uint16_t> rows(c.ple_rows * c.ple_head_dim);
    for (auto& v : rows) {
      const float f = 0.05F * uniform();
      std::uint32_t bits = 0;
      std::memcpy(&bits, &f, 4);
      v = static_cast<std::uint16_t>(bits >> 16);
    }
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(rows.data()),
              static_cast<std::streamsize>(rows.size() * 2));
  }
  const auto file = gufo::platform::OpenReadFile(path);
  auto ngram = qfn::NgramTable::Open(file, 0, c.ple_rows, c.ple_head_dim,
                                     gufo::core::GgmlType::kBF16, &error);
  gufo::platform::CloseFile(file);
  if (!ngram)
    Throw("Q6_K ngram table", error);

  auto exec = Executor::Create(
      *model, ngram.get(),
      {.ops =
           &gufo::models::qwen4exp::rocm::testing::OpsForHidden(c.hidden_size),
       .max_batch = 1024U,
       .max_logit_rows = 8,
       .max_speculative = 8},
      &error);
  if (!exec)
    Throw("Q6_K executor", error);
  auto session = exec->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     2048, &error);
  if (!session)
    Throw("Q6_K session", error);

  auto check_finite = [&](std::span<const float> logits, const char* what) {
    for (float v : logits) {
      if (!std::isfinite(v))
        throw std::runtime_error(std::string(what) + " produced non-finite");
    }
  };
  std::vector<float> logits(c.vocab_size);
  // Wide prefill (>= 1024 tokens) exercises DenseF16GEMMKernel on PLE (#1796)
  // and MMQ on Q6_K gate/up/down experts (#1818).
  std::vector<std::int32_t> prompt(1024);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = static_cast<std::int32_t>((i * 13 + 7) % c.vocab_size);
  if (!exec->Forward(*session, prompt, 1, logits.data(),
                     Executor::ForwardMode::kPrefill, &error))
    Throw("Q6_K 1024-token prefill", error);
  check_finite(logits, "Q6_K 1024-token prefill");
  // Single-token decode hits FusedDownInput (qwen4exp_mmq_moe_gated_down_vec).
  const std::int32_t one = 11;
  if (!exec->Forward(*session, std::span(&one, 1), 1, logits.data(),
                     Executor::ForwardMode::kDecode, &error))
    Throw("Q6_K 1-token decode", error);
  check_finite(logits, "Q6_K 1-token decode");
  // Four-token decode hits grouped Q6_K gated vector (launch_moe_grouped).
  const std::array<std::int32_t, 4> four{12, 13, 14, 15};
  if (!exec->Forward(*session, four, 1, logits.data(),
                     Executor::ForwardMode::kVerify, &error))
    Throw("Q6_K 4-token verify", error);
  check_finite(logits, "Q6_K 4-token verify");
  // Twelve-token forward exercises the paired Q6_K vector path (#1818:
  // MatrixRows && !ExpertMatrixRows -> qwen4exp_mmq_moe_vec with W_b).
  std::vector<std::int32_t> twelve(12);
  for (std::size_t i = 0; i < twelve.size(); ++i)
    twelve[i] = static_cast<std::int32_t>(20 + i);
  if (!exec->Forward(*session, twelve, 1, logits.data(),
                     Executor::ForwardMode::kDecode, &error))
    Throw("Q6_K 12-token forward", error);
  check_finite(logits, "Q6_K 12-token forward");
  // Two 6-token sessions exercise ForwardBatch chunking over Q6_K experts.
  auto session2 = exec->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      2048, &error);
  if (!session2)
    Throw("Q6_K session2", error);
  const std::array<std::int32_t, 6> six_a{32, 33, 34, 35, 36, 37};
  const std::array<std::int32_t, 6> six_b{40, 41, 42, 43, 44, 45};
  const std::array<Executor::BatchItem, 2> items{
      Executor::BatchItem{session.get(), six_a, false},
      Executor::BatchItem{session2.get(), six_b, false},
  };
  if (!exec->ForwardBatch(items, &error))
    Throw("Q6_K 12-token batch", error);
  if (!exec->SelectBatchLogits(11, 1, logits.data(), &error))
    Throw("Q6_K 12-token batch logits", error);
  check_finite(logits, "Q6_K 12-token batch");
  std::cout << "Q6_K PLE upload and Q6_K gate/up/down execution: ok\n";
}

}  // namespace

/// Decodes single tokens with `exec`'s expert rows: widths with a down view
/// take the fused down input, others, as a TP rank's 320, take separate
/// launches.
void RankExpertChecks(const Executor& exec, bool fused) {
  const auto& c = exec.config();
  const std::string what =
      std::to_string(c.expert_ff) + " expert rows, single-token decode";
  if (rocm::ExecutorTestAccess::FusesDownInput(exec) != fused)
    throw std::runtime_error(what + " took the wrong route");
  std::string error;
  auto session =
      exec.CreateSession(gufo::core::SessionMode::kAutoregressive, 64, &error);
  if (!session)
    Throw(what + " session", error);
  const std::array<std::int32_t, 4> prompt{3, 20, 37, 54};
  if (!exec.Forward(*session, prompt, 0, nullptr,
                    Executor::ForwardMode::kPrefill, &error))
    Throw(what + " prefill", error);
  std::vector<float> logits(c.vocab_size);
  for (const std::int32_t token : {11, 12, 13}) {
    std::fill(logits.begin(), logits.end(), NAN);
    if (!exec.Forward(*session, std::span(&token, 1), 1, logits.data(),
                      Executor::ForwardMode::kDecode, &error))
      Throw(what, error);
    if (!std::all_of(logits.begin(), logits.end(),
                     [](float v) { return std::isfinite(v); }))
      throw std::runtime_error(what + " produced non-finite logits");
  }
}

int main(int argc, char** argv) {
  const bool graph_only =
      argc == 2 && std::string_view(argv[1]) == "--decode-graph-only";
  const bool router_only =
      argc == 2 && std::string_view(argv[1]) == "--invalid-router-only";
  const bool batch_only =
      argc == 2 && std::string_view(argv[1]) == "--decode-batch-only";
  const bool cancel_only =
      argc == 2 && std::string_view(argv[1]) == "--cancelled-wide-only";
  const bool copies_only =
      argc == 2 && std::string_view(argv[1]) == "--copy-read-only";
  const std::string_view rank_experts = "--expert-rows=";
  const bool experts_only =
      argc == 2 && std::string_view(argv[1]).starts_with(rank_experts);
  const bool focused = graph_only || router_only || cancel_only || experts_only;
  if (argc != 1 && !focused && !batch_only && !copies_only)
    return 2;
  try {
    auto config = SyntheticConfig();
    if (focused) {
      config.vocab_size = 256;
      config.ple_eos_token = 255;
      config.indexer_top_k = 64;
    }
    if (batch_only)
      config.num_experts_used = 8;  // Qwen4-35B-A3B's routing
    if (experts_only)
      config.expert_ff =
          static_cast<std::uint32_t>(std::stoul(argv[1] + rank_experts.size()));
    auto model = rocm::DeviceModelTestAccess::Build(config);
    std::string error;
    if (!focused && !model->SetDraftVocab(2048, {8000, 8001}, {}, &error))
      Throw("draft vocabulary", error);
    // The n-gram rows come from a BF16 table file, as from the artifact.
    TemporaryDirectory temp("qfn-wide-verification");
    const auto path = temp.path() / "ngram.bin";
    {
      rocm::DeviceModelTestAccess rng{*model, 0xB16};
      std::vector<std::uint16_t> rows(config.ple_rows * config.ple_head_dim);
      for (auto& v : rows) {
        const float f = 0.1F * rng.Uniform();
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f, 4);
        v = static_cast<std::uint16_t>(bits >> 16);
      }
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(rows.data()),
                static_cast<std::streamsize>(rows.size() * 2));
      if (!out)
        throw std::runtime_error("n-gram table write");
    }
    const auto file = gufo::platform::OpenReadFile(path);
    auto ngram =
        qfn::NgramTable::Open(file, 0, config.ple_rows, config.ple_head_dim,
                              gufo::core::GgmlType::kBF16, &error);
    gufo::platform::CloseFile(file);
    if (!ngram)
      Throw("n-gram table", error);
    // A whole 2,030-token prompt in one pass needs the wide scratch. The
    // focused graph regression needs only short prompts around a small budget.
    auto exec = Executor::Create(
        *model, ngram.get(),
        {.ops = &gufo::models::qwen4exp::rocm::testing::OpsForHidden(
             config.hidden_size),
         .max_batch = focused ? 128U : 2048U,
         .max_logit_rows = 8,
         .max_speculative = 8},
        &error);
    if (!exec)
      Throw("executor", error);
    if (router_only) {
      InvalidRouterChecks(*exec, *model);
      rocm::ExecutorTestAccess::CheckPartialRoutes(*exec);
      std::cout << "invalid expert routing rejected before GEMM\n";
      return 0;
    }
    if (experts_only) {
      RankExpertChecks(*exec, config.expert_ff >= 512);
      std::cout << config.expert_ff << " expert rows decode\n";
      return 0;
    }
    if (cancel_only) {
      WideCancellationChecks(*exec);
      return 0;
    }
    if (batch_only)
      return WideBatchChecks(*exec);
    if (copies_only)
      return CopyReadChecks(*exec);
    if (graph_only) {
      DecodeGraphChecks(*exec);
      return 0;
    }
    rocm::ExecutorTestAccess::CheckRecurrenceParts(*exec);
    std::cout << "a recurrence in parts matches one part\n";
    WideCancellationChecks(*exec);
    CheckQ6KUploadAndExecution();
    if (WideChecks(*exec) != 0)
      return 1;
    if (CopyReadChecks(*exec) != 0)
      return 1;
    std::cout << "copy reads match prompt passes\n";
    std::cout << "wide verification matches eight-row passes\n";
    WideBudgetChecks(*exec);
    std::cout << "wide sampling matches complete rows at any budget\n";
    if (BatchAttentionChecks(*exec) != 0)
      return 1;
    std::cout << "batched attention matches per-session launches\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
