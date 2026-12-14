#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/eager/eager_ops.hpp"
#include "src/models/qwen3_tts/hip/talker_runtime.hpp"
#include "src/models/qwen3_tts/tokenizer.hpp"

namespace {

namespace qwen3_tts_hip = gufo::models::qwen3_tts::hip;
namespace eager_ops = gufo::qwen::eager;
namespace qwen3_tts = gufo::models::qwen3_tts;

constexpr std::string_view kText =
    "The boy who lived. Mr. and Mrs. Dursley, of number four, Privet Drive, "
    "were proud to say that they were perfectly normal, thank you very much. "
    "They were the last people you'd expect to be involved in anything strange "
    "or mysterious, because they just didn't hold with such nonsense.";

struct NpyFloat {
  std::vector<std::size_t> shape;
  std::vector<float> values;
};

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL qwen3_tts_talker_hip_prefill_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, const std::string& message) {
  if (!condition) {
    Fail(message);
  }
}

template<typename T>
class DeviceArray {
public:
  explicit DeviceArray(std::span<const T> values) : size_(values.size()) {
    Check(hipMalloc(reinterpret_cast<void**>(&data), values.size_bytes()) ==
                  hipSuccess &&
              hipMemcpy(data, values.data(), values.size_bytes(),
                        hipMemcpyHostToDevice) == hipSuccess,
          "allocate operator input");
  }
  ~DeviceArray() { (void)hipFree(data); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  std::vector<T> Read() const {
    std::vector<T> result(size_);
    Check(hipMemcpy(result.data(), data, size_ * sizeof(T),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "read operator result");
    return result;
  }
  T* data{};

private:
  std::size_t size_;
};

float Bf16(float value) {
  auto bits = std::bit_cast<std::uint32_t>(value);
  bits += 0x7fffU + ((bits >> 16U) & 1U);
  return std::bit_cast<float>(bits & 0xffff0000U);
}

std::uint16_t Bf16Bits(float value) {
  return std::bit_cast<std::uint32_t>(Bf16(value)) >> 16U;
}

// Independent formulas from Qwen3-TTS 022e286b's BF16 RMSNorm, RoPE and eager
// attention. Binary-exact inputs avoid testing a particular GPU reduction tree.
void CheckBfloat16Operators() {
  constexpr std::size_t width = 128;
  std::vector<float> input(width), weight(width), update(width);
  for (std::size_t d = 0; d < width; ++d) {
    input[d] = static_cast<float>(static_cast<int>(d % 13) - 6) / 8.0F;
    weight[d] = 0.5F + static_cast<float>(d % 7) / 8.0F;
    update[d] = static_cast<float>(d % 3) / 16.0F;
  }
  DeviceArray<float> device_weight(weight), device_update(update);
  for (const bool residual : {false, true}) {
    DeviceArray<float> values(input);
    DeviceArray<std::uint16_t> output{std::vector<std::uint16_t>(width)};
    eager_ops::LaunchBfloat16ResidualAddRMSNorm(
        values.data, residual ? device_update.data : nullptr,
        device_weight.data, output.data, 1, width, 1e-6F, nullptr);
    auto expected = input;
    double squared = 0;
    for (std::size_t d = 0; d < width; ++d) {
      expected[d] = Bf16(input[d] + (residual ? update[d] : 0));
      squared += static_cast<double>(expected[d]) * expected[d];
    }
    const float inverse =
        1.0F / std::sqrt(static_cast<float>(squared / width) + 1e-6F);
    const auto actual = output.Read();
    for (std::size_t d = 0; d < width; ++d) {
      Check(actual[d] == Bf16Bits(Bf16(expected[d] * inverse) * weight[d]),
            "BF16 normalized value must round before gamma multiplication");
      expected[d] = Bf16(Bf16(expected[d] * inverse) * weight[d]);
    }
    if (residual) {
      continue;
    }
    DeviceArray<float> query(input), key(input), value(input);
    Check(eager_ops::LaunchBfloat16QkNormRoPE(
              query.data, key.data, value.data, device_weight.data,
              device_weight.data, 1, 1, 1, width, 7, 10000, 1e-6F, nullptr,
              nullptr, 0, 0, nullptr),
          "fused norm/RoPE shape");
    const auto rotated = query.Read();
    for (std::size_t d = 0; d < width / 2; ++d) {
      const float angle =
          7.0F / std::pow(10000.0F, static_cast<float>(2 * d) / width);
      const float cosine = Bf16(std::cos(angle)), sine = Bf16(std::sin(angle));
      Check(rotated[d] == Bf16(Bf16(expected[d] * cosine) -
                               Bf16(expected[d + width / 2] * sine)) &&
                rotated[d + width / 2] ==
                    Bf16(Bf16(expected[d + width / 2] * cosine) +
                         Bf16(expected[d] * sine)),
            "BF16 RoPE cosine, products and addition");
    }
  }

  // An exact halfway sum distinguishes codec-sum rounding from rounding only
  // after text addition: BF16(1 + 1/256) + 1/256 must remain 1, not 1+1/128.
  const std::array<std::uint16_t, 2> table{Bf16Bits(1), Bf16Bits(1.0F / 256)};
  DeviceArray<std::uint16_t> embeddings(table);
  const std::array<const void*, 2> pointers{embeddings.data,
                                            embeddings.data + 1};
  DeviceArray<const void*> tables(pointers);
  const std::array<std::uint32_t, 2> codes{};
  DeviceArray<std::uint32_t> device_codes(codes);
  const std::array<float, 1> text{1.0F / 256};
  DeviceArray<float> device_text(text), result(text);
  eager_ops::LaunchBatchedCodecEmbeddingSum(tables.data, device_codes.data,
                                            device_text.data, result.data, 1, 2,
                                            1, nullptr);
  Check(result.Read().front() == 1, "BF16 codec sum before text addition");

  // Cover both dot-product dispatches and causal/cache offsets. Future rows
  // are present but must never contribute to a query.
  constexpr std::size_t tokens = 65, heads = 2;
  std::vector<float> queries(tokens * heads * width);
  std::vector<float> keys(tokens * width), values(tokens * width);
  for (std::size_t p = 0; p < tokens; ++p) {
    for (std::size_t d = 0; d < width; ++d) {
      keys[p * width + d] =
          static_cast<float>(static_cast<int>((p + d) % 17) - 8) / 16;
      values[p * width + d] =
          static_cast<float>(static_cast<int>((p * 3 + d) % 23) - 11) / 16;
      for (std::size_t h = 0; h < heads; ++h)
        queries[(p * heads + h) * width + d] =
            static_cast<float>(static_cast<int>((d + h) % 11) - 5) / 8;
    }
  }
  DeviceArray<float> q(queries), k(keys), v(values);
  DeviceArray<float> kc{std::vector<float>(keys.size())};
  DeviceArray<float> vc{std::vector<float>(values.size())};
  DeviceArray<std::uint16_t> output{std::vector<std::uint16_t>(queries.size())};
  eager_ops::LaunchBfloat16Attention(q.data, k.data, v.data, kc.data, vc.data,
                                     output.data, 0, 0, tokens, tokens, heads,
                                     1, width, nullptr, false);
  const auto actual = output.Read();
  for (std::size_t p = 0; p < tokens; ++p) {
    for (std::size_t h = 0; h < heads; ++h) {
      std::vector<float> probabilities(p + 1);
      for (std::size_t j = 0; j <= p; ++j) {
        double dot = 0;
        for (std::size_t d = 0; d < width; ++d)
          dot += queries[(p * heads + h) * width + d] * keys[j * width + d];
        probabilities[j] =
            Bf16(Bf16(static_cast<float>(dot)) / std::sqrt(128.0F));
      }
      const float maximum =
          *std::max_element(probabilities.begin(), probabilities.end());
      double total = 0;
      for (float& probability : probabilities) {
        probability = std::exp(probability - maximum);
        total += probability;
      }
      for (float& probability : probabilities)
        probability = Bf16(probability / static_cast<float>(total));
      for (std::size_t d = 0; d < width; ++d) {
        double dot = 0;
        for (std::size_t j = 0; j <= p; ++j)
          dot += probabilities[j] * values[j * width + d];
        Check(actual[(p * heads + h) * width + d] ==
                  Bf16Bits(static_cast<float>(dot)),
              "BF16 eager causal attention");
      }
    }
  }
  DeviceArray<std::uint16_t> last{std::vector<std::uint16_t>(heads * width)};
  eager_ops::LaunchBfloat16Attention(
      q.data + (tokens - 1) * heads * width, k.data + (tokens - 1) * width,
      v.data + (tokens - 1) * width, kc.data, vc.data, last.data, 0, tokens - 1,
      1, tokens, heads, 1, width, nullptr, true);
  const auto cached = last.Read();
  Check(std::equal(cached.begin(), cached.end(), actual.end() - cached.size()),
        "BF16 cached attention agrees with causal prefill");
  for (const std::size_t position : {0, 1, 15, 31}) {
    eager_ops::LaunchBfloat16Attention(
        q.data + position * heads * width, k.data + position * width,
        v.data + position * width, kc.data, vc.data, last.data, 0, position, 1,
        tokens, heads, 1, width, nullptr, true);
    const auto short_context = last.Read();
    Check(std::equal(short_context.begin(), short_context.end(),
                     actual.begin() + position * heads * width),
          "short predictor attention preserves the full reduction");
  }

  // Indirect-position QK norm/RoPE and attention must match direct launches
  // bit-for-bit across both thread-count regimes (<= 32 and > 32).
  for (const std::size_t position : {0UL, 15UL, 31UL, 64UL}) {
    const std::array<std::uint32_t, 1> pos_host{
        static_cast<std::uint32_t>(position)};
    DeviceArray<std::uint32_t> d_pos(pos_host);
    const std::size_t shared_cap = position < 32 ? 32 : tokens;
    eager_ops::LaunchBfloat16AttentionIndirectPos(
        q.data + position * heads * width, k.data + position * width,
        v.data + position * width, kc.data, vc.data, last.data, 0, d_pos.data,
        shared_cap, tokens, heads, 1, width, nullptr, true);
    const auto indirect_attn = last.Read();
    Check(std::equal(indirect_attn.begin(), indirect_attn.end(),
                     actual.begin() + position * heads * width),
          "indirect-position attention matches direct causal prefill");

    DeviceArray<float> q_dir(input), k_dir(input), v_dir(input);
    DeviceArray<float> q_ind(input), k_ind(input), v_ind(input);
    Check(eager_ops::LaunchBfloat16QkNormRoPE(
              q_dir.data, k_dir.data, v_dir.data, device_weight.data,
              device_weight.data, 1, 1, 1, width,
              static_cast<std::uint32_t>(position), 10000, 1e-6F, nullptr,
              nullptr, 0, 0, nullptr) &&
              eager_ops::LaunchBfloat16QkNormRoPEIndirectPos(
                  q_ind.data, k_ind.data, v_ind.data, device_weight.data,
                  device_weight.data, 1, 1, width, d_pos.data, 10000, 1e-6F,
                  nullptr, nullptr, 0, 0, nullptr),
          "launch direct and indirect QK norm/RoPE");
    Check(q_dir.Read() == q_ind.Read() && k_dir.Read() == k_ind.Read() &&
              v_dir.Read() == v_ind.Read(),
          "indirect-position QK norm/RoPE matches direct launch");
  }

  // Bias-to-BF16 + indirect projected predictor lookup.
  {
    constexpr std::size_t vocab = 6, dim = 128;
    std::vector<float> raw(vocab * dim);
    std::vector<std::uint16_t> bias(dim);
    for (std::size_t d = 0; d < dim; ++d) {
      bias[d] = Bf16Bits(static_cast<float>(static_cast<int>(d % 9) - 4) / 8);
    }
    for (std::size_t v_idx = 0; v_idx < vocab; ++v_idx) {
      for (std::size_t d = 0; d < dim; ++d) {
        raw[v_idx * dim + d] =
            static_cast<float>(static_cast<int>((v_idx * 13 + d) % 21) - 10) /
            4.0F;
      }
    }
    DeviceArray<float> d_raw(raw);
    DeviceArray<std::uint16_t> d_bias(bias);
    DeviceArray<std::uint16_t> d_table{std::vector<std::uint16_t>(vocab * dim)};
    eager_ops::LaunchBfloat16BiasToBfloat16(d_raw.data, d_bias.data,
                                            d_table.data, vocab, dim, nullptr);
    const std::array<std::uint32_t, 1> target_code{4U};
    DeviceArray<std::uint32_t> d_code(target_code);
    DeviceArray<float> d_row{std::vector<float>(dim, 0.0F)};
    eager_ops::LaunchProjectedPredictorLookupIndirect(
        d_table.data, d_code.data, vocab, d_row.data, dim, nullptr);
    const auto row = d_row.Read();
    for (std::size_t d = 0; d < dim; ++d) {
      const float bias_f =
          std::bit_cast<float>(static_cast<std::uint32_t>(bias[d]) << 16U);
      const float expected_f = Bf16(raw[4 * dim + d] + bias_f);
      Check(std::bit_cast<std::uint32_t>(row[d]) ==
                std::bit_cast<std::uint32_t>(expected_f),
            "indirect projected lookup matches BF16 bias output");
    }

    // Exact-order precomputed projected embeddings must match
    // LaunchBfloat16Gemv followed by LaunchBfloat16Bias bit-for-bit.
    constexpr std::size_t proj_vocab = 37, proj_rows = 64, proj_cols = 2048;
    std::vector<std::uint16_t> pw(proj_rows * proj_cols);
    std::vector<std::uint16_t> pb(proj_rows);
    std::vector<std::uint16_t> pt(proj_vocab * proj_cols);
    for (std::size_t i = 0; i < pw.size(); ++i) {
      pw[i] =
          Bf16Bits(static_cast<float>(static_cast<int>(i % 19) - 9) / 16.0F);
    }
    for (std::size_t i = 0; i < pb.size(); ++i) {
      pb[i] = Bf16Bits(static_cast<float>(static_cast<int>(i % 11) - 5) / 8.0F);
    }
    for (std::size_t i = 0; i < pt.size(); ++i) {
      pt[i] =
          Bf16Bits(static_cast<float>(static_cast<int>(i % 17) - 8) / 16.0F);
    }
    DeviceArray<std::uint16_t> d_pw(pw), d_pb(pb), d_pt(pt);
    DeviceArray<std::uint16_t> d_precomp{
        std::vector<std::uint16_t>(proj_vocab * proj_rows, 0)};
    Check(eager_ops::LaunchPrecomputeProjectedEmbeddings(
              d_pw.data, d_pb.data, d_pt.data, d_precomp.data, proj_vocab,
              proj_rows, proj_cols, nullptr),
          "launch exact projected embedding precomputation");
    const auto precomp = d_precomp.Read();
    for (const std::size_t check_v : {0UL, 3UL, 31UL, 32UL, 36UL}) {
      DeviceArray<float> d_gemv{std::vector<float>(proj_rows, 0.0F)};
      Check(eager_ops::LaunchBfloat16Gemv(
                d_pw.data, d_pt.data + check_v * proj_cols, d_gemv.data, 1,
                proj_rows, proj_cols, nullptr),
            "launch reference BF16 GEMV");
      eager_ops::LaunchBfloat16Bias(d_gemv.data, d_pb.data, d_gemv.data, 1,
                                    proj_rows, nullptr);
      const auto ref_row = d_gemv.Read();
      for (std::size_t r = 0; r < proj_rows; ++r) {
        Check(
            precomp[check_v * proj_rows + r] == Bf16Bits(ref_row[r]),
            "precomputed projected embedding must match GEMV+bias bit-for-bit");
      }
    }

    // The fused gate/up GEMV with SwiGLU must equal the grouped GEMV followed
    // by the SwiGLU kernel bit-for-bit, for every batch width and both load
    // widths. The BF16 output rounding hides most last-bit FP32 differences,
    // so this guards indexing, gate/up roles and the activation; the exact
    // waveform replay covers the summation order.
    std::uint32_t state = 0x9e3779b9U;
    const auto next_value = [&] {
      state = state * 1664525U + 1013904223U;
      const float unit = static_cast<float>(state >> 8U) / 16777216.0F;
      const float scale = std::ldexp(1.0F, static_cast<int>(state % 9U) - 4);
      return Bf16Bits((unit - 0.5F) * scale);
    };
    // 2048 columns take 16-byte loads; 2044 only divide into 8-byte loads.
    for (const std::size_t ffn_cols : {2048UL, 2044UL}) {
      constexpr std::size_t ffn_rows = 96;
      std::vector<std::uint16_t> gate_w(ffn_rows * ffn_cols);
      std::vector<std::uint16_t> up_w(ffn_rows * ffn_cols);
      std::vector<std::uint16_t> ffn_in(4 * ffn_cols);
      for (auto& value : gate_w)
        value = next_value();
      for (auto& value : up_w)
        value = next_value();
      for (auto& value : ffn_in)
        value = next_value();
      DeviceArray<std::uint16_t> d_gate_w(gate_w), d_up_w(up_w), d_in(ffn_in);
      for (std::size_t batch = 1; batch <= 4; ++batch) {
        const std::size_t count = batch * ffn_rows;
        DeviceArray<float> d_gate{std::vector<float>(count, 0.0F)};
        DeviceArray<float> d_up{std::vector<float>(count, 0.0F)};
        DeviceArray<std::uint16_t> d_reference{
            std::vector<std::uint16_t>(count, 0)};
        DeviceArray<std::uint16_t> d_fused{
            std::vector<std::uint16_t>(count, 0)};
        const std::array<eager_ops::Bfloat16GemvGroup, 2> gate_up{{
            {d_gate_w.data, d_gate.data, ffn_rows},
            {d_up_w.data, d_up.data, ffn_rows},
        }};
        Check(eager_ops::LaunchBfloat16GemvGrouped(gate_up.data(),
                                                   gate_up.size(), d_in.data,
                                                   batch, ffn_cols, nullptr),
              "launch reference grouped gate/up GEMV");
        eager_ops::LaunchBfloat16SwiGlu(d_gate.data, d_up.data, nullptr,
                                        d_reference.data, count, nullptr);
        Check(eager_ops::LaunchBfloat16GemvSwiGlu(
                  d_gate_w.data, d_up_w.data, d_in.data, d_fused.data, batch,
                  ffn_rows, ffn_cols, nullptr),
              "launch fused gate/up GEMV with SwiGLU");
        Check(d_fused.Read() == d_reference.Read(),
              "fused SwiGLU GEMV must match grouped GEMV+SwiGLU bit-for-bit");
      }
    }
    Check(!eager_ops::LaunchBfloat16GemvSwiGlu(d_pw.data, d_pw.data, d_pt.data,
                                               d_pt.data, 1, proj_rows,
                                               proj_cols, nullptr),
          "fused SwiGLU GEMV must reject an output aliasing its input");
  }

  // GPU predictor sampler: greedy tie-breaking, top-k with boundary ties,
  // nucleus top-p, temperature, full-vocab (top_k=0), and nonfinite guard.
  {
    constexpr std::uint32_t vocab = 2048;
    std::vector<float> scores(vocab);
    for (std::uint32_t i = 0; i < vocab; ++i) {
      scores[i] = Bf16(
          -3.0F + static_cast<float>(static_cast<int>(i % 37) - 18) / 4.0F);
    }
    // Inject explicit boundary ties and a -0.0 / +0.0 tie.
    scores[17] = Bf16(4.5F);
    scores[42] = Bf16(4.5F);
    scores[100] = Bf16(3.0F);
    scores[200] = Bf16(3.0F);
    scores[300] = Bf16(3.0F);
    scores[400] = -0.0F;
    scores[401] = +0.0F;
    DeviceArray<float> d_scores(scores);
    DeviceArray<std::uint32_t> d_out{std::vector<std::uint32_t>(1, 9999U)};
    DeviceArray<std::uint32_t> d_nf{std::vector<std::uint32_t>(1, 0U)};

    const auto cpu_sample = [&](std::uint32_t top_k, float top_p, float temp,
                                bool sample, double u) -> std::uint32_t {
      std::vector<std::pair<std::uint32_t, float>> cands;
      cands.reserve(vocab);
      for (std::uint32_t i = 0; i < vocab; ++i) {
        cands.emplace_back(i, scores[i]);
      }
      auto higher = [](const auto& a, const auto& b) {
        return a.second == b.second ? a.first < b.first : a.second > b.second;
      };
      if (!sample) {
        return std::min_element(cands.begin(), cands.end(), higher)->first;
      }
      if (top_k != 0 && top_k < cands.size()) {
        std::nth_element(cands.begin(), cands.begin() + top_k - 1, cands.end(),
                         higher);
        const float cut = cands[top_k - 1].second;
        std::erase_if(cands, [cut](const auto& c) { return c.second < cut; });
      }
      std::sort(cands.begin(), cands.end(), higher);
      const double max_s = cands.front().second;
      std::vector<double> w(cands.size());
      double sum = 0.0;
      for (std::size_t i = 0; i < cands.size(); ++i) {
        w[i] = std::exp((static_cast<double>(cands[i].second) - max_s) /
                        static_cast<double>(temp));
        sum += w[i];
      }
      std::size_t kept = cands.size();
      if (top_p < 1.0F) {
        const double thresh = sum * static_cast<double>(top_p);
        double cum = 0.0;
        kept = 0;
        do {
          cum += w[kept++];
        } while (kept < cands.size() && cum < thresh);
        sum = cum;
      }
      if (kept <= 1) {
        return cands[0].first;
      }
      double cp = 0.0;
      for (std::size_t i = 0; i + 1 < kept; ++i) {
        cp += w[i] / sum;
        if (cp >= u) {
          return cands[i].first;
        }
      }
      return cands[kept - 1].first;
    };

    const std::array<eager_ops::PredictorSampleParams, 5> configs{{
        {0U, 1.0F, 1.0F, 0U},
        {3U, 1.0F, 0.8F, 1U},
        {50U, 1.0F, 0.9F, 1U},
        {30U, 0.85F, 0.7F, 1U},
        {0U, 0.9F, 1.0F, 1U},
    }};
    const std::array<double, 5> uniforms{0.01, 0.23, 0.51, 0.79, 0.98};
    for (const auto& cfg : configs) {
      DeviceArray<eager_ops::PredictorSampleParams> d_cfg(
          std::span<const eager_ops::PredictorSampleParams>(&cfg, 1));
      for (const double u : uniforms) {
        DeviceArray<double> d_u(std::span<const double>(&u, 1));
        Check(eager_ops::LaunchSamplePredictorToken(
                  d_scores.data, vocab, true, d_cfg.data, d_u.data, d_out.data,
                  d_nf.data, nullptr),
              "launch GPU predictor sampler");
        Check(d_nf.Read().front() == 0U, "finite logits must not flag error");
        const std::uint32_t gpu_tok = d_out.Read().front();
        const std::uint32_t ref_tok = cpu_sample(
            cfg.top_k, cfg.top_p, cfg.temperature, cfg.sample != 0U, u);
        Check(gpu_tok == ref_tok,
              "GPU predictor sampler must match CPU SampleCodec");
      }
    }
    scores[1234] = std::numeric_limits<float>::quiet_NaN();
    DeviceArray<float> d_nan(scores);
    const eager_ops::PredictorSampleParams cfg{50U, 1.0F, 0.9F, 1U};
    const double u = 0.5;
    DeviceArray<eager_ops::PredictorSampleParams> d_cfg(
        std::span<const eager_ops::PredictorSampleParams>(&cfg, 1));
    DeviceArray<double> d_u(std::span<const double>(&u, 1));
    Check(eager_ops::LaunchSamplePredictorToken(d_nan.data, vocab, true,
                                                d_cfg.data, d_u.data,
                                                d_out.data, d_nf.data, nullptr),
          "launch GPU predictor sampler on NaN");
    Check(d_nf.Read().front() != 0U, "NaN logit must set nonfinite flag");
  }

  // Batch-invariant WMMA prefill GEMM: every shared token row must match
  // bit-for-bit across all tile dispatch regimes (M = 1..16, 17..48, 49..128,
  // >128, more than one 256-row tile) and agree with an FP64 dot product.
  // K = 6144 (the 1.7B down projection) gives 384 accumulation steps and,
  // with 1536 rows, several feature groups including a partial last one.
  // The values span many binades, so the FP32 sums depend on their order;
  // the fixture check below proves that, so an order change would fail.
  {
    constexpr std::size_t rows = 1536, cols = 6144, max_batch = 300;
    std::vector<std::uint16_t> w_bf16(rows * cols);
    std::vector<std::uint16_t> x_bf16(max_batch * cols);
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    const auto next_value = [&state] {
      state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
      const auto bits = static_cast<std::uint32_t>(state >> 32U);
      const float mantissa =
          static_cast<float>(bits & 0xFFFFU) / 65536.0F + 0.5F;
      const int exponent = static_cast<int>((bits >> 16U) % 24U) - 12;
      const float sign = (bits & 0x80000000U) != 0 ? -1.0F : 1.0F;
      return Bf16Bits(sign * std::ldexp(mantissa, exponent));
    };
    for (auto& value : w_bf16) {
      value = next_value();
    }
    for (auto& value : x_bf16) {
      value = next_value();
    }
    const auto as_float = [](std::uint16_t bits) {
      return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
    };
    std::size_t order_sensitive = 0;
    for (std::size_t b = 0; b < 8; ++b) {
      for (std::size_t r = 0; r < 8; ++r) {
        float forward = 0.0F;
        float backward = 0.0F;
        for (std::size_t c = 0; c < cols; ++c) {
          forward +=
              as_float(w_bf16[r * cols + c]) * as_float(x_bf16[b * cols + c]);
          const std::size_t rc = cols - 1 - c;
          backward +=
              as_float(w_bf16[r * cols + rc]) * as_float(x_bf16[b * cols + rc]);
        }
        order_sensitive += std::bit_cast<std::uint32_t>(forward) !=
                                   std::bit_cast<std::uint32_t>(backward)
                               ? 1
                               : 0;
      }
    }
    Check(order_sensitive > 0,
          "GEMM fixture must make FP32 sums depend on reduction order");
    DeviceArray<std::uint16_t> d_w(w_bf16), d_x(x_bf16);
    DeviceArray<float> d_full{std::vector<float>(max_batch * rows, 0.0F)};
    Check(eager_ops::LaunchBfloat16PrefillGemm(d_w.data, d_x.data, d_full.data,
                                               max_batch, rows, cols, nullptr),
          "launch full WMMA prefill GEMM");
    const auto full_out = d_full.Read();
    for (std::size_t b = 0; b < max_batch;
         b += (b < 8 || b + 8 > max_batch) ? 1 : 37) {
      for (std::size_t r = 0; r < rows; r += 61) {
        double ref = 0.0;
        double magnitude = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
          const double term =
              static_cast<double>(as_float(w_bf16[r * cols + c])) *
              static_cast<double>(as_float(x_bf16[b * cols + c]));
          ref += term;
          magnitude += std::abs(term);
        }
        Check(std::abs(static_cast<double>(full_out[b * rows + r]) - ref) <=
                  2e-4 * magnitude + 1e-30,
              "WMMA prefill GEMM FP64 reference agreement");
      }
    }
    for (const std::size_t sub :
         {1UL, 5UL, 16UL, 17UL, 48UL, 49UL, 128UL, 129UL, 256UL, 257UL}) {
      DeviceArray<float> d_sub{std::vector<float>(sub * rows, 0.0F)};
      Check(eager_ops::LaunchBfloat16PrefillGemm(d_w.data, d_x.data, d_sub.data,
                                                 sub, rows, cols, nullptr),
            "launch sub-batch WMMA prefill GEMM");
      const auto sub_out = d_sub.Read();
      Check(std::memcmp(sub_out.data(), full_out.data(),
                        sub_out.size() * sizeof(float)) == 0,
            "WMMA prefill GEMM must be bit-identical across batch sizes");
    }
  }

  // Lossless BF16 KV prefix snapshot save/restore round-trip.
  {
    constexpr std::size_t total_heads = 4, cap = 32, snap_tokens = 11,
                          copy_tokens = 7, hd = 128;
    std::vector<float> src_k(total_heads * cap * hd, 0.0F);
    std::vector<float> src_v(total_heads * cap * hd, 0.0F);
    for (std::size_t lh = 0; lh < total_heads; ++lh) {
      for (std::size_t p = 0; p < snap_tokens; ++p) {
        for (std::size_t d = 0; d < hd; ++d) {
          const std::size_t idx = (lh * cap + p) * hd + d;
          src_k[idx] = Bf16(
              static_cast<float>(static_cast<int>((lh + p * 3 + d) % 29) - 14) /
              8.0F);
          src_v[idx] =
              Bf16(static_cast<float>(
                       static_cast<int>((lh * 5 + p + d * 2) % 31) - 15) /
                   8.0F);
        }
      }
    }
    DeviceArray<float> d_sk(src_k), d_sv(src_v);
    DeviceArray<std::uint16_t> d_pack_k{
        std::vector<std::uint16_t>(total_heads * snap_tokens * hd, 0)};
    DeviceArray<std::uint16_t> d_pack_v{
        std::vector<std::uint16_t>(total_heads * snap_tokens * hd, 0)};
    eager_ops::LaunchSaveKvPrefixBf16(d_sk.data, d_sv.data, d_pack_k.data,
                                      d_pack_v.data, total_heads, cap,
                                      snap_tokens, hd, nullptr);
    DeviceArray<float> d_dk{std::vector<float>(src_k.size(), -99.0F)};
    DeviceArray<float> d_dv{std::vector<float>(src_v.size(), -99.0F)};
    eager_ops::LaunchRestoreKvPrefixBf16(d_pack_k.data, d_pack_v.data,
                                         d_dk.data, d_dv.data, total_heads, cap,
                                         snap_tokens, copy_tokens, hd, nullptr);
    const auto out_k = d_dk.Read();
    const auto out_v = d_dv.Read();
    for (std::size_t lh = 0; lh < total_heads; ++lh) {
      for (std::size_t p = 0; p < copy_tokens; ++p) {
        for (std::size_t d = 0; d < hd; ++d) {
          const std::size_t idx = (lh * cap + p) * hd + d;
          Check(std::bit_cast<std::uint32_t>(out_k[idx]) ==
                        std::bit_cast<std::uint32_t>(src_k[idx]) &&
                    std::bit_cast<std::uint32_t>(out_v[idx]) ==
                        std::bit_cast<std::uint32_t>(src_v[idx]),
                "BF16 KV snapshot round-trip must be bit-identical");
        }
      }
    }
  }
  std::cout << "PASS independent BF16 operator boundaries\n";
}

std::uint16_t ReadU16(std::istream& input) {
  unsigned char bytes[2]{};
  input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
  return static_cast<std::uint16_t>(bytes[0]) |
         (static_cast<std::uint16_t>(bytes[1]) << 8U);
}

std::uint32_t ReadU32(std::istream& input) {
  unsigned char bytes[4]{};
  input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
  return static_cast<std::uint32_t>(bytes[0]) |
         (static_cast<std::uint32_t>(bytes[1]) << 8U) |
         (static_cast<std::uint32_t>(bytes[2]) << 16U) |
         (static_cast<std::uint32_t>(bytes[3]) << 24U);
}

std::vector<std::size_t> ParseShape(std::string_view header) {
  const std::size_t shape_key = header.find("'shape'");
  const std::size_t open = shape_key == std::string_view::npos
                               ? shape_key
                               : header.find('(', shape_key);
  const std::size_t close =
      open == std::string_view::npos ? open : header.find(')', open);
  if (open == std::string_view::npos || close == std::string_view::npos) {
    return {};
  }
  std::vector<std::size_t> shape;
  std::size_t position = open + 1;
  while (position < close) {
    while (position < close &&
           (header[position] == ' ' || header[position] == ',')) {
      ++position;
    }
    if (position == close) {
      break;
    }
    std::size_t end = position;
    while (end < close && header[end] >= '0' && header[end] <= '9') {
      ++end;
    }
    if (end == position) {
      return {};
    }
    shape.push_back(static_cast<std::size_t>(
        std::stoull(std::string(header.substr(position, end - position)))));
    position = end;
  }
  return shape;
}

NpyFloat ReadNpyFloat(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  Check(input.good(), "cannot open " + path.string());
  char magic[6]{};
  input.read(magic, sizeof(magic));
  Check(std::string_view(magic, sizeof(magic)) == "\x93NUMPY",
        "invalid NPY magic");
  const int major = input.get();
  const int minor = input.get();
  (void)minor;
  Check(major == 1 || major == 2 || major == 3, "unsupported NPY version");
  const std::size_t header_size = major == 1 ? ReadU16(input) : ReadU32(input);
  std::string header(header_size, '\0');
  input.read(header.data(), static_cast<std::streamsize>(header.size()));
  Check(header.find("'descr': '<f4'") != std::string::npos ||
            header.find("\"descr\": \"<f4\"") != std::string::npos,
        "NPY tensor must be little-endian float32");
  Check(header.find("fortran_order': False") != std::string::npos ||
            header.find("\"fortran_order\": false") != std::string::npos,
        "NPY tensor must be C contiguous");

  NpyFloat result;
  result.shape = ParseShape(header);
  Check(!result.shape.empty(), "cannot parse NPY shape");
  std::size_t elements = 1;
  for (const std::size_t dimension : result.shape) {
    Check(dimension == 0 ||
              elements <= std::numeric_limits<std::size_t>::max() / dimension,
          "NPY shape overflow");
    elements *= dimension;
  }
  result.values.resize(elements);
  input.read(reinterpret_cast<char*>(result.values.data()),
             static_cast<std::streamsize>(elements * sizeof(float)));
  Check(
      input.gcount() == static_cast<std::streamsize>(elements * sizeof(float)),
      "truncated NPY payload");
  return result;
}

std::size_t Argmax(std::span<const float> values) {
  return static_cast<std::size_t>(
      std::max_element(values.begin(), values.end()) - values.begin());
}

std::uint32_t SelectOfficialGreedy(
    std::span<const float> logits,
    std::span<const std::uint32_t> generated_first_codes,
    std::size_t generation_step) {
  std::vector<float> processed(logits.begin(), logits.end());
  constexpr std::uint32_t kCodecEos = 2150;
  constexpr float kRepetitionPenalty = 1.05F;
  if (generation_step < 2 && kCodecEos < processed.size()) {
    processed[kCodecEos] = -std::numeric_limits<float>::infinity();
  }
  for (std::size_t token = 2048; token < processed.size(); ++token) {
    if (token != kCodecEos) {
      processed[token] = -std::numeric_limits<float>::infinity();
    }
  }
  for (const std::uint32_t token : generated_first_codes) {
    if (token < processed.size()) {
      processed[token] = processed[token] < 0.0F
                             ? processed[token] * kRepetitionPenalty
                             : processed[token] / kRepetitionPenalty;
    }
  }
  return static_cast<std::uint32_t>(Argmax(processed));
}

struct Comparison {
  double cosine{0.0};
  double mean_absolute_error{0.0};
  float maximum_absolute_error{0.0F};
};

Comparison Compare(std::span<const float> actual,
                   std::span<const float> expected) {
  Check(actual.size() == expected.size(), "comparison shape mismatch");
  double dot = 0.0;
  double actual_norm = 0.0;
  double expected_norm = 0.0;
  double absolute_error = 0.0;
  float maximum_error = 0.0F;
  for (std::size_t index = 0; index < actual.size(); ++index) {
    dot += static_cast<double>(actual[index]) * expected[index];
    actual_norm += static_cast<double>(actual[index]) * actual[index];
    expected_norm += static_cast<double>(expected[index]) * expected[index];
    const float error = std::abs(actual[index] - expected[index]);
    absolute_error += error;
    maximum_error = std::max(maximum_error, error);
  }
  return {
      .cosine = dot / std::sqrt(actual_norm * expected_norm),
      .mean_absolute_error =
          absolute_error / static_cast<double>(actual.size()),
      .maximum_absolute_error = maximum_error,
  };
}

void CheckPredictorHistory(qwen3_tts_hip::TalkerHipRuntime& runtime,
                           const std::filesystem::path& reference) {
  const auto hidden = ReadNpyFloat(reference / "predictor_history_hidden.npy");
  const auto codes = ReadNpyFloat(reference / "predictor_history_codes.npy");
  const auto logits = ReadNpyFloat(reference / "predictor_history_logits.npy");
  const auto projection =
      ReadNpyFloat(reference / "predictor_history_projection.npy");
  const auto precise =
      ReadNpyFloat(reference / "predictor_history_projection_fp64.npy");
  Check(hidden.shape.size() == 2 && hidden.shape[1] == 2048 &&
            codes.shape == std::vector<std::size_t>({hidden.shape[0], 16}) &&
            logits.shape ==
                std::vector<std::size_t>({hidden.shape[0], 15, 2048}) &&
            projection.shape ==
                std::vector<std::size_t>({hidden.shape[0], 2, 1024}) &&
            precise.shape == projection.shape,
        "official predictor history shapes");
  std::size_t matching = 0;
  for (std::size_t frame = 0; frame < hidden.shape[0]; ++frame) {
    std::vector<std::uint32_t> history;
    for (std::size_t group = 0; group < 16; ++group) {
      const float code = codes.values[frame * 16 + group];
      Check(std::isfinite(code) && code >= 0 && code < 3072 &&
                std::floor(code) == code,
            "official predictor code");
      history.push_back(static_cast<std::uint32_t>(code));
    }
    qwen3_tts_hip::CodePredictorOutput output;
    std::string error;
    Check(runtime.PredictCodeFrameTrace(
              std::span(hidden.values).subspan(frame * 2048, 2048),
              history.front(), &output, &error, history),
          "fixed-history predictor: " + error);
    const auto projected =
        std::span(projection.values).subspan(frame * 2048, 2048);
    const auto exact = std::span(precise.values).subspan(frame * 2048, 2048);
    const auto projection_comparison =
        Compare(output.projected_input, projected);
    Check(projection_comparison.cosine > 0.999999,
          "fixed-input predictor projection parity");
    std::cout << "teacher_projection_frame=" << frame
              << " mae=" << projection_comparison.mean_absolute_error
              << " max_abs=" << projection_comparison.maximum_absolute_error
              << " native_fp64_mae="
              << Compare(output.projected_input, exact).mean_absolute_error
              << " upstream_fp64_mae="
              << Compare(projected, exact).mean_absolute_error << '\n';
    const auto expected =
        std::span(logits.values).subspan(frame * 15 * 2048, 15 * 2048);
    const auto comparison = Compare(output.logits, expected);
    std::cout << "teacher_frame=" << frame << " cosine=" << comparison.cosine
              << " mae=" << comparison.mean_absolute_error
              << " max_abs=" << comparison.maximum_absolute_error << '\n';
    Check(comparison.cosine > 0.999,
          "fixed-history predictor logit cosine parity");
    for (std::size_t head = 0; head < 15; ++head) {
      const auto row = expected.subspan(head * 2048, 2048);
      const auto actual = std::span(output.logits).subspan(head * 2048, 2048);
      const auto wanted = Argmax(row), chosen = Argmax(actual);
      matching += wanted == chosen;
      if (wanted != chosen) {
        std::cout << "teacher_mismatch frame=" << frame << " head=" << head
                  << " expected=" << wanted << " actual=" << chosen
                  << " reference_margin=" << row[wanted] - row[chosen]
                  << " native_margin=" << actual[chosen] - actual[wanted]
                  << '\n';
      }
    }
  }
  std::cout << "teacher_argmax_matches=" << matching << '/'
            << hidden.shape[0] * 15 << '\n';
}

void CheckFastPredictorOracleAndPrefixCache(
    const std::filesystem::path& model_root) {
  std::string error;
  auto runtime =
      qwen3_tts_hip::TalkerHipRuntime::Create(model_root.string(), 512, &error);
  Check(runtime != nullptr, "create HIP runtime: " + error);
  qwen3_tts::Tokenizer tokenizer;
  Check(qwen3_tts::Tokenizer::Load(model_root, &tokenizer, &error),
        "load tokenizer: " + error);
  std::vector<std::uint32_t> input_ids;
  Check(tokenizer.EncodeAssistantPrompt(kText, &input_ids, &error),
        "encode prompt: " + error);
  qwen3_tts_hip::CustomVoicePromptOutput prompt;
  Check(runtime->BuildCustomVoicePrompt(input_ids, {}, "vivian", "english",
                                        &prompt, &error),
        "build prompt: " + error);
  const std::vector<std::vector<std::uint32_t>> expected_frames = {
      {1995, 1159, 355, 22, 1174, 1093, 625, 1814, 1058, 905, 1846, 1247, 1677,
       889, 812, 901},
      {1028, 1836, 568, 89, 1191, 84, 1118, 431, 962, 837, 4, 262, 1012, 15,
       331, 299},
      {899, 1937, 453, 1626, 674, 1345, 640, 386, 589, 1389, 1861, 1151, 459,
       356, 1660, 750},
      {1546, 1473, 177, 1881, 1621, 408, 220, 855, 102, 1261, 135, 943, 986,
       340, 6, 439},
      {1546, 1114, 544, 807, 1621, 1605, 220, 314, 1009, 797, 930, 917, 1221,
       1449, 246, 1206},
  };
  qwen3_tts_hip::TalkerPrefillOutput prefill;
  Check(runtime->Prefill(prompt.embeddings, prompt.tokens, &prefill, &error),
        "prefill for fast-vs-trace check: " + error);
  const std::uint32_t first = SelectOfficialGreedy(prefill.logits, {}, 0);
  qwen3_tts_hip::CodePredictorOutput trace_out;
  std::vector<std::uint32_t> fast_codes;
  Check(runtime->PredictCodeFrameTrace(prefill.last_hidden, first, &trace_out,
                                       &error) &&
            runtime->PredictCodeFrame(prefill.last_hidden, first, &fast_codes,
                                      &error),
        "fast vs trace frame predictor: " + error);
  Check(fast_codes == trace_out.codes,
        "fast GPU predictor graph must match step-by-step trace bit-for-bit");

  qwen3_tts_hip::TalkerGenerationOutput greedy;
  Check(runtime->GenerateGreedy(prompt, 5, &greedy, &error),
        "greedy oracle generation: " + error);
  Check(greedy.frames == 5 && greedy.code_groups == 16, "greedy oracle shape");
  std::size_t matching_first = 0;
  std::size_t matching_all = 0;
  for (std::size_t f = 0; f < 5; ++f) {
    matching_first += greedy.codes[f * 16] == expected_frames[f][0] ? 1 : 0;
    for (std::size_t g = 0; g < 16; ++g) {
      matching_all += greedy.codes[f * 16 + g] == expected_frames[f][g] ? 1 : 0;
    }
  }
  std::cout << "oracle_five_main_codes=" << matching_first
            << "/5 matching_codes=" << matching_all << "/80\n";
  Check(matching_first == 5, "five-frame greedy main-code oracle parity");

  for (const bool sample : {false, true}) {
    const qwen3_tts::SamplingOptions sampling{
        .sample = sample, .seed = 42, .predictor_sample = sample};
    qwen3_tts_hip::TalkerGenerationOutput first_run, second_run;
    Check(runtime->Generate(prompt, 64, sampling, &first_run, &error),
          "warm generation: " + error);
    const auto t0 = std::chrono::steady_clock::now();
    Check(runtime->Generate(prompt, 64, sampling, &second_run, &error),
          "replay generation: " + error);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    Check(first_run.frames == second_run.frames &&
              first_run.codes == second_run.codes,
          "fast graph replay must be bit-identical");
    std::cout << "PASS fast_graph_replay sampled=" << sample
              << " frames=" << second_run.frames << " total_ms=" << ms
              << " ms_per_frame=" << (ms / second_run.frames) << '\n';
  }

  // Multi-prefix KV snapshot exactness: compare cold generation of target2
  // against prefix-snapshot-restored generation after switching instructions.
  std::vector<std::uint32_t> inst_a, inst_b, text_1, text_2, text_b;
  Check(tokenizer.EncodeInstructionPrompt(
            "Speak warmly with clear diction and steady conversational pace.",
            &inst_a, &error) &&
            tokenizer.EncodeInstructionPrompt(
                "Speak softly with calm empathy and gentle reassurance.",
                &inst_b, &error) &&
            tokenizer.EncodeAssistantPrompt("First warm sentence here.",
                                            &text_1, &error) &&
            tokenizer.EncodeAssistantPrompt(
                "Second warm sentence testing prefix cache restore parity.",
                &text_2, &error) &&
            tokenizer.EncodeAssistantPrompt("Different empathetic turn.",
                                            &text_b, &error),
        "encode prefix-cache test prompts: " + error);
  qwen3_tts_hip::CustomVoicePromptOutput p_a1, p_a2, p_b;
  Check(runtime->BuildCustomVoicePrompt(text_1, inst_a, "vivian", "english",
                                        &p_a1, &error) &&
            runtime->BuildCustomVoicePrompt(text_2, inst_a, "vivian", "english",
                                            &p_a2, &error) &&
            runtime->BuildCustomVoicePrompt(text_b, inst_b, "vivian", "english",
                                            &p_b, &error),
        "build prefix-cache test prompts: " + error);
  // Prefix-cache exactness, greedy and sampled: the cold reference is a
  // fresh runtime, so nothing is reused. The warm runtime primes p_a1 (same
  // instruction prefix as p_a2), switches to p_b so p_a2 restores the shared
  // prefix from a snapshot, then replays p_a2 exactly from the in-place KV.
  runtime.reset();
  for (const bool sample : {false, true}) {
    const qwen3_tts::SamplingOptions sampling{
        .sample = sample, .seed = 42, .predictor_sample = sample};
    qwen3_tts_hip::TalkerGenerationOutput unused, cold_a2, restored_a2,
        replayed_a2;
    {
      auto cold = qwen3_tts_hip::TalkerHipRuntime::Create(model_root.string(),
                                                          512, &error);
      Check(cold != nullptr, "create cold HIP runtime: " + error);
      Check(cold->Generate(p_a2, 24, sampling, &cold_a2, &error),
            "cold p_a2: " + error);
    }
    auto warm = qwen3_tts_hip::TalkerHipRuntime::Create(model_root.string(),
                                                        512, &error);
    Check(warm != nullptr, "create warm HIP runtime: " + error);
    Check(warm->Generate(p_a1, 8, sampling, &unused, &error), "prime p_a1");
    Check(warm->Generate(p_b, 8, sampling, &unused, &error), "switch to p_b");
    Check(warm->Generate(p_a2, 24, sampling, &restored_a2, &error),
          "snapshot-restored p_a2");
    Check(warm->Generate(p_a2, 24, sampling, &replayed_a2, &error),
          "replayed p_a2");
    Check(cold_a2.frames != 0 && cold_a2.frames == restored_a2.frames &&
              cold_a2.codes == restored_a2.codes,
          "KV prefix snapshot restore must match cold prefill bit-for-bit");
    Check(cold_a2.frames == replayed_a2.frames &&
              cold_a2.codes == replayed_a2.codes,
          "exact prompt replay must match cold prefill bit-for-bit");
    std::cout << "PASS prefix-cache bit-exact parity sample=" << sample
              << " frames=" << restored_a2.frames << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  CheckBfloat16Operators();
  const std::filesystem::path model_root =
      argc > 1 ? argv[1]
               : "/home/fbozzo/projects/Qwen3-TTS-12Hz-1.7B-CustomVoice";
  const std::filesystem::path artifacts =
      argc > 2 ? argv[2]
               : "/home/fbozzo/projects/strix-halo.cpp/artifacts/qwen3_tts";
  const std::filesystem::path embeddings_path =
      artifacts / "internals" / "prefill_inputs_embeds.npy";
  if (std::filesystem::is_regular_file(model_root / "model.safetensors") &&
      !std::filesystem::is_regular_file(embeddings_path)) {
    CheckFastPredictorOracleAndPrefixCache(model_root);
    return 0;
  }
  if (!std::filesystem::is_regular_file(model_root / "model.safetensors") ||
      !std::filesystem::is_regular_file(embeddings_path)) {
    std::cerr << "SKIP qwen3_tts_talker_hip_prefill_test: external model or "
                 "artifacts are unavailable\n";
    return 77;
  }

  const NpyFloat embeddings = ReadNpyFloat(embeddings_path);
  const NpyFloat expected_layer0 =
      ReadNpyFloat(artifacts / "internals" / "layer0_output.npy");
  const NpyFloat expected_logits =
      ReadNpyFloat(artifacts / "internals" / "prefill_logits_lastpos.npy");
  const NpyFloat expected_cached_logits =
      ReadNpyFloat(artifacts / "internals" / "cached_step_logits.npy");
  const NpyFloat expected_cached_hidden =
      ReadNpyFloat(artifacts / "internals" / "cached_step_past_hidden.npy");
  const NpyFloat expected_cached_input =
      ReadNpyFloat(artifacts / "internals" / "cached_step_inputs_embeds.npy");
  const NpyFloat expected_predictor_logits = ReadNpyFloat(
      artifacts / "internals" / "predictor_first_frame_logits.npy");
  Check(embeddings.shape == std::vector<std::size_t>({75, 2048}),
        "frozen embedding shape");

  std::string error;
  auto runtime =
      qwen3_tts_hip::TalkerHipRuntime::Create(model_root.string(), 512, &error);
  Check(runtime != nullptr, "create HIP runtime: " + error);
  // Optional independently generated fixed-history trace. It avoids confusing
  // accumulated autoregressive differences with a predictor implementation bug.
  if (argc > 3) {
    CheckPredictorHistory(*runtime, argv[3]);
    std::cout << "PASS qwen3_tts_talker_hip_prefill_test fixed history\n";
    return 0;
  }

  qwen3_tts::Tokenizer tokenizer;
  Check(qwen3_tts::Tokenizer::Load(model_root, &tokenizer, &error),
        "load tokenizer: " + error);
  std::vector<std::uint32_t> input_ids;
  Check(tokenizer.EncodeAssistantPrompt(kText, &input_ids, &error),
        "encode prompt: " + error);
  qwen3_tts_hip::CustomVoicePromptOutput prompt;
  const auto prompt_start = std::chrono::steady_clock::now();
  Check(runtime->BuildCustomVoicePrompt(input_ids, {}, "vivian", "english",
                                        &prompt, &error),
        "build prompt: " + error);
  const auto prompt_end = std::chrono::steady_clock::now();
  Check(prompt.tokens == embeddings.shape[0], "native prompt token count");
  const Comparison prompt_comparison =
      Compare(prompt.embeddings, embeddings.values);
  std::cout << "prompt cosine=" << prompt_comparison.cosine
            << " mae=" << prompt_comparison.mean_absolute_error
            << " max_abs=" << prompt_comparison.maximum_absolute_error << " ms="
            << std::chrono::duration<double, std::milli>(prompt_end -
                                                         prompt_start)
                   .count()
            << '\n';

  qwen3_tts_hip::TalkerPrefillOutput output;
  const auto prefill_start = std::chrono::steady_clock::now();
  Check(runtime->Prefill(prompt.embeddings, prompt.tokens, &output, &error),
        "HIP prefill: " + error);
  const auto prefill_end = std::chrono::steady_clock::now();

  const Comparison layer0 =
      Compare(output.layer0_output, expected_layer0.values);
  const Comparison logits = Compare(output.logits, expected_logits.values);
  std::cout << "layer0 cosine=" << layer0.cosine
            << " mae=" << layer0.mean_absolute_error
            << " max_abs=" << layer0.maximum_absolute_error << '\n';
  std::cout << "logits cosine=" << logits.cosine
            << " mae=" << logits.mean_absolute_error
            << " max_abs=" << logits.maximum_absolute_error
            << " expected_argmax=" << Argmax(expected_logits.values)
            << " actual_argmax=" << Argmax(output.logits) << " prefill_ms="
            << std::chrono::duration<double, std::milli>(prefill_end -
                                                         prefill_start)
                   .count()
            << '\n';

  Check(prompt_comparison.cosine > 0.99, "prompt embedding cosine parity");
  Check(layer0.cosine > 0.99, "layer 0 cosine parity");
  Check(logits.cosine > 0.95, "final logit cosine parity");
  Check(Argmax(output.logits) == Argmax(expected_logits.values),
        "first greedy codec token parity");
  const std::vector<std::vector<std::uint32_t>> expected_frames = {
      {1995, 1159, 355, 22, 1174, 1093, 625, 1814, 1058, 905, 1846, 1247, 1677,
       889, 812, 901},
      {1028, 1836, 568, 89, 1191, 84, 1118, 431, 962, 837, 4, 262, 1012, 15,
       331, 299},
      {899, 1937, 453, 1626, 674, 1345, 640, 386, 589, 1389, 1861, 1151, 459,
       356, 1660, 750},
      {1546, 1473, 177, 1881, 1621, 408, 220, 855, 102, 1261, 135, 943, 986,
       340, 6, 439},
      {1546, 1114, 544, 807, 1621, 1605, 220, 314, 1009, 797, 930, 917, 1221,
       1449, 246, 1206},
  };
  std::vector<std::uint32_t> generated_first_codes;
  double predictor_ms = 0.0;
  double cached_talker_ms = 0.0;
  std::size_t matching_codes = 0;
  std::size_t matching_first_codes = 0;
  qwen3_tts_hip::TalkerPrefillOutput current = std::move(output);
  for (std::size_t frame = 0; frame < expected_frames.size(); ++frame) {
    const std::uint32_t first_code =
        SelectOfficialGreedy(current.logits, generated_first_codes, frame);
    generated_first_codes.push_back(first_code);
    std::vector<std::uint32_t> codes;
    const auto predictor_start = std::chrono::steady_clock::now();
    if (frame == 0) {
      qwen3_tts_hip::CodePredictorOutput predictor_output;
      Check(runtime->PredictCodeFrameTrace(current.last_hidden, first_code,
                                           &predictor_output, &error),
            "HIP code predictor trace: " + error);
      codes = std::move(predictor_output.codes);
      const Comparison predictor_logits =
          Compare(predictor_output.logits, expected_predictor_logits.values);
      std::cout << "predictor_logits cosine=" << predictor_logits.cosine
                << " mae=" << predictor_logits.mean_absolute_error
                << " max_abs=" << predictor_logits.maximum_absolute_error
                << '\n';
      Check(predictor_logits.cosine > 0.95,
            "first-frame predictor logit cosine parity");
    } else {
      Check(runtime->PredictCodeFrame(current.last_hidden, first_code, &codes,
                                      &error),
            "HIP code predictor: " + error);
    }
    const auto predictor_end = std::chrono::steady_clock::now();
    predictor_ms += std::chrono::duration<double, std::milli>(predictor_end -
                                                              predictor_start)
                        .count();
    for (std::size_t group = 0; group < codes.size(); ++group) {
      matching_codes += codes[group] == expected_frames[frame][group] ? 1 : 0;
    }
    matching_first_codes +=
        codes.front() == expected_frames[frame].front() ? 1 : 0;
    if (codes != expected_frames[frame]) {
      std::cerr << "frame " << frame << " expected=";
      for (const std::uint32_t code : expected_frames[frame]) {
        std::cerr << code << ',';
      }
      std::cerr << " actual=";
      for (const std::uint32_t code : codes) {
        std::cerr << code << ',';
      }
      std::cerr << '\n';
      Check(frame != 0, "first greedy codec frame parity");
    }
    if (frame + 1 < expected_frames.size()) {
      if (frame == 0) {
        std::vector<float> frame_embedding;
        Check(runtime->BuildCodeFrameEmbedding(codes, prompt.tts_pad,
                                               &frame_embedding, &error),
              "build codec frame embedding: " + error);
        const Comparison cached_input =
            Compare(frame_embedding, expected_cached_input.values);
        std::cout << "cached_input cosine=" << cached_input.cosine
                  << " mae=" << cached_input.mean_absolute_error
                  << " max_abs=" << cached_input.maximum_absolute_error << '\n';
      }
      qwen3_tts_hip::TalkerPrefillOutput next;
      const auto talker_start = std::chrono::steady_clock::now();
      Check(runtime->DecodeCodeFrame(codes, prompt.tts_pad, &next, &error),
            "HIP cached talker: " + error);
      const auto talker_end = std::chrono::steady_clock::now();
      cached_talker_ms +=
          std::chrono::duration<double, std::milli>(talker_end - talker_start)
              .count();
      if (frame == 0) {
        const Comparison cached_logits =
            Compare(next.logits, expected_cached_logits.values);
        const Comparison cached_hidden =
            Compare(next.last_hidden, expected_cached_hidden.values);
        std::cout << "cached_hidden cosine=" << cached_hidden.cosine
                  << " mae=" << cached_hidden.mean_absolute_error
                  << " max_abs=" << cached_hidden.maximum_absolute_error
                  << '\n';
        std::cout << "cached_logits cosine=" << cached_logits.cosine
                  << " mae=" << cached_logits.mean_absolute_error
                  << " max_abs=" << cached_logits.maximum_absolute_error
                  << " expected_argmax="
                  << Argmax(expected_cached_logits.values)
                  << " actual_argmax=" << Argmax(next.logits) << '\n';
      }
      current = std::move(next);
    }
  }
  std::cout << "predictor_ms_total=" << predictor_ms
            << " cached_talker_ms_total=" << cached_talker_ms
            << " matching_codes=" << matching_codes << '/'
            << expected_frames.size() * expected_frames.front().size()
            << " matching_first_codes=" << matching_first_codes << '/'
            << expected_frames.size() << '\n';
  Check(matching_first_codes == expected_frames.size(),
        "five-frame main-code parity");

  // Cross the historical frame-38 divergence and attention's 64/128-token
  // boundaries. Short eight-frame controls did not exercise this failure.
  for (const bool sample : {false, true}) {
    const qwen3_tts::SamplingOptions sampling{
        .sample = sample,
        .seed = 42,
        .predictor_sample = sample,
    };
    qwen3_tts_hip::TalkerGenerationOutput first;
    Check(runtime->Generate(prompt, 64, sampling, &first, &error),
          "HIP generation: " + error);
    qwen3_tts_hip::TalkerGenerationOutput repeated;
    Check(runtime->Generate(prompt, 64, sampling, &repeated, &error),
          "repeated HIP generation: " + error);
    Check(first.frames > 0 && first.code_groups == 16, "HIP generation shape");
    const auto mismatch =
        std::mismatch(first.codes.begin(), first.codes.end(),
                      repeated.codes.begin(), repeated.codes.end());
    Check(first.codes == repeated.codes && first.frames == repeated.frames,
          "HIP generation replay differs at frame " +
              std::to_string(
                  std::distance(first.codes.begin(), mismatch.first) / 16) +
              (sample ? " (sampled)" : " (greedy)"));
    std::cout << "replay_sampled=" << sample << " frames=" << first.frames
              << '\n';
  }
  std::cout << "PASS qwen3_tts_talker_hip_prefill_test\n";
  return 0;
}
