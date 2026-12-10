#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen3_asr/hip/text_decoder_runtime.hpp"
#include "src/models/qwen3_asr/hip/text_ops.hpp"
#include "src/models/qwen3_asr/prompt.hpp"
#include "src/models/qwen3_asr/tokenizer.hpp"

namespace qwen3_asr_hip = gufo::models::qwen3_asr::hip;
namespace qwen3_asr = gufo::models::qwen3_asr;

namespace {

[[noreturn]] void Fail(std::string_view message) {
  std::cerr << "FAIL qwen3_asr_text_decoder_hip_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, std::string_view message) {
  if (!condition) {
    Fail(message);
  }
}

template<typename T>
class DeviceArray {
public:
  explicit DeviceArray(std::span<const T> values) : size_(values.size()) {
    Check(hipMalloc(reinterpret_cast<void**>(&data),
                    std::max(values.size_bytes(), sizeof(T))) == hipSuccess,
          "allocate operator input");
    if (!values.empty())
      Check(hipMemcpy(data, values.data(), values.size_bytes(),
                      hipMemcpyHostToDevice) == hipSuccess,
            "upload operator input");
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

void CheckArgmax() {
  DeviceArray<float> scratch{
      std::vector<float>(qwen3_asr_hip::TextArgmaxScratchElements())};
  DeviceArray<std::uint32_t> output{std::vector<std::uint32_t>(1)};
  const auto check = [&](const std::vector<float>& logits,
                         std::uint32_t expected) {
    DeviceArray<float> input(logits);
    for (float* temporary : {static_cast<float*>(nullptr), scratch.data}) {
      qwen3_asr_hip::LaunchTextArgmax(input.data, output.data, logits.size(),
                                      temporary, nullptr);
      Check(output.Read().front() == expected, "strict finite greedy argmax");
    }
  };
  check({}, UINT32_MAX);
  check({1.0F, 1.125F, 1.0625F}, 1);
  check({-3e35F, -2e35F, -1e35F}, 2);
  check({2, 2, 1}, 0);
  std::vector<float> large(151936, -2);
  large[4095] = large[65536] = 1;
  check(large, 4095);
  large.back() = 1.125F;
  check(large, 151935);
  for (const float invalid : {std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()}) {
    check({invalid}, UINT32_MAX);
    large[12000] = invalid;
    check(large, UINT32_MAX);
  }
  std::cout << "PASS strict argmax, ties and nonfinite rejection\n";
}

// Independent eager-attention formula from the pinned official implementation:
// BF16 QK, BF16 scaling, FP32 softmax, BF16 probabilities and BF16 output.
void CheckAttention() {
  constexpr std::size_t tokens = 65, heads = 2, width = 128;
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
  DeviceArray<float> result{std::vector<float>(queries.size())};
  DeviceArray<std::uint16_t> result_bf16{
      std::vector<std::uint16_t>(queries.size())};
  qwen3_asr_hip::LaunchTextBatchedAttention(q.data, k.data, v.data, result.data,
                                            result_bf16.data, 0, 0, tokens,
                                            tokens, heads, 1, width, nullptr);
  const auto actual = result_bf16.Read();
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
        Check(
            actual[(p * heads + h) * width + d] ==
                (std::bit_cast<std::uint32_t>(Bf16(static_cast<float>(dot))) >>
                 16U),
            "official eager BF16 attention boundaries");
      }
    }
  }
  DeviceArray<std::uint16_t> last{std::vector<std::uint16_t>(heads * width)};
  for (const std::size_t position : {0, 1, 31, 63, 64}) {
    const auto* query = q.data + position * heads * width;
    if (!qwen3_asr_hip::LaunchTextDecodeAttention(
            query, k.data, v.data, result.data, last.data, 0, position, tokens,
            heads, 1, width, nullptr))
      qwen3_asr_hip::LaunchTextBatchedAttention(
          query, k.data, v.data, result.data, last.data, 0, position, 1, tokens,
          heads, 1, width, nullptr);
    const auto cached = last.Read();
    Check(std::equal(cached.begin(), cached.end(),
                     actual.begin() + position * heads * width),
          "cached attention matches causal prefill");
  }
  std::cout << "PASS independent eager attention and cached boundaries\n";
}

void CheckBatchedOps() {
  // 1. Batched LDS-tiled decode GEMV (B = 1..8, 1..3 fused tensors, full-tile
  //    and partial-tile K shapes) must be bit-identical to B independent
  //    batch-one calls.
  for (const std::size_t columns : {std::size_t{512U}, std::size_t{2048U},
                                    std::size_t{2360U}, std::size_t{6144U}}) {
    constexpr std::uint32_t kRowsA = 64U;
    constexpr std::uint32_t kRowsB = 48U;
    constexpr std::uint32_t kRowsC = 32U;
    std::vector<std::uint16_t> w_a(kRowsA * columns);
    std::vector<std::uint16_t> w_b(kRowsB * columns);
    std::vector<std::uint16_t> w_c(kRowsC * columns);
    auto fill_bf16 = [](std::vector<std::uint16_t>& dst, std::uint32_t seed) {
      std::uint32_t s = seed;
      for (auto& value : dst) {
        s = (s * 1664525U) + 1013904223U;
        const float f =
            static_cast<float>(static_cast<int>((s >> 24U) % 19U) - 9) / 16.0F;
        value = static_cast<std::uint16_t>(
            std::bit_cast<std::uint32_t>(Bf16(f)) >> 16U);
      }
    };
    fill_bf16(w_a, 101U + static_cast<std::uint32_t>(columns));
    fill_bf16(w_b, 202U + static_cast<std::uint32_t>(columns));
    fill_bf16(w_c, 303U + static_cast<std::uint32_t>(columns));
    std::vector<std::uint16_t> inputs(qwen3_asr_hip::kTextMaxBatchSlots *
                                      columns);
    fill_bf16(inputs, 404U + static_cast<std::uint32_t>(columns));

    DeviceArray<std::uint16_t> d_wa(w_a), d_wb(w_b), d_wc(w_c), d_in(inputs);
    DeviceArray<float> ref_a{std::vector<float>(kRowsA)};
    DeviceArray<float> ref_b{std::vector<float>(kRowsB)};
    DeviceArray<float> ref_c{std::vector<float>(kRowsC)};

    std::vector<float> expected_a(qwen3_asr_hip::kTextMaxBatchSlots * kRowsA);
    std::vector<float> expected_b(qwen3_asr_hip::kTextMaxBatchSlots * kRowsB);
    std::vector<float> expected_c(qwen3_asr_hip::kTextMaxBatchSlots * kRowsC);
    for (std::size_t b = 0U; b < qwen3_asr_hip::kTextMaxBatchSlots; ++b) {
      const qwen3_asr_hip::TextDecodeGemvTensor tensors[3]{
          {d_wa.data, ref_a.data, kRowsA},
          {d_wb.data, ref_b.data, kRowsB},
          {d_wc.data, ref_c.data, kRowsC}};
      Check(qwen3_asr_hip::LaunchTextDecodeGemv(
                tensors, 3U, d_in.data + (b * columns), columns, nullptr),
            "batch-1 reference decode GEMV");
      const auto a_row = ref_a.Read();
      const auto b_row = ref_b.Read();
      const auto c_row = ref_c.Read();
      std::copy(a_row.begin(), a_row.end(), expected_a.begin() + (b * kRowsA));
      std::copy(b_row.begin(), b_row.end(), expected_b.begin() + (b * kRowsB));
      std::copy(c_row.begin(), c_row.end(), expected_c.begin() + (b * kRowsC));
    }

    for (std::size_t batch = 2U; batch <= qwen3_asr_hip::kTextMaxBatchSlots;
         ++batch) {
      DeviceArray<float> out_a{std::vector<float>(batch * kRowsA)};
      DeviceArray<float> out_b{std::vector<float>(batch * kRowsB)};
      DeviceArray<float> out_c{std::vector<float>(batch * kRowsC)};
      const qwen3_asr_hip::TextDecodeGemvTensor tensors[3]{
          {d_wa.data, out_a.data, kRowsA},
          {d_wb.data, out_b.data, kRowsB},
          {d_wc.data, out_c.data, kRowsC}};
      Check(qwen3_asr_hip::LaunchTextDecodeGemvBatched(tensors, 3U, d_in.data,
                                                       batch, columns, nullptr),
            "batched decode GEMV launch");
      const auto got_a = out_a.Read();
      const auto got_b = out_b.Read();
      const auto got_c = out_c.Read();
      Check(std::equal(got_a.begin(), got_a.end(), expected_a.begin()) &&
                std::equal(got_b.begin(), got_b.end(), expected_b.begin()) &&
                std::equal(got_c.begin(), got_c.end(), expected_c.begin()),
            "batched decode GEMV must be bit-identical to batch-1");
    }
  }

  // 2. Indirect-position and batched per-slot attention must match eager
  //    attention bit for bit across mixed short (<64) and long (>=64) slots
  //    with distinct per-slot KV pointers, capacities, and a non-zero layer.
  constexpr std::size_t num_layers = 3U, test_layer = 2U, heads = 4U,
                        kv_heads = 2U, width = 128U;
  constexpr std::uint32_t kCapacities[qwen3_asr_hip::kTextMaxBatchSlots] = {
      16U, 32U, 48U, 80U, 96U, 112U, 128U, 160U};
  constexpr std::uint32_t kPositions[qwen3_asr_hip::kTextMaxBatchSlots] = {
      0U, 1U, 15U, 62U, 63U, 64U, 79U, 95U};
  constexpr std::uint32_t kMaxSequence = 96U;
  std::vector<float> q_all(qwen3_asr_hip::kTextMaxBatchSlots * heads * width);
  for (std::size_t i = 0U; i < q_all.size(); ++i) {
    q_all[i] = static_cast<float>(static_cast<int>((i * 7U) % 13U) - 6) / 8.0F;
  }
  DeviceArray<float> d_q(q_all);
  std::vector<std::unique_ptr<DeviceArray<float>>> slot_k_caches;
  std::vector<std::unique_ptr<DeviceArray<float>>> slot_v_caches;
  slot_k_caches.reserve(qwen3_asr_hip::kTextMaxBatchSlots);
  slot_v_caches.reserve(qwen3_asr_hip::kTextMaxBatchSlots);
  qwen3_asr_hip::TextSlotAttentionArgs slot_args{};
  slot_args.slots =
      static_cast<std::uint32_t>(qwen3_asr_hip::kTextMaxBatchSlots);
  std::vector<std::uint16_t> expected_bf16(q_all.size());
  DeviceArray<float> ref_ctx{std::vector<float>(heads * width)};
  DeviceArray<std::uint16_t> ref_bf16{
      std::vector<std::uint16_t>(heads * width)};
  DeviceArray<std::uint32_t> d_pos{std::vector<std::uint32_t>(1U)};

  for (std::size_t s = 0U; s < qwen3_asr_hip::kTextMaxBatchSlots; ++s) {
    const std::size_t cap = kCapacities[s];
    const std::size_t elems = num_layers * kv_heads * cap * width;
    std::vector<float> k_cache(elems);
    std::vector<float> v_cache(elems);
    for (std::size_t i = 0U; i < elems; ++i) {
      k_cache[i] = static_cast<float>(
                       static_cast<int>(((i + (s * 97U)) * 11U) % 17U) - 8) /
                   16.0F;
      v_cache[i] = static_cast<float>(
                       static_cast<int>(((i + (s * 53U)) * 13U) % 19U) - 9) /
                   16.0F;
    }
    slot_k_caches.push_back(std::make_unique<DeviceArray<float>>(k_cache));
    slot_v_caches.push_back(std::make_unique<DeviceArray<float>>(v_cache));
    slot_args.key_caches[s] = slot_k_caches.back()->data;
    slot_args.value_caches[s] = slot_v_caches.back()->data;
    slot_args.positions[s] = kPositions[s];
    slot_args.capacities[s] = static_cast<std::uint32_t>(cap);
    const float* q_slot = d_q.data + (s * heads * width);
    if (!qwen3_asr_hip::LaunchTextDecodeAttention(
            q_slot, slot_args.key_caches[s], slot_args.value_caches[s],
            ref_ctx.data, ref_bf16.data, static_cast<std::uint32_t>(test_layer),
            kPositions[s], static_cast<std::uint32_t>(cap), heads, kv_heads,
            width, nullptr)) {
      qwen3_asr_hip::LaunchTextBatchedAttention(
          q_slot, slot_args.key_caches[s], slot_args.value_caches[s],
          ref_ctx.data, ref_bf16.data, static_cast<std::uint32_t>(test_layer),
          kPositions[s], 1U, static_cast<std::uint32_t>(cap), heads, kv_heads,
          width, nullptr);
    }
    const auto ref = ref_bf16.Read();
    std::copy(ref.begin(), ref.end(),
              expected_bf16.begin() + (s * heads * width));

    Check(hipMemcpy(d_pos.data, &kPositions[s], sizeof(std::uint32_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload indirect position");
    DeviceArray<std::uint16_t> ind_bf16{
        std::vector<std::uint16_t>(heads * width)};
    Check(
        qwen3_asr_hip::LaunchTextDecodeAttentionIndirectPos(
            q_slot, slot_args.key_caches[s], slot_args.value_caches[s],
            ref_ctx.data, ind_bf16.data, static_cast<std::uint32_t>(test_layer),
            d_pos.data, static_cast<std::uint32_t>(cap), 128U, heads, kv_heads,
            width, nullptr),
        "indirect-position decode attention");
    Check(ind_bf16.Read() == ref,
          "indirect-position decode attention must be bit-identical");
  }

  DeviceArray<float> batch_ctx{std::vector<float>(q_all.size())};
  DeviceArray<std::uint16_t> batch_bf16{
      std::vector<std::uint16_t>(q_all.size())};
  Check(qwen3_asr_hip::LaunchTextAttentionBatched(
            d_q.data, batch_ctx.data, batch_bf16.data, slot_args,
            static_cast<std::uint32_t>(test_layer), heads, kv_heads, width,
            kMaxSequence, nullptr),
        "batched decode attention");
  Check(batch_bf16.Read() == expected_bf16,
        "batched per-slot decode attention must be bit-identical");

  // 3. Indirect-position and batched per-slot QK-norm + RoPE + KV write must
  //    match LaunchTextQkNormRoPE bit for bit across distinct slot caches,
  //    capacities, positions, and a non-zero layer.
  constexpr float kRopeTheta = 1000000.0F;
  constexpr float kEps = 1.0e-6F;
  std::vector<float> q_norm_w(width), k_norm_w(width);
  for (std::size_t d = 0U; d < width; ++d) {
    q_norm_w[d] = Bf16(0.75F + (static_cast<float>(d % 9U) * 0.0625F));
    k_norm_w[d] = Bf16(0.5F + (static_cast<float>(d % 11U) * 0.0625F));
  }
  DeviceArray<float> d_qn(q_norm_w), d_kn(k_norm_w);
  std::vector<float> q_in(qwen3_asr_hip::kTextMaxBatchSlots * heads * width);
  std::vector<float> k_in(qwen3_asr_hip::kTextMaxBatchSlots * kv_heads * width);
  std::vector<float> v_in(qwen3_asr_hip::kTextMaxBatchSlots * kv_heads * width);
  for (std::size_t i = 0U; i < q_in.size(); ++i) {
    q_in[i] = static_cast<float>(static_cast<int>((i * 5U) % 19U) - 9) / 8.0F;
  }
  for (std::size_t i = 0U; i < k_in.size(); ++i) {
    k_in[i] = static_cast<float>(static_cast<int>((i * 7U) % 23U) - 11) / 8.0F;
    v_in[i] = static_cast<float>(static_cast<int>((i * 3U) % 17U) - 8) / 8.0F;
  }

  std::vector<float> ref_q_all(q_in.size());
  std::vector<float> ref_k_all(k_in.size());
  std::vector<float> ref_v_all(v_in.size());
  std::vector<std::vector<float>> ref_k_caches(
      qwen3_asr_hip::kTextMaxBatchSlots);
  std::vector<std::vector<float>> ref_v_caches(
      qwen3_asr_hip::kTextMaxBatchSlots);

  for (std::size_t s = 0U; s < qwen3_asr_hip::kTextMaxBatchSlots; ++s) {
    const std::size_t cap = kCapacities[s];
    const std::size_t cache_elems = num_layers * kv_heads * cap * width;
    std::vector<float> init_k(cache_elems, -7.25F);
    std::vector<float> init_v(cache_elems, 3.5F);
    const std::vector<float> q_slice(q_in.begin() + (s * heads * width),
                                     q_in.begin() + ((s + 1U) * heads * width));
    const std::vector<float> k_slice(
        k_in.begin() + (s * kv_heads * width),
        k_in.begin() + ((s + 1U) * kv_heads * width));
    const std::vector<float> v_slice(
        v_in.begin() + (s * kv_heads * width),
        v_in.begin() + ((s + 1U) * kv_heads * width));

    DeviceArray<float> dq_ref(q_slice), dk_ref(k_slice), dv_ref(v_slice);
    DeviceArray<float> dkc_ref(init_k), dvc_ref(init_v);
    Check(
        qwen3_asr_hip::LaunchTextQkNormRoPE(
            dq_ref.data, dk_ref.data, dv_ref.data, d_qn.data, d_kn.data, 1U,
            heads, kv_heads, width, kPositions[s], kRopeTheta, kEps,
            dkc_ref.data, dvc_ref.data, static_cast<std::uint32_t>(test_layer),
            static_cast<std::uint32_t>(cap), nullptr),
        "reference qk-norm rope");
    const auto rq = dq_ref.Read();
    const auto rk = dk_ref.Read();
    const auto rv = dv_ref.Read();
    ref_k_caches[s] = dkc_ref.Read();
    ref_v_caches[s] = dvc_ref.Read();
    std::copy(rq.begin(), rq.end(), ref_q_all.begin() + (s * heads * width));
    std::copy(rk.begin(), rk.end(), ref_k_all.begin() + (s * kv_heads * width));
    std::copy(rv.begin(), rv.end(), ref_v_all.begin() + (s * kv_heads * width));

    Check(hipMemcpy(d_pos.data, &kPositions[s], sizeof(std::uint32_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload indirect rope position");
    DeviceArray<float> dq_ind(q_slice), dk_ind(k_slice), dv_ind(v_slice);
    DeviceArray<float> dkc_ind(init_k), dvc_ind(init_v);
    Check(
        qwen3_asr_hip::LaunchTextQkNormRoPEIndirectPos(
            dq_ind.data, dk_ind.data, dv_ind.data, d_qn.data, d_kn.data, heads,
            kv_heads, width, d_pos.data, kRopeTheta, kEps, dkc_ind.data,
            dvc_ind.data, static_cast<std::uint32_t>(test_layer),
            static_cast<std::uint32_t>(cap), nullptr),
        "indirect-position qk-norm rope");
    Check(dq_ind.Read() == rq && dk_ind.Read() == rk && dv_ind.Read() == rv &&
              dkc_ind.Read() == ref_k_caches[s] &&
              dvc_ind.Read() == ref_v_caches[s],
          "indirect-position qk-norm rope must be bit-identical");
  }

  DeviceArray<float> dq_batch(q_in), dk_batch(k_in), dv_batch(v_in);
  std::vector<std::unique_ptr<DeviceArray<float>>> rope_k_caches;
  std::vector<std::unique_ptr<DeviceArray<float>>> rope_v_caches;
  rope_k_caches.reserve(qwen3_asr_hip::kTextMaxBatchSlots);
  rope_v_caches.reserve(qwen3_asr_hip::kTextMaxBatchSlots);
  qwen3_asr_hip::TextSlotAttentionArgs rope_args{};
  rope_args.slots =
      static_cast<std::uint32_t>(qwen3_asr_hip::kTextMaxBatchSlots);
  for (std::size_t s = 0U; s < qwen3_asr_hip::kTextMaxBatchSlots; ++s) {
    const std::size_t cap = kCapacities[s];
    const std::size_t cache_elems = num_layers * kv_heads * cap * width;
    rope_k_caches.push_back(std::make_unique<DeviceArray<float>>(
        std::vector<float>(cache_elems, -7.25F)));
    rope_v_caches.push_back(std::make_unique<DeviceArray<float>>(
        std::vector<float>(cache_elems, 3.5F)));
    rope_args.key_caches[s] = rope_k_caches.back()->data;
    rope_args.value_caches[s] = rope_v_caches.back()->data;
    rope_args.positions[s] = kPositions[s];
    rope_args.capacities[s] = static_cast<std::uint32_t>(cap);
  }
  Check(qwen3_asr_hip::LaunchTextQkNormRoPEBatched(
            dq_batch.data, dk_batch.data, dv_batch.data, d_qn.data, d_kn.data,
            heads, kv_heads, width, kRopeTheta, kEps, rope_args,
            static_cast<std::uint32_t>(test_layer), nullptr),
        "batched qk-norm rope");
  Check(dq_batch.Read() == ref_q_all && dk_batch.Read() == ref_k_all &&
            dv_batch.Read() == ref_v_all,
        "batched qk-norm rope outputs must be bit-identical");
  for (std::size_t s = 0U; s < qwen3_asr_hip::kTextMaxBatchSlots; ++s) {
    Check(rope_k_caches[s]->Read() == ref_k_caches[s] &&
              rope_v_caches[s]->Read() == ref_v_caches[s],
          "batched qk-norm rope KV writes must be bit-identical per slot");
  }
  std::cout << "PASS bit-exact batched decode GEMV, QK-norm/RoPE, and "
               "attention (B=1..8)\n";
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

template<typename Element>
struct Npy {
  std::vector<Element> values;
  std::vector<std::size_t> shape;
};

template<typename Element>
Npy<Element> ReadNpy(const std::filesystem::path& path,
                     std::string_view descriptor) {
  std::ifstream input(path, std::ios::binary);
  Check(input.good(), "cannot open reference NPY");
  char magic[6]{};
  input.read(magic, sizeof(magic));
  Check(std::string_view(magic, sizeof(magic)) == "\x93NUMPY",
        "invalid NPY magic");
  const int major = input.get();
  (void)input.get();
  const std::size_t header_size = major == 1 ? ReadU16(input) : ReadU32(input);
  std::string header(header_size, '\0');
  input.read(header.data(), static_cast<std::streamsize>(header.size()));
  Check(header.find(std::string("'descr': '") + std::string(descriptor) +
                    "'") != std::string::npos,
        "unexpected reference NPY dtype");
  const std::size_t key = header.find("'shape'");
  const std::size_t open = header.find('(', key);
  const std::size_t close = header.find(')', open);
  Check(key != std::string::npos && open != std::string::npos &&
            close != std::string::npos,
        "cannot parse NPY shape");
  Npy<Element> result;
  std::size_t elements = 1U;
  for (std::size_t position = open + 1U; position < close;) {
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
    Check(end != position, "invalid NPY dimension");
    const std::size_t dimension =
        std::stoull(header.substr(position, end - position));
    Check(dimension == 0U ||
              elements <= std::numeric_limits<std::size_t>::max() / dimension,
          "NPY shape overflow");
    result.shape.push_back(dimension);
    elements *= dimension;
    position = end;
  }
  result.values.resize(elements);
  input.read(reinterpret_cast<char*>(result.values.data()),
             static_cast<std::streamsize>(elements * sizeof(Element)));
  Check(input.gcount() ==
            static_cast<std::streamsize>(elements * sizeof(Element)),
        "reference NPY is truncated");
  return result;
}

struct Quality {
  double cosine;
  double relative_l2;
  float maximum_error;
};

Quality Compare(std::span<const float> actual,
                std::span<const float> reference) {
  Check(actual.size() == reference.size(), "activation sizes differ");
  double dot = 0.0;
  double actual_squared = 0.0;
  double reference_squared = 0.0;
  double error_squared = 0.0;
  float maximum_error = 0.0F;
  for (std::size_t index = 0; index < actual.size(); ++index) {
    const double left = actual[index];
    const double right = reference[index];
    const double difference = left - right;
    dot += left * right;
    actual_squared += left * left;
    reference_squared += right * right;
    error_squared += difference * difference;
    maximum_error =
        std::max(maximum_error, static_cast<float>(std::abs(difference)));
  }
  return {
      .cosine = dot / std::sqrt(actual_squared * reference_squared),
      .relative_l2 = std::sqrt(error_squared / reference_squared),
      .maximum_error = maximum_error,
  };
}

std::uint32_t Argmax(std::span<const float> values) {
  return static_cast<std::uint32_t>(
      std::distance(values.begin(), std::ranges::max_element(values)));
}

double Seconds(std::chrono::steady_clock::time_point start,
               std::chrono::steady_clock::time_point end) {
  return std::chrono::duration<double>(end - start).count();
}

void CheckQuantizedDecodeOps() {
  constexpr std::size_t kCols = 2048U;
  constexpr std::size_t kRowsA = 73U;
  constexpr std::size_t kRowsB = 41U;
  constexpr std::size_t kBatch = 4U;
  constexpr std::size_t kGroupsPerRow =
      kCols / qwen3_asr_hip::kTextQuantGroupSize;

  auto to_bf16 = [](float v) -> std::uint16_t {
    const auto bits = std::bit_cast<std::uint32_t>(Bf16(v));
    return static_cast<std::uint16_t>(bits >> 16U);
  };
  auto from_bf16 = [](std::uint16_t h) -> float {
    return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16U);
  };

  auto make_bf16_matrix = [&](std::size_t rows, std::size_t cols, int seed) {
    std::vector<std::uint16_t> out(rows * cols);
    for (std::size_t r = 0U; r < rows; ++r) {
      for (std::size_t c = 0U; c < cols; ++c) {
        const float v =
            std::sin(static_cast<float>((r * 31U + c * 17U + seed) % 257U) *
                     0.05F) *
            0.75F;
        out[(r * cols) + c] = to_bf16(v);
      }
    }
    return out;
  };

  const std::vector<std::uint16_t> w_a_bf16 =
      make_bf16_matrix(kRowsA, kCols, 3);
  const std::vector<std::uint16_t> w_b_bf16 =
      make_bf16_matrix(kRowsB, kCols, 19);
  const std::vector<std::uint16_t> w_up_bf16 =
      make_bf16_matrix(kRowsA, kCols, 47);
  const std::vector<std::uint16_t> x_bf16 = make_bf16_matrix(kBatch, kCols, 91);

  DeviceArray<std::uint16_t> d_wa(w_a_bf16);
  DeviceArray<std::uint16_t> d_wb(w_b_bf16);
  DeviceArray<std::uint16_t> d_wup(w_up_bf16);
  DeviceArray<std::uint16_t> d_x(x_bf16);

  // Q8_0 quantize + dequantize + grouped GEMV (B=1 vs B=4 bit-exact) + fused
  // SwiGLU
  DeviceArray<std::int8_t> d_qa_q8(std::vector<std::int8_t>(kRowsA * kCols, 0));
  DeviceArray<std::uint16_t> d_sa_q8(
      std::vector<std::uint16_t>(kRowsA * kGroupsPerRow, 0U));
  DeviceArray<std::int8_t> d_qb_q8(std::vector<std::int8_t>(kRowsB * kCols, 0));
  DeviceArray<std::uint16_t> d_sb_q8(
      std::vector<std::uint16_t>(kRowsB * kGroupsPerRow, 0U));
  DeviceArray<std::int8_t> d_qup_q8(
      std::vector<std::int8_t>(kRowsA * kCols, 0));
  DeviceArray<std::uint16_t> d_sup_q8(
      std::vector<std::uint16_t>(kRowsA * kGroupsPerRow, 0U));
  DeviceArray<std::uint16_t> d_deq_a(
      std::vector<std::uint16_t>(kRowsA * kCols, 0U));
  DeviceArray<std::uint16_t> d_deq_b(
      std::vector<std::uint16_t>(kRowsB * kCols, 0U));

  Check(qwen3_asr_hip::LaunchTextQuantizeBf16ToSplitQ8_0(
            d_wa.data, d_qa_q8.data, d_sa_q8.data, kRowsA, kCols, nullptr),
        "quantize Q8_0 A");
  Check(qwen3_asr_hip::LaunchTextQuantizeBf16ToSplitQ8_0(
            d_wb.data, d_qb_q8.data, d_sb_q8.data, kRowsB, kCols, nullptr),
        "quantize Q8_0 B");
  Check(qwen3_asr_hip::LaunchTextQuantizeBf16ToSplitQ8_0(
            d_wup.data, d_qup_q8.data, d_sup_q8.data, kRowsA, kCols, nullptr),
        "quantize Q8_0 Up");
  Check(qwen3_asr_hip::LaunchTextDequantSplitQ8_0ToBf16(
            d_qa_q8.data, d_sa_q8.data, d_deq_a.data, kRowsA, kCols, nullptr),
        "dequant Q8_0 A");
  Check(qwen3_asr_hip::LaunchTextDequantSplitQ8_0ToBf16(
            d_qb_q8.data, d_sb_q8.data, d_deq_b.data, kRowsB, kCols, nullptr),
        "dequant Q8_0 B");

  const std::vector<std::uint16_t> deq_a_q8 = d_deq_a.Read();
  float max_q8_deq_err = 0.0F;
  for (std::size_t i = 0U; i < deq_a_q8.size(); ++i) {
    max_q8_deq_err =
        std::max(max_q8_deq_err,
                 std::fabs(from_bf16(deq_a_q8[i]) - from_bf16(w_a_bf16[i])));
  }
  Check(max_q8_deq_err < 0.02F, "Q8_0 dequant round-trip error too large");

  DeviceArray<float> d_out_a_b(std::vector<float>(kBatch * kRowsA, 0.0F));
  DeviceArray<float> d_out_b_b(std::vector<float>(kBatch * kRowsB, 0.0F));
  DeviceArray<float> d_out_a_1(std::vector<float>(kRowsA, 0.0F));
  DeviceArray<float> d_out_b_1(std::vector<float>(kRowsB, 0.0F));
  DeviceArray<float> d_ref_a_b(std::vector<float>(kBatch * kRowsA, 0.0F));
  DeviceArray<float> d_ref_b_b(std::vector<float>(kBatch * kRowsB, 0.0F));

  const qwen3_asr_hip::TextQ8_0GemvTensor q8_batch_t[2]{
      {.qs = d_qa_q8.data,
       .scales_fp16 = d_sa_q8.data,
       .output = d_out_a_b.data,
       .rows = kRowsA},
      {.qs = d_qb_q8.data,
       .scales_fp16 = d_sb_q8.data,
       .output = d_out_b_b.data,
       .rows = kRowsB}};
  Check(qwen3_asr_hip::LaunchTextQ8_0DecodeGemvBatched(q8_batch_t, 2U, d_x.data,
                                                       kBatch, kCols, nullptr),
        "Q8_0 batched GEMV");
  const qwen3_asr_hip::TextDecodeGemvTensor bf16_ref_t[2]{
      {.weights_bfloat16 = d_deq_a.data,
       .output = d_ref_a_b.data,
       .rows = kRowsA},
      {.weights_bfloat16 = d_deq_b.data,
       .output = d_ref_b_b.data,
       .rows = kRowsB}};
  Check(qwen3_asr_hip::LaunchTextDecodeGemvBatched(bf16_ref_t, 2U, d_x.data,
                                                   kBatch, kCols, nullptr),
        "BF16 reference GEMV for Q8_0");

  const std::vector<float> out_a_b = d_out_a_b.Read();
  const std::vector<float> out_b_b = d_out_b_b.Read();
  const std::vector<float> ref_a_b = d_ref_a_b.Read();
  const std::vector<float> ref_b_b = d_ref_b_b.Read();
  float max_q8_err = 0.0F;
  for (std::size_t b = 0U; b < kBatch; ++b) {
    const qwen3_asr_hip::TextQ8_0GemvTensor q8_one_t[2]{
        {.qs = d_qa_q8.data,
         .scales_fp16 = d_sa_q8.data,
         .output = d_out_a_1.data,
         .rows = kRowsA},
        {.qs = d_qb_q8.data,
         .scales_fp16 = d_sb_q8.data,
         .output = d_out_b_1.data,
         .rows = kRowsB}};
    Check(qwen3_asr_hip::LaunchTextQ8_0DecodeGemvBatched(
              q8_one_t, 2U, d_x.data + (b * kCols), 1U, kCols, nullptr),
          "Q8_0 B=1 GEMV");
    const std::vector<float> one_a = d_out_a_1.Read();
    const std::vector<float> one_b = d_out_b_1.Read();
    for (std::size_t r = 0U; r < kRowsA; ++r) {
      Check(std::bit_cast<std::uint32_t>(one_a[r]) ==
                std::bit_cast<std::uint32_t>(out_a_b[(b * kRowsA) + r]),
            "Q8_0 B=1 vs B=4 must be bit-identical (A)");
      const float err = std::fabs(one_a[r] - ref_a_b[(b * kRowsA) + r]);
      max_q8_err = std::max(max_q8_err, err);
      const float tol =
          std::max(0.05F, 0.005F * std::fabs(ref_a_b[(b * kRowsA) + r]));
      if (err > tol) {
        std::cerr << "Q8_0 mismatch A b=" << b << " r=" << r
                  << " got=" << one_a[r] << " ref=" << ref_a_b[(b * kRowsA) + r]
                  << " err=" << err << " tol=" << tol << '\n';
        Fail("Q8_0 GEMV diverged from dequantized BF16 reference (A)");
      }
    }
    for (std::size_t r = 0U; r < kRowsB; ++r) {
      Check(std::bit_cast<std::uint32_t>(one_b[r]) ==
                std::bit_cast<std::uint32_t>(out_b_b[(b * kRowsB) + r]),
            "Q8_0 B=1 vs B=4 must be bit-identical (B)");
      const float err = std::fabs(one_b[r] - ref_b_b[(b * kRowsB) + r]);
      max_q8_err = std::max(max_q8_err, err);
      const float tol =
          std::max(0.05F, 0.005F * std::fabs(ref_b_b[(b * kRowsB) + r]));
      if (err > tol) {
        std::cerr << "Q8_0 mismatch B b=" << b << " r=" << r
                  << " got=" << one_b[r] << " ref=" << ref_b_b[(b * kRowsB) + r]
                  << " err=" << err << " tol=" << tol << '\n';
        Fail("Q8_0 GEMV diverged from dequantized BF16 reference (B)");
      }
    }
  }

  // Q8_0 fused SwiGLU vs unfused Q8_0 gate/up + LaunchTextSwiGLU
  DeviceArray<std::uint16_t> d_swi_b(
      std::vector<std::uint16_t>(kBatch * kRowsA, 0U));
  DeviceArray<std::uint16_t> d_swi_1(std::vector<std::uint16_t>(kRowsA, 0U));
  DeviceArray<float> d_up_b(std::vector<float>(kBatch * kRowsA, 0.0F));
  DeviceArray<std::uint16_t> d_swi_ref(
      std::vector<std::uint16_t>(kBatch * kRowsA, 0U));
  Check(qwen3_asr_hip::LaunchTextQ8_0DecodeSwiGluGemv(
            d_qa_q8.data, d_sa_q8.data, d_qup_q8.data, d_sup_q8.data, d_x.data,
            d_swi_b.data, kBatch, kRowsA, kCols, nullptr),
        "Q8_0 batched SwiGLU");
  const qwen3_asr_hip::TextQ8_0GemvTensor q8_up_t{.qs = d_qup_q8.data,
                                                  .scales_fp16 = d_sup_q8.data,
                                                  .output = d_up_b.data,
                                                  .rows = kRowsA};
  Check(qwen3_asr_hip::LaunchTextQ8_0DecodeGemvBatched(&q8_up_t, 1U, d_x.data,
                                                       kBatch, kCols, nullptr),
        "Q8_0 unfused Up");
  qwen3_asr_hip::LaunchTextSwiGLU(d_out_a_b.data, d_up_b.data, d_swi_ref.data,
                                  kBatch * kRowsA, nullptr);
  const std::vector<std::uint16_t> swi_b = d_swi_b.Read();
  const std::vector<std::uint16_t> swi_ref = d_swi_ref.Read();
  Check(swi_b == swi_ref, "Q8_0 fused SwiGLU must match unfused bit-for-bit");
  Check(qwen3_asr_hip::LaunchTextQ8_0DecodeSwiGluGemv(
            d_qa_q8.data, d_sa_q8.data, d_qup_q8.data, d_sup_q8.data, d_x.data,
            d_swi_1.data, 1U, kRowsA, kCols, nullptr),
        "Q8_0 B=1 SwiGLU");
  const std::vector<std::uint16_t> swi_1 = d_swi_1.Read();
  for (std::size_t r = 0U; r < kRowsA; ++r) {
    Check(swi_1[r] == swi_b[r],
          "Q8_0 SwiGLU B=1 vs B=4 must match bit-for-bit");
  }

  // Q4_1 quantize + dequantize + grouped GEMV (B=1 vs B=4 bit-exact) + fused
  // SwiGLU
  DeviceArray<std::uint8_t> d_qa_q4(
      std::vector<std::uint8_t>(kRowsA * (kCols / 2U), 0U));
  DeviceArray<std::uint32_t> d_sa_q4(
      std::vector<std::uint32_t>(kRowsA * kGroupsPerRow, 0U));
  DeviceArray<std::uint8_t> d_qb_q4(
      std::vector<std::uint8_t>(kRowsB * (kCols / 2U), 0U));
  DeviceArray<std::uint32_t> d_sb_q4(
      std::vector<std::uint32_t>(kRowsB * kGroupsPerRow, 0U));
  DeviceArray<std::uint8_t> d_qup_q4(
      std::vector<std::uint8_t>(kRowsA * (kCols / 2U), 0U));
  DeviceArray<std::uint32_t> d_sup_q4(
      std::vector<std::uint32_t>(kRowsA * kGroupsPerRow, 0U));

  Check(qwen3_asr_hip::LaunchTextQuantizeBf16ToSplitQ4_1(
            d_wa.data, d_qa_q4.data, d_sa_q4.data, kRowsA, kCols, nullptr),
        "quantize Q4_1 A");
  Check(qwen3_asr_hip::LaunchTextQuantizeBf16ToSplitQ4_1(
            d_wb.data, d_qb_q4.data, d_sb_q4.data, kRowsB, kCols, nullptr),
        "quantize Q4_1 B");
  Check(qwen3_asr_hip::LaunchTextQuantizeBf16ToSplitQ4_1(
            d_wup.data, d_qup_q4.data, d_sup_q4.data, kRowsA, kCols, nullptr),
        "quantize Q4_1 Up");
  Check(qwen3_asr_hip::LaunchTextDequantSplitQ4_1ToBf16(
            d_qa_q4.data, d_sa_q4.data, d_deq_a.data, kRowsA, kCols, nullptr),
        "dequant Q4_1 A");
  Check(qwen3_asr_hip::LaunchTextDequantSplitQ4_1ToBf16(
            d_qb_q4.data, d_sb_q4.data, d_deq_b.data, kRowsB, kCols, nullptr),
        "dequant Q4_1 B");

  const qwen3_asr_hip::TextQ4_1GemvTensor q4_batch_t[2]{
      {.qs = d_qa_q4.data,
       .scales_mins_half2 = d_sa_q4.data,
       .output = d_out_a_b.data,
       .rows = kRowsA},
      {.qs = d_qb_q4.data,
       .scales_mins_half2 = d_sb_q4.data,
       .output = d_out_b_b.data,
       .rows = kRowsB}};
  Check(qwen3_asr_hip::LaunchTextQ4_1DecodeGemvBatched(q4_batch_t, 2U, d_x.data,
                                                       kBatch, kCols, nullptr),
        "Q4_1 batched GEMV");
  Check(qwen3_asr_hip::LaunchTextDecodeGemvBatched(bf16_ref_t, 2U, d_x.data,
                                                   kBatch, kCols, nullptr),
        "BF16 reference GEMV for Q4_1");

  const std::vector<float> q4_a_b = d_out_a_b.Read();
  const std::vector<float> q4_b_b = d_out_b_b.Read();
  const std::vector<float> q4_ref_a = d_ref_a_b.Read();
  const std::vector<float> q4_ref_b = d_ref_b_b.Read();
  float max_q4_err = 0.0F;
  for (std::size_t b = 0U; b < kBatch; ++b) {
    const qwen3_asr_hip::TextQ4_1GemvTensor q4_one_t[2]{
        {.qs = d_qa_q4.data,
         .scales_mins_half2 = d_sa_q4.data,
         .output = d_out_a_1.data,
         .rows = kRowsA},
        {.qs = d_qb_q4.data,
         .scales_mins_half2 = d_sb_q4.data,
         .output = d_out_b_1.data,
         .rows = kRowsB}};
    Check(qwen3_asr_hip::LaunchTextQ4_1DecodeGemvBatched(
              q4_one_t, 2U, d_x.data + (b * kCols), 1U, kCols, nullptr),
          "Q4_1 B=1 GEMV");
    const std::vector<float> one_a = d_out_a_1.Read();
    const std::vector<float> one_b = d_out_b_1.Read();
    for (std::size_t r = 0U; r < kRowsA; ++r) {
      Check(std::bit_cast<std::uint32_t>(one_a[r]) ==
                std::bit_cast<std::uint32_t>(q4_a_b[(b * kRowsA) + r]),
            "Q4_1 B=1 vs B=4 must be bit-identical (A)");
      const float err = std::fabs(one_a[r] - q4_ref_a[(b * kRowsA) + r]);
      max_q4_err = std::max(max_q4_err, err);
      const float tol =
          std::max(0.05F, 0.005F * std::fabs(q4_ref_a[(b * kRowsA) + r]));
      if (err > tol) {
        std::cerr << "Q4_1 mismatch A b=" << b << " r=" << r
                  << " got=" << one_a[r]
                  << " ref=" << q4_ref_a[(b * kRowsA) + r] << " err=" << err
                  << " tol=" << tol << '\n';
        Fail("Q4_1 GEMV diverged from dequantized BF16 reference (A)");
      }
    }
    for (std::size_t r = 0U; r < kRowsB; ++r) {
      Check(std::bit_cast<std::uint32_t>(one_b[r]) ==
                std::bit_cast<std::uint32_t>(q4_b_b[(b * kRowsB) + r]),
            "Q4_1 B=1 vs B=4 must be bit-identical (B)");
      const float err = std::fabs(one_b[r] - q4_ref_b[(b * kRowsB) + r]);
      max_q4_err = std::max(max_q4_err, err);
      const float tol =
          std::max(0.05F, 0.005F * std::fabs(q4_ref_b[(b * kRowsB) + r]));
      if (err > tol) {
        std::cerr << "Q4_1 mismatch B b=" << b << " r=" << r
                  << " got=" << one_b[r]
                  << " ref=" << q4_ref_b[(b * kRowsB) + r] << " err=" << err
                  << " tol=" << tol << '\n';
        Fail("Q4_1 GEMV diverged from dequantized BF16 reference (B)");
      }
    }
  }

  Check(qwen3_asr_hip::LaunchTextQ4_1DecodeSwiGluGemv(
            d_qa_q4.data, d_sa_q4.data, d_qup_q4.data, d_sup_q4.data, d_x.data,
            d_swi_b.data, kBatch, kRowsA, kCols, nullptr),
        "Q4_1 batched SwiGLU");
  const qwen3_asr_hip::TextQ4_1GemvTensor q4_up_t{
      .qs = d_qup_q4.data,
      .scales_mins_half2 = d_sup_q4.data,
      .output = d_up_b.data,
      .rows = kRowsA};
  Check(qwen3_asr_hip::LaunchTextQ4_1DecodeGemvBatched(&q4_up_t, 1U, d_x.data,
                                                       kBatch, kCols, nullptr),
        "Q4_1 unfused Up");
  qwen3_asr_hip::LaunchTextSwiGLU(d_out_a_b.data, d_up_b.data, d_swi_ref.data,
                                  kBatch * kRowsA, nullptr);
  Check(d_swi_b.Read() == d_swi_ref.Read(),
        "Q4_1 fused SwiGLU must match unfused bit-for-bit");
  Check(qwen3_asr_hip::LaunchTextQ4_1DecodeSwiGluGemv(
            d_qa_q4.data, d_sa_q4.data, d_qup_q4.data, d_sup_q4.data, d_x.data,
            d_swi_1.data, 1U, kRowsA, kCols, nullptr),
        "Q4_1 B=1 SwiGLU");
  const std::vector<std::uint16_t> q4_swi_1 = d_swi_1.Read();
  const std::vector<std::uint16_t> q4_swi_b = d_swi_b.Read();
  for (std::size_t r = 0U; r < kRowsA; ++r) {
    Check(q4_swi_1[r] == q4_swi_b[r],
          "Q4_1 SwiGLU B=1 vs B=4 must match bit-for-bit");
  }
  std::cout << "PASS Q8_0 and Q4_1 split-scale quantize/dequant/GEMV/SwiGLU "
               "(B=1 vs B=4 bit-exact)\n";
}

void CheckQuantizedPrefillWmma() {
  auto bf16_to_f32 = [](std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
  };
  auto f32_to_bf16 = [](float v) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
  };
  auto run_case = [&](std::size_t batch, std::size_t rows, std::size_t cols,
                      const char* label) {
    const std::size_t groups = cols / qwen3_asr_hip::kTextQuantGroupSize;
    auto make_mat = [&](std::size_t r, std::size_t c, int seed) {
      std::vector<std::uint16_t> out(r * c);
      for (std::size_t i = 0U; i < r * c; ++i) {
        const float v =
            0.35F * std::sin(static_cast<float>((i * 7U) + seed) * 0.013F) +
            0.2F * std::cos(static_cast<float>((i * 3U) + seed) * 0.029F);
        out[i] = f32_to_bf16(v);
      }
      return out;
    };
    const std::vector<std::uint16_t> w_gate = make_mat(rows, cols, 11);
    const std::vector<std::uint16_t> w_up = make_mat(rows, cols, 37);
    const std::vector<std::uint16_t> x = make_mat(batch, cols, 73);
    DeviceArray<std::uint16_t> d_wg(w_gate);
    DeviceArray<std::uint16_t> d_wu(w_up);
    DeviceArray<std::uint16_t> d_x(x);

    DeviceArray<std::int8_t> d_qg_q8(std::vector<std::int8_t>(rows * cols, 0));
    DeviceArray<std::uint16_t> d_sg_q8(
        std::vector<std::uint16_t>(rows * groups, 0U));
    DeviceArray<std::int8_t> d_qu_q8(std::vector<std::int8_t>(rows * cols, 0));
    DeviceArray<std::uint16_t> d_su_q8(
        std::vector<std::uint16_t>(rows * groups, 0U));
    DeviceArray<std::uint16_t> d_deq(
        std::vector<std::uint16_t>(rows * cols, 0U));
    DeviceArray<float> d_out_g(std::vector<float>(batch * rows, 0.0F));
    DeviceArray<float> d_out_u(std::vector<float>(batch * rows, 0.0F));
    DeviceArray<std::uint16_t> d_swi(
        std::vector<std::uint16_t>(batch * rows, 0U));
    DeviceArray<std::uint16_t> d_swi_ref(
        std::vector<std::uint16_t>(batch * rows, 0U));

    Check(qwen3_asr_hip::LaunchTextQuantizeBf16ToSplitQ8_0(
              d_wg.data, d_qg_q8.data, d_sg_q8.data, rows, cols, nullptr),
          "prefill quantize Q8_0 gate");
    Check(qwen3_asr_hip::LaunchTextQuantizeBf16ToSplitQ8_0(
              d_wu.data, d_qu_q8.data, d_su_q8.data, rows, cols, nullptr),
          "prefill quantize Q8_0 up");
    Check(qwen3_asr_hip::LaunchTextDequantSplitQ8_0ToBf16(
              d_qg_q8.data, d_sg_q8.data, d_deq.data, rows, cols, nullptr),
          "prefill dequant Q8_0 gate");
    Check(qwen3_asr_hip::LaunchTextQ8_0PrefillGemm(d_qg_q8.data, d_sg_q8.data,
                                                   d_x.data, d_out_g.data,
                                                   batch, rows, cols, nullptr),
          "Q8_0 prefill GEMM gate");
    Check(qwen3_asr_hip::LaunchTextQ8_0PrefillGemm(d_qu_q8.data, d_su_q8.data,
                                                   d_x.data, d_out_u.data,
                                                   batch, rows, cols, nullptr),
          "Q8_0 prefill GEMM up");
    Check(qwen3_asr_hip::LaunchTextQ8_0PrefillSwiGluGemm(
              d_qg_q8.data, d_sg_q8.data, d_qu_q8.data, d_su_q8.data, d_x.data,
              d_swi.data, batch, rows, cols, nullptr),
          "Q8_0 prefill paired SwiGLU");
    qwen3_asr_hip::LaunchTextSwiGLU(d_out_g.data, d_out_u.data, d_swi_ref.data,
                                    batch * rows, nullptr);
    Check(d_swi.Read() == d_swi_ref.Read(),
          "Q8_0 paired prefill SwiGLU must match unfused bit-for-bit");

    const std::vector<std::uint16_t> deq_q8 = d_deq.Read();
    const std::vector<float> got_q8 = d_out_g.Read();
    for (std::size_t t = 0U; t < batch;
         t += std::max<std::size_t>(1U, batch / 9U)) {
      for (std::size_t r = 0U; r < rows;
           r += std::max<std::size_t>(1U, rows / 17U)) {
        float ref = 0.0F;
        for (std::size_t k = 0U; k < cols; ++k) {
          ref += bf16_to_f32(x[(t * cols) + k]) *
                 bf16_to_f32(deq_q8[(r * cols) + k]);
        }
        const float got = got_q8[(t * rows) + r];
        const float tol = std::max(0.02F, 0.002F * std::fabs(ref));
        if (std::fabs(got - ref) > tol) {
          std::cerr << "Q8_0 prefill mismatch (" << label << ") t=" << t
                    << " r=" << r << " got=" << got << " ref=" << ref << '\n';
          Fail("Q8_0 WMMA prefill GEMM diverged from BF16 reference");
        }
      }
    }

    DeviceArray<std::uint8_t> d_qg_q4(
        std::vector<std::uint8_t>(rows * (cols / 2U), 0U));
    DeviceArray<std::uint32_t> d_sg_q4(
        std::vector<std::uint32_t>(rows * groups, 0U));
    DeviceArray<std::uint8_t> d_qu_q4(
        std::vector<std::uint8_t>(rows * (cols / 2U), 0U));
    DeviceArray<std::uint32_t> d_su_q4(
        std::vector<std::uint32_t>(rows * groups, 0U));
    Check(qwen3_asr_hip::LaunchTextQuantizeBf16ToSplitQ4_1(
              d_wg.data, d_qg_q4.data, d_sg_q4.data, rows, cols, nullptr),
          "prefill quantize Q4_1 gate");
    Check(qwen3_asr_hip::LaunchTextQuantizeBf16ToSplitQ4_1(
              d_wu.data, d_qu_q4.data, d_su_q4.data, rows, cols, nullptr),
          "prefill quantize Q4_1 up");
    Check(qwen3_asr_hip::LaunchTextDequantSplitQ4_1ToBf16(
              d_qg_q4.data, d_sg_q4.data, d_deq.data, rows, cols, nullptr),
          "prefill dequant Q4_1 gate");
    Check(qwen3_asr_hip::LaunchTextQ4_1PrefillGemm(d_qg_q4.data, d_sg_q4.data,
                                                   d_x.data, d_out_g.data,
                                                   batch, rows, cols, nullptr),
          "Q4_1 prefill GEMM gate");
    Check(qwen3_asr_hip::LaunchTextQ4_1PrefillGemm(d_qu_q4.data, d_su_q4.data,
                                                   d_x.data, d_out_u.data,
                                                   batch, rows, cols, nullptr),
          "Q4_1 prefill GEMM up");
    Check(qwen3_asr_hip::LaunchTextQ4_1PrefillSwiGluGemm(
              d_qg_q4.data, d_sg_q4.data, d_qu_q4.data, d_su_q4.data, d_x.data,
              d_swi.data, batch, rows, cols, nullptr),
          "Q4_1 prefill paired SwiGLU");
    qwen3_asr_hip::LaunchTextSwiGLU(d_out_g.data, d_out_u.data, d_swi_ref.data,
                                    batch * rows, nullptr);
    Check(d_swi.Read() == d_swi_ref.Read(),
          "Q4_1 paired prefill SwiGLU must match unfused bit-for-bit");

    const std::vector<std::uint16_t> deq_q4 = d_deq.Read();
    const std::vector<float> got_q4 = d_out_g.Read();
    for (std::size_t t = 0U; t < batch;
         t += std::max<std::size_t>(1U, batch / 9U)) {
      for (std::size_t r = 0U; r < rows;
           r += std::max<std::size_t>(1U, rows / 17U)) {
        float ref = 0.0F;
        for (std::size_t k = 0U; k < cols; ++k) {
          ref += bf16_to_f32(x[(t * cols) + k]) *
                 bf16_to_f32(deq_q4[(r * cols) + k]);
        }
        const float got = got_q4[(t * rows) + r];
        const float tol = std::max(0.02F, 0.002F * std::fabs(ref));
        if (std::fabs(got - ref) > tol) {
          std::cerr << "Q4_1 prefill mismatch (" << label << ") t=" << t
                    << " r=" << r << " got=" << got << " ref=" << ref << '\n';
          Fail("Q4_1 WMMA prefill GEMM diverged from BF16 reference");
        }
      }
    }
  };

  run_case(37U, 135U, 96U, "BN=32 odd-groups");
  run_case(205U, 1088U, 128U, "BN=64 large-batch");
  std::cout << "PASS Q8_0 and Q4_1 fused WMMA prefill GEMM & paired SwiGLU "
               "(BN=32 & BN=64 bit-exact SwiGLU)\n";
}

}  // namespace

int main() {
  CheckArgmax();
  CheckAttention();
  CheckBatchedOps();
  CheckQuantizedDecodeOps();
  CheckQuantizedPrefillWmma();
  const char* configured_model = std::getenv("QWEN3_ASR_MODEL_ROOT");
  const std::filesystem::path model_root =
      configured_model != nullptr ? configured_model
                                  : "/var/llms/huggingface/hub/"
                                    "models--Qwen--Qwen3-ASR-1.7B/snapshots/"
                                    "7278e1e70fe206f11671096ffdd38061171dd6e5";
  const char* configured_artifacts = std::getenv("QWEN3_ASR_ARTIFACTS");
  const std::filesystem::path artifacts =
      configured_artifacts != nullptr ? configured_artifacts
                                      : "/home/fbozzo/projects/strix-halo.cpp/"
                                        "artifacts/qwen3_asr/official";
  if (!std::filesystem::is_regular_file(model_root / "config.json") ||
      !std::filesystem::is_regular_file(artifacts / "prompt_ids.npy") ||
      !std::filesystem::is_regular_file(artifacts / "audio_final.npy") ||
      !std::filesystem::is_regular_file(artifacts /
                                        "text_layer0_prefill.npy") ||
      !std::filesystem::is_regular_file(artifacts / "prefill_logits.npy")) {
    std::cerr << "SKIP qwen3_asr_text_decoder_hip_test: model or artifacts "
                 "unavailable\n";
    return 77;
  }

  const Npy<std::int32_t> prompt_i32 =
      ReadNpy<std::int32_t>(artifacts / "prompt_ids.npy", "<i4");
  const Npy<float> audio = ReadNpy<float>(artifacts / "audio_final.npy", "<f4");
  const Npy<float> expected_layer0 =
      ReadNpy<float>(artifacts / "text_layer0_prefill.npy", "<f4");
  const Npy<float> expected_logits =
      ReadNpy<float>(artifacts / "prefill_logits.npy", "<f4");
  const Npy<std::int32_t> expected_generated =
      ReadNpy<std::int32_t>(artifacts / "generated_ids.npy", "<i4");
  Check(prompt_i32.shape == std::vector<std::size_t>({1, 211}),
        "prompt fixture shape changed");
  Check(audio.shape == std::vector<std::size_t>({196, 2048}),
        "audio fixture shape changed");
  Check(expected_layer0.shape == std::vector<std::size_t>({1, 211, 2048}),
        "text layer-0 fixture shape changed");
  Check(expected_logits.shape == std::vector<std::size_t>({151936}),
        "prefill-logit fixture shape changed");

  std::vector<std::uint32_t> prompt;
  prompt.reserve(prompt_i32.values.size());
  for (const std::int32_t id : prompt_i32.values) {
    prompt.push_back(static_cast<std::uint32_t>(id));
  }

  std::string error;
  const auto load_start = std::chrono::steady_clock::now();
  auto runtime = qwen3_asr_hip::TextDecoderHipRuntime::Create(
      model_root.string(), 512U, &error);
  const auto load_end = std::chrono::steady_clock::now();
  Check(runtime != nullptr, error);

  qwen3_asr_hip::TextDecoderTrace trace;
  const auto prefill_start = std::chrono::steady_clock::now();
  Check(runtime->Prefill(prompt, audio.values, audio.shape[0], &trace, &error),
        error);
  const auto prefill_end = std::chrono::steady_clock::now();
  const Quality layer0 = Compare(trace.layer0, expected_layer0.values);
  const Quality logits = Compare(trace.logits, expected_logits.values);
  std::cout << std::defaultfloat << std::setprecision(6)
            << "qwen3_asr_text_layer0 cosine=" << layer0.cosine
            << " relL2=" << layer0.relative_l2
            << " max_abs=" << layer0.maximum_error << '\n';
  std::cout << std::defaultfloat << std::setprecision(6)
            << "qwen3_asr_prefill_logits cosine=" << logits.cosine
            << " relL2=" << logits.relative_l2
            << " max_abs=" << logits.maximum_error
            << " native_argmax=" << Argmax(trace.logits)
            << " official_argmax=" << Argmax(expected_logits.values) << '\n';
  Check(layer0.cosine > 0.995 && layer0.relative_l2 < 0.1,
        "native text layer 0 diverges from official reference");
  Check(logits.cosine > 0.99 && logits.relative_l2 < 0.15,
        "native prefill logits diverge from official reference");
  Check(Argmax(trace.logits) == Argmax(expected_logits.values),
        "native prefill chose a different first token");

  std::vector<std::uint32_t> generated;
  const auto generate_start = std::chrono::steady_clock::now();
  Check(runtime->Generate(prompt, audio.values, audio.shape[0], 128U,
                          &generated, &error),
        error);
  const auto generate_end = std::chrono::steady_clock::now();
  const std::size_t common =
      std::min(generated.size(), expected_generated.values.size());
  std::size_t first_difference = common;
  for (std::size_t index = 0; index < common; ++index) {
    if (generated[index] !=
        static_cast<std::uint32_t>(expected_generated.values[index])) {
      first_difference = index;
      break;
    }
  }
  if (generated.size() != expected_generated.values.size() ||
      first_difference != common) {
    std::cerr << "generation mismatch native_count=" << generated.size()
              << " official_count=" << expected_generated.values.size()
              << " first_difference=" << first_difference << '\n';
    const std::size_t begin =
        first_difference > 3U ? first_difference - 3U : 0U;
    const std::size_t end =
        std::min(std::max(generated.size(), expected_generated.values.size()),
                 first_difference + 8U);
    for (std::size_t index = begin; index < end; ++index) {
      std::cerr << "  token[" << index << "] native=";
      if (index < generated.size()) {
        std::cerr << generated[index];
      } else {
        std::cerr << "<end>";
      }
      std::cerr << " official=";
      if (index < expected_generated.values.size()) {
        std::cerr << expected_generated.values[index];
      } else {
        std::cerr << "<end>";
      }
      std::cerr << '\n';
    }
  }
  Check(generated.size() == expected_generated.values.size(),
        "native generated-token count differs");
  Check(first_difference == common,
        "native generated token differs from official reference");
  qwen3_asr::Tokenizer tokenizer;
  Check(qwen3_asr::Tokenizer::Load(model_root, &tokenizer, &error), error);
  const std::string native_decoded = tokenizer.Decode(generated, true);
  const qwen3_asr::Transcription transcription =
      qwen3_asr::ParseTranscription(native_decoded, std::nullopt);
  Check(transcription.language == "English",
        "native generated language differs from official reference");
  Check(transcription.text ==
            "Uh huh. Oh yeah, yeah. He wasn't even that big when I started "
            "listening to him, but and his solo music didn't do overly well, "
            "but he did very well when he started writing for other people.",
        "native decoded transcript differs from official reference");

  std::cout << "PASS qwen3_asr_text_decoder_hip_test load_s="
            << Seconds(load_start, load_end)
            << " prefill_s=" << Seconds(prefill_start, prefill_end)
            << " generate_s=" << Seconds(generate_start, generate_end)
            << " generated_tokens=" << generated.size() << " transcript=\""
            << transcription.text << "\"\n";
  return 0;
}
