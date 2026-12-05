#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/families/qwen/kernels/ops.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/runtime/hip/hip_utils.hpp"
#include "tests/models/qwen/hip/support/device.hpp"
#include "tests/models/qwen/hip/support/device_buffer.hpp"
#include "tests/models/qwen/support/synthetic_weights.hpp"
#include "tests/support/test_common.hpp"

namespace {

using gufo::hip::QwenExecutionPolicy;
using gufo::hip::QwenGpuArena;
using gufo::hip::QwenKvCacheStorage;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

QwenExecutionPolicy Fp16Policy() {
  return QwenExecutionPolicy::Production();
}

QwenExecutionPolicy Fp32Policy() {
  auto policy = QwenExecutionPolicy::Production();
  policy.kv_cache_storage = QwenKvCacheStorage::kFp32;
  return policy;
}

gufo::core::ModelConfig ProductionQwen27BConfig() {
  gufo::core::ModelConfig config;
  config.model_name = "qwen3.8-27b";
  config.num_layers = 64;
  config.hidden_size = 5120;
  config.intermediate_size = 17408;
  config.num_attention_heads = 24;
  config.num_key_value_heads = 4;
  config.head_dim = 256;
  config.vocab_size = 248320;
  config.context_length = 262144;
  config.full_attention_interval = 4;
  config.mtp_num_layers = 1;
  config.ssm_conv_kernel = 4;
  config.ssm_state_size = 128;
  config.ssm_group_count = 16;
  config.ssm_time_step_rank = 48;
  config.ssm_inner_size = 6144;
  config.rotary_dim = 64;
  config.rope_theta = 10000000.0F;
  return config;
}

// Verification must preserve every scalar attention bit across the online,
// split-K, shared-KV and wave64 routes, including a single-row scratch
// fallback. Even KV head counts reach the wave64 kernel from 512 tokens;
// four KV heads is the production 27B shape (24 query heads of 256).
void TestCausalDecodeRows(unsigned kv_heads, unsigned rows = 8) {
  using gufo::test::DeviceBuffer;
  constexpr unsigned dim = 256, context = 65544, layer = 1;
  const unsigned heads = 6 * kv_heads, width = heads * dim;
  const std::size_t cache_size = std::size_t{2} * context * kv_heads * dim;
  std::vector<float> query(rows * width), gate(query.size()), cache(cache_size);
  std::vector<__half> cache_half(cache_size);
  for (std::size_t i = 0; i < query.size(); ++i) {
    query[i] = 0.3F * std::sin(static_cast<float>(i) * 0.073F);
    gate[i] = std::cos(static_cast<float>(i) * 0.019F);
  }
  for (std::size_t i = 0; i < cache.size(); ++i) {
    cache[i] = 0.4F * std::sin(static_cast<float>(i) * 0.011F);
    cache_half[i] = __float2half(cache[i]);
  }
  DeviceBuffer<float> q(query), g(gate), kv(cache), expected(query.size()),
      actual(query.size());
  DeviceBuffer<__half> kv_half(cache_half);
  const auto row_scratch =
      gufo::hip::detail::DecodeAttentionScratchElements(heads, dim);
  DeviceBuffer<float> scratch(rows * row_scratch);
  for (bool fp16 : {false, true}) {
    for (bool gated : {false, true}) {
      for (unsigned batch : {1U, 2U, 3U, rows}) {
        for (unsigned start : {0U, 17U, 120U, 124U, 127U, 128U, 504U, 508U,
                               511U, 512U, 8192U, 32768U, 65536U}) {
          float* const cache32 = fp16 ? nullptr : kv.data();
          void* const cache16 = fp16 ? kv_half.data() : nullptr;
          for (unsigned row = 0; row < batch; ++row) {
            gufo::hip::LaunchAttention(q.data() + row * width, nullptr, nullptr,
                                       gated ? g.data() + row * width : nullptr,
                                       cache32, cache32, cache16, cache16,
                                       expected.data() + row * width, layer,
                                       start + row, context, heads, kv_heads,
                                       dim, nullptr, scratch.data(), true);
          }
          const auto reference = expected.CopyToHost();
          for (auto capacity : {row_scratch, scratch.size()}) {
            gufo::hip::LaunchCausalDecodeAttention(
                q.data(), gated ? g.data() : nullptr, cache32, cache32, cache16,
                cache16, actual.data(), layer, start, batch, context, heads,
                kv_heads, dim, nullptr, {scratch.data(), capacity});
            const auto result = actual.CopyToHost();
            Expect(std::memcmp(reference.data(), result.data(),
                               batch * width * sizeof(float)) == 0,
                   "causal verification attention changed scalar decode bits");
          }
        }
      }
    }
  }
}

/// Q8_0 reference of `kv_row.hpp`/`kv_q8.hpp`, written independently here: a
/// 32-value block per fp16 scale of its own amax, the quants rounded against
/// the stored (already fp16) scale, and the dequantized value rounded to f16.
std::vector<std::uint8_t> QuantizeQ8Row(std::span<const float> values) {
  const std::size_t width = values.size();
  const std::size_t blocks = width / 32;
  std::vector<std::uint8_t> row(blocks * 2 + width, 0);
  auto* scales = reinterpret_cast<__half*>(row.data());
  for (std::size_t b = 0; b < blocks; ++b) {
    float amax = 0.0F;
    for (std::size_t i = 0; i < 32; ++i)
      amax = std::max(amax, std::abs(values[b * 32 + i]));
    const __half scale = __float2half(amax / 127.0F);
    scales[b] = scale;
    const float d = __half2float(scale);
    for (std::size_t i = 0; i < 32; ++i) {
      int q = 0;
      if (d > 0.0F) {
        q = static_cast<int>(std::round(values[b * 32 + i] / d));
        q = std::clamp(q, -127, 127);
      }
      row[blocks * 2 + b * 32 + i] = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(static_cast<std::int8_t>(q)));
    }
  }
  return row;
}

std::vector<__half> DequantizeQ8Row(std::span<const std::uint8_t> row,
                                    std::size_t width) {
  const std::size_t blocks = width / 32;
  const auto* scales = reinterpret_cast<const __half*>(row.data());
  const auto* quants =
      reinterpret_cast<const std::int8_t*>(row.data() + blocks * 2);
  std::vector<__half> out(width);
  for (std::size_t i = 0; i < width; ++i) {
    const float d = __half2float(scales[i / 32]);
    out[i] = __float2half(static_cast<float>(quants[i]) * d);
  }
  return out;
}

/// The Q8_0 reader must produce exactly what the fp16 reader produces from the
/// cache those Q8_0 rows dequantize to, and both KV writers must quantize the
/// same values to the same bytes.
void TestQ8KvStorage() {
  using gufo::test::DeviceBuffer;
  constexpr unsigned dim = 256, kv_heads = 4, heads = 24, rows = 8;
  constexpr unsigned context = 65544, layer = 0;
  const std::size_t kv_width = std::size_t{kv_heads} * dim;
  const std::size_t q8_row_bytes = gufo::hip::KvRowBytes(
      QwenKvCacheStorage::kQ8_0, kv_width);
  Expect(q8_row_bytes == kv_width / 32 * 2 + kv_width,
         "Q8_0 row bytes must follow the documented layout");
  const std::size_t cache_rows = std::size_t{2} * context;

  // Synthetic cache values with a wide dynamic range, per row.
  std::vector<float> cache(cache_rows * kv_width);
  for (std::size_t i = 0; i < cache.size(); ++i)
    cache[i] = 0.4F * std::sin(static_cast<float>(i) * 0.011F) +
               0.05F * std::cos(static_cast<float>(i) * 0.37F);

  std::vector<std::uint8_t> q8(cache_rows * q8_row_bytes);
  std::vector<__half> shadow(cache_rows * kv_width);
  for (std::size_t row = 0; row < cache_rows; ++row) {
    const auto quantized = QuantizeQ8Row(
        std::span<const float>(cache.data() + row * kv_width, kv_width));
    std::copy(quantized.begin(), quantized.end(),
              q8.begin() + row * q8_row_bytes);
    const auto values = DequantizeQ8Row(quantized, kv_width);
    std::copy(values.begin(), values.end(),
              shadow.begin() + row * kv_width);
  }
  // Independent bound: a dequantized value sits within half a block step of
  // the value it came from (the scale is fp16, so add one rounding).
  for (std::size_t row = 0; row < cache_rows; ++row) {
    for (std::size_t b = 0; b < kv_width / 32; ++b) {
      float amax = 0.0F;
      for (std::size_t i = 0; i < 32; ++i)
        amax = std::max(amax, std::abs(cache[row * kv_width + b * 32 + i]));
      if (amax == 0.0F)
        continue;
      const float bound = amax / 127.0F * 0.5F + amax * 1e-3F;
      for (std::size_t i = 0; i < 32; ++i) {
        const float value = __half2float(shadow[row * kv_width + b * 32 + i]);
        Expect(std::abs(value - cache[row * kv_width + b * 32 + i]) <= bound,
               "a Q8_0 dequantized value left its block's rounding bound");
      }
    }
  }

  std::vector<float> query(rows * heads * dim), gate(query.size());
  for (std::size_t i = 0; i < query.size(); ++i) {
    query[i] = 0.3F * std::sin(static_cast<float>(i) * 0.073F);
    gate[i] = std::cos(static_cast<float>(i) * 0.019F);
  }
  DeviceBuffer<float> q(query), g(gate), expected(query.size()),
      actual(query.size());
  DeviceBuffer<std::uint8_t> disk_cache(q8);
  DeviceBuffer<__half> shadow_cache(shadow);
  const auto row_scratch =
      gufo::hip::detail::DecodeAttentionScratchElements(heads, dim);
  DeviceBuffer<float> scratch(rows * row_scratch);
  const std::size_t plane_bytes = cache_rows / 2 * q8_row_bytes;
  const std::size_t shadow_plane = cache_rows / 2 * kv_width;

  long comparisons = 0;
  for (bool gated : {false, true}) {
    for (unsigned batch : {1U, 3U, rows}) {
      for (unsigned start : {17U, 120U, 127U, 128U, 504U, 8192U, 65536U}) {
        ++comparisons;
        for (unsigned row = 0; row < batch; ++row) {
          gufo::hip::LaunchAttention(
              q.data() + row * heads * dim, nullptr, nullptr,
              gated ? g.data() + row * heads * dim : nullptr, nullptr, nullptr,
              shadow_cache.data(), shadow_cache.data() + shadow_plane,
              expected.data() + row * heads * dim, layer, start + row, context,
              heads, kv_heads, dim, nullptr, scratch.data(), true);
        }
        const auto reference = expected.CopyToHost();
        auto* k8 = disk_cache.data();
        auto* v8 = disk_cache.data() + plane_bytes;
        gufo::hip::LaunchCausalDecodeAttention(
            q.data(), gated ? g.data() : nullptr, nullptr, nullptr, k8, v8,
            actual.data(), layer, start, batch, context, heads, kv_heads, dim,
            nullptr, {scratch.data(), scratch.size()},
            QwenKvCacheStorage::kQ8_0);
        const auto result = actual.CopyToHost();
        Expect(std::memcmp(reference.data(), result.data(),
                           batch * heads * dim * sizeof(float)) == 0,
               "Q8_0 verification attention changed the dequantized fp16 bits");
      }
    }
  }
  std::cout << "Q8_0 decode/verify attention: " << comparisons
            << " shape comparisons bit-identical to the dequantized fp16 "
               "cache\n";
}

/// Both fused KV writers must quantize the same values to the same bytes (the
/// engine's chunk invariance), a non-zero block must use its whole range, and
/// a dequantized row must sit within half a block step of the fp16 row the
/// other writer stores.
void TestQ8KvWriters() {
  using gufo::test::DeviceBuffer;
  constexpr unsigned dim = 256, kv_heads = 4, heads = 24, rotary = 64;
  constexpr float rope_theta = 1000000.0F;
  const std::size_t kv_width = std::size_t{kv_heads} * dim;
  const std::size_t q8_row = gufo::hip::KvRowBytes(QwenKvCacheStorage::kQ8_0,
                                                   kv_width);
  const std::size_t f16_row =
      gufo::hip::KvRowBytes(QwenKvCacheStorage::kFp16, kv_width);
  Expect(q8_row == 1088 && f16_row == 2048,
         "KV row sizes must follow kv_row.hpp");

  std::vector<float> query(std::size_t{heads} * dim), key(kv_width),
      value(kv_width), q_weight(dim), k_weight(dim);
  for (std::size_t i = 0; i < query.size(); ++i)
    query[i] = 0.7F * std::sin(static_cast<float>(i) * 0.043F);
  for (std::size_t i = 0; i < key.size(); ++i) {
    key[i] = 1.1F * std::sin(static_cast<float>(i) * 0.021F);
    value[i] = 0.9F * std::cos(static_cast<float>(i) * 0.017F);
  }
  for (std::size_t i = 0; i < dim; ++i) {
    q_weight[i] = 1.0F + 0.1F * std::sin(static_cast<float>(i) * 0.31F);
    k_weight[i] = 0.9F + 0.1F * std::cos(static_cast<float>(i) * 0.29F);
  }

  DeviceBuffer<float> q(query), k(key), v(value), qw(q_weight), kw(k_weight),
      q_out(query.size()), k_out(key.size());
  DeviceBuffer<std::uint32_t> pos(1);
  HIP_CHECK(hipMemset(pos.data(), 0, sizeof(std::uint32_t)));
  DeviceBuffer<std::uint8_t> decode_cache(2 * q8_row),
      prefill_cache(2 * q8_row);
  constexpr std::size_t f16_plane_halves = f16_row / sizeof(__half);
  DeviceBuffer<__half> f16_cache(2 * f16_plane_halves);

  auto* decode_k = decode_cache.data();
  auto* decode_v = decode_cache.data() + q8_row;
  auto* prefill_k = prefill_cache.data();
  auto* prefill_v = prefill_cache.data() + q8_row;
  gufo::hip::LaunchFusedQKNormRoPEKvWrite(
      q.data(), k.data(), v.data(), qw.data(), kw.data(), q_out.data(),
      k_out.data(), nullptr, nullptr, decode_k, decode_v, 0, pos.data(),
      /*max_context=*/4, heads, kv_heads, dim, rotary, rope_theta,
      /*eps=*/1e-6F, /*stream=*/nullptr, /*rope=*/nullptr,
      QwenKvCacheStorage::kQ8_0);
  gufo::hip::LaunchBatchedFusedQKNormRoPEKvWrite(
      q.data(), k.data(), v.data(), qw.data(), kw.data(), q_out.data(),
      k_out.data(), nullptr, nullptr, prefill_k, prefill_v, 0, /*start=*/0,
      /*batch=*/1, /*max_context=*/4, heads, kv_heads, dim, rotary, rope_theta,
      /*eps=*/1e-6F, /*stream=*/nullptr, /*rope=*/nullptr,
      QwenKvCacheStorage::kQ8_0);
  gufo::hip::LaunchFusedQKNormRoPEKvWrite(
      q.data(), k.data(), v.data(), qw.data(), kw.data(), q_out.data(),
      k_out.data(), nullptr, nullptr, f16_cache.data(),
      f16_cache.data() + f16_plane_halves, 0, pos.data(),
      /*max_context=*/4, heads, kv_heads, dim, rotary, rope_theta,
      /*eps=*/1e-6F, /*stream=*/nullptr, /*rope=*/nullptr,
      QwenKvCacheStorage::kFp16);
  HIP_CHECK(hipDeviceSynchronize());

  const auto decode = decode_cache.CopyToHost();
  const auto prefill = prefill_cache.CopyToHost();
  Expect(std::memcmp(decode.data(), prefill.data(), decode.size()) == 0,
         "the decode and prefill KV writers produced different Q8_0 rows");

  const auto halves = f16_cache.CopyToHost();
  for (std::size_t plane = 0; plane < 2; ++plane) {
    const auto* row = decode.data() + plane * q8_row;
    const auto* scales = reinterpret_cast<const __half*>(row);
    const auto* quants = reinterpret_cast<const std::int8_t*>(
        row + gufo::hip::KvQ8QuantOffset(kv_width));
    const __half* reference = halves.data() + plane * f16_plane_halves;
    long saturated = 0, non_zero = 0;
    float worst = 0.0F, worst_bound = 0.0F;
    for (std::size_t b = 0; b < kv_width / 32; ++b) {
      const float d = __half2float(scales[b]);
      int peak = 0;
      float amax = 0.0F;
      for (std::size_t i = 0; i < 32; ++i) {
        peak = std::max(peak, std::abs(static_cast<int>(quants[b * 32 + i])));
        amax = std::max(amax,
                        std::abs(__half2float(reference[b * 32 + i])));
      }
      if (peak != 0) {
        ++non_zero;
        Expect(peak == 127,
               "a non-zero Q8_0 block must quantize its peak to +-127");
        ++saturated;
      }
      const float bound = amax / 127.0F * 0.5F + amax * 1e-3F;
      for (std::size_t i = 0; i < 32; ++i) {
        const float dequantized =
            static_cast<float>(quants[b * 32 + i]) * d;
        const float stored = __half2float(reference[b * 32 + i]);
        const float delta = std::abs(dequantized - stored);
        if (delta > worst) {
          worst = delta;
          worst_bound = bound;
        }
      }
    }
    Expect(non_zero > 0, "the KV writer produced an all-zero row");
    Expect(worst <= worst_bound,
           "a Q8_0 value drifted past its block's rounding bound");
  }
  std::cout << "Q8_0 KV writers: decode and prefill rows identical, blocks "
               "saturated, values inside their rounding bound\n";
}

/// The batched prefill reader (`LaunchBatchedAttention`, which packs/reads the
/// canonical plane) must also produce exactly the fp16 path's output from the
/// cache the Q8_0 rows dequantize to, and its KV pack pass must write the bytes
/// an independent host quantizer writes. The shallow `start_pos` keeps the
/// per-token tile kernel (the online path only takes over past the LDS limit).
void TestQ8BatchedAttention() {
  using gufo::test::DeviceBuffer;
  constexpr unsigned dim = 256, kv_heads = 4, heads = 24, batch = 3;
  constexpr unsigned start = 504, context = 65544, layer = 0;
  const std::size_t kv_width = std::size_t{kv_heads} * dim;
  const std::size_t plane_rows = start + batch;
  const std::size_t q8_row = gufo::hip::KvRowBytes(QwenKvCacheStorage::kQ8_0,
                                                   kv_width);

  // One synthetic cache, encoded once and shared by both storages.
  std::vector<float> cache(2 * plane_rows * kv_width);
  for (std::size_t i = 0; i < cache.size(); ++i)
    cache[i] = 0.4F * std::sin(static_cast<float>(i) * 0.011F) +
               0.05F * std::cos(static_cast<float>(i) * 0.37F);
  std::vector<std::uint8_t> q8(2 * plane_rows * q8_row);
  std::vector<__half> shadow(2 * plane_rows * kv_width);
  for (std::size_t plane = 0; plane < 2; ++plane) {
    for (std::size_t row = 0; row < plane_rows; ++row) {
      const auto* values =
          cache.data() + (plane * plane_rows + row) * kv_width;
      const auto quantized =
          QuantizeQ8Row(std::span<const float>(values, kv_width));
      std::copy(quantized.begin(), quantized.end(),
                q8.begin() + (plane * plane_rows + row) * q8_row);
      const auto dequantized = DequantizeQ8Row(quantized, kv_width);
      std::copy(dequantized.begin(), dequantized.end(),
                shadow.begin() + (plane * plane_rows + row) * kv_width);
    }
  }

  std::vector<float> query(std::size_t{batch} * heads * dim),
      gate(query.size());
  for (std::size_t i = 0; i < query.size(); ++i) {
    query[i] = 0.3F * std::sin(static_cast<float>(i) * 0.073F);
    gate[i] = std::cos(static_cast<float>(i) * 0.019F);
  }
  // The batch's own K/V rows: the pack pass should quantize these.
  std::vector<float> k(std::size_t{batch} * kv_width),
      v(std::size_t{batch} * kv_width);
  for (std::size_t i = 0; i < k.size(); ++i) {
    k[i] = 1.1F * std::sin(static_cast<float>(i) * 0.021F);
    v[i] = 0.9F * std::cos(static_cast<float>(i) * 0.017F);
  }

  DeviceBuffer<float> q(query), g(gate), kin(k), vin(v), expected(query.size()),
      actual(query.size());
  DeviceBuffer<std::uint8_t> disk_cache(q8);
  DeviceBuffer<__half> shadow_cache(shadow);
  DeviceBuffer<std::uint8_t> written(2 * plane_rows * q8_row);

  const std::size_t q8_plane = plane_rows * q8_row;
  const std::size_t f16_plane = plane_rows * kv_width;

  // The tiled kernel (Load2) and the batched online kernel (KvRow::Quad) are
  // separate Q8_0 readers; run both.
  // `writer` selects the packing pass and the destination buffer the pack
  // writes into, so the reader comparison keeps its fixture intact.
  auto cache_planes = [&](bool q8_storage, bool writer, void*& k_plane,
                          void*& v_plane) {
    if (!q8_storage) {
      k_plane = shadow_cache.data();
      v_plane = shadow_cache.data() + f16_plane;
      return;
    }
    auto* base = writer ? written.data() : disk_cache.data();
    k_plane = base;
    v_plane = base + q8_plane;
  };
  using Launcher = std::function<void(bool, bool, float*)>;
  Launcher batched = [&](bool reader, bool q8_storage, float* out) {
    void* k_plane = nullptr;
    void* v_plane = nullptr;
    cache_planes(q8_storage, !reader, k_plane, v_plane);
    gufo::hip::LaunchBatchedAttention(
        q.data(), reader ? nullptr : kin.data(),
        reader ? nullptr : vin.data(), g.data(), nullptr, nullptr, k_plane,
        v_plane, out, layer, start, batch, context, heads, kv_heads, dim,
        nullptr, reader, nullptr,
        q8_storage ? QwenKvCacheStorage::kQ8_0 : QwenKvCacheStorage::kFp16);
  };
  Launcher tiled = [&](bool reader, bool q8_storage, float* out) {
    void* k_plane = nullptr;
    void* v_plane = nullptr;
    cache_planes(q8_storage, !reader, k_plane, v_plane);
    const bool supported = gufo::hip::LaunchBatchedAttentionTile(
        q.data(), reader ? nullptr : kin.data(),
        reader ? nullptr : vin.data(), g.data(), nullptr, nullptr, k_plane,
        v_plane, out, layer, start, batch, context, heads, kv_heads, dim,
        nullptr, /*lse_out=*/nullptr, /*key_begin=*/0, reader,
        q8_storage ? QwenKvCacheStorage::kQ8_0 : QwenKvCacheStorage::kFp16);
    Expect(supported, "the tiled attention kernel rejected the 27B shape");
  };
  for (const bool tiled_kernel : {false, true}) {
    const Launcher& run = tiled_kernel ? tiled : batched;
    // Reader: both storages read logically identical K/V and must agree bit
    // for bit. `skip_kv_write` keeps the pack from overwriting the fixture.
    run(/*reader=*/true, /*q8_storage=*/false, expected.data());
    run(/*reader=*/true, /*q8_storage=*/true, actual.data());
    HIP_CHECK(hipDeviceSynchronize());
    const auto want = expected.CopyToHost();
    const auto got = actual.CopyToHost();
    Expect(std::memcmp(want.data(), got.data(),
                       want.size() * sizeof(float)) == 0,
           "Q8_0 prefill attention changed the dequantized fp16 bits");

    // Writer: the pack pass must store the host quantizer's bytes.
    HIP_CHECK(hipMemset(written.data(), 0xA5, written.size()));
    run(/*reader=*/false, /*q8_storage=*/true, actual.data());
    HIP_CHECK(hipDeviceSynchronize());
    const auto rows = written.CopyToHost();
    for (std::size_t t = 0; t < batch; ++t) {
      for (std::size_t plane = 0; plane < 2; ++plane) {
        const float* source =
            (plane == 0 ? k.data() : v.data()) + t * kv_width;
        const auto expected_row =
            QuantizeQ8Row(std::span<const float>(source, kv_width));
        const auto* stored =
            rows.data() + (plane * plane_rows + start + t) * q8_row;
        Expect(std::memcmp(expected_row.data(), stored, q8_row) == 0,
               "the KV pack writer did not store the host quantizer's bytes");
      }
    }
  }
  std::cout << "Q8_0 prefill (batched and tiled): readers bit-identical to the "
               "dequantized fp16 cache, pack writer byte-identical to the "
               "host quantizer\n";
}

void TestProductionMemoryScaling() {
  const auto config = ProductionQwen27BConfig();
  constexpr std::uint32_t context = 4096;
  const auto fp32_usage =
      QwenGpuArena::EstimateMemoryUsage(config, context, Fp32Policy());
  const auto fp16_usage =
      QwenGpuArena::EstimateMemoryUsage(config, context, Fp16Policy());
  constexpr std::size_t kv_savings_per_state =
      16U * 2U * 4U * 256U * context * (sizeof(float) - sizeof(std::uint16_t));

  Expect(fp32_usage.request_state_bytes - fp16_usage.request_state_bytes ==
             kv_savings_per_state,
         "production FP16 state must remove the FP32-minus-FP16 KV bytes");
  Expect(
      fp32_usage.temporary_scratch_bytes == fp16_usage.temporary_scratch_bytes,
      "production scratch must be independent of canonical KV precision");

  std::cout << "Qwen27B context=" << context
            << " fp32_state_bytes=" << fp32_usage.request_state_bytes
            << " fp16_state_bytes=" << fp16_usage.request_state_bytes
            << " scratch_bytes=" << fp16_usage.temporary_scratch_bytes
            << " kv_savings_per_state=" << kv_savings_per_state << '\n';
  for (const std::size_t concurrency : {1U, 2U, 4U}) {
    std::cout << "Qwen27B C=" << concurrency << " fp32_reserved_bytes="
              << concurrency * fp32_usage.TotalBytes()
              << " fp16_reserved_bytes="
              << concurrency * fp16_usage.TotalBytes()
              << " saved_bytes=" << concurrency * kv_savings_per_state << '\n';
  }
}

void TestCanonicalMemoryAccountingAndSnapshot() {
  const auto config = gufo::models::qwen::make_small_qwen_config();
  // The second FP32 head starts one token before a state-page boundary.
  const std::uint32_t context =
      gufo::mem::kPageBytes / (config.head_dim * sizeof(float)) - 1;
  const auto fp32 = Fp32Policy();
  const auto fp16 = Fp16Policy();
  const auto fp32_usage =
      QwenGpuArena::EstimateMemoryUsage(config, context, fp32);
  const auto fp16_usage =
      QwenGpuArena::EstimateMemoryUsage(config, context, fp16);

  const std::size_t kv_elements = 2U * config.FullAttentionLayerCount() *
                                  context * config.num_key_value_heads *
                                  config.head_dim;
  const std::size_t duplicate_bytes =
      kv_elements * (sizeof(float) - sizeof(std::uint16_t));
  // Declared state is page-granular (#715), so two planes' difference can be
  // the duplicate bytes rounded up to one page.
  const std::size_t difference =
      fp32_usage.request_state_bytes - fp16_usage.request_state_bytes;
  const std::size_t rounded =
      (duplicate_bytes + gufo::mem::kPageBytes - 1) /
      gufo::mem::kPageBytes * gufo::mem::kPageBytes;
  Expect(difference == duplicate_bytes || difference == rounded,
         "FP16-only accounting must remove the duplicate KV bytes up to the "
         "state page");
  Expect(
      fp32_usage.temporary_scratch_bytes == fp16_usage.temporary_scratch_bytes,
      "KV storage selection must not change shared scratch accounting");

  QwenGpuArena fp16_arena(config, context, fp16);
  Expect(fp16_arena.d_kv_cache == nullptr,
         "FP16-only arena must not allocate an FP32 KV plane");
  Expect(fp16_arena.d_attention_kv_f16 != nullptr,
         "FP16-only arena must allocate its canonical KV plane");
  HIP_CHECK(hipStreamSynchronize(fp16_arena.stream));
  fp16_arena.EnsureKvRows(7);
  auto snapshot = fp16_arena.SaveSnapshot(7);
  Expect(snapshot->KvStorage() == QwenKvCacheStorage::kFp16,
         "snapshot must record the canonical FP16 KV format");
  // The claim is page-rounded (#1668); the payload itself is not.
  const std::size_t snapshot_claim = fp16_arena.SnapshotPayloadBytes(7);
  Expect(snapshot->PayloadBytes() <= snapshot_claim &&
             snapshot_claim - snapshot->PayloadBytes() < gufo::mem::kPageBytes,
         "snapshot payload must account one canonical state representation");

  // FP32 reference KV is head-major, unlike the production FP16 plane.
  QwenGpuArena fp32_arena(config, context, fp32);
  fp32_arena.EnsureKvRows(context);
  HIP_CHECK(hipStreamSynchronize(fp32_arena.stream));
  std::vector<float> source(kv_elements), actual(kv_elements);
  for (std::size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<float>(i + 1);
  HIP_CHECK(hipMemcpy(fp32_arena.d_kv_cache, source.data(),
                      source.size() * sizeof(float), hipMemcpyHostToDevice));
  // SaveSnapshot reads on the arena's nonblocking stream, which does not
  // order with this default-stream upload; finish the upload first, the
  // edge the restore window below documents.
  HIP_CHECK(hipDeviceSynchronize());
  auto saved = fp32_arena.SaveSnapshot(7);
  std::vector<std::uint8_t> serialized(saved->CompactPayloadBytes(), 0xA5);
  saved->SerializeCompact(serialized);
  std::vector<std::uint8_t> overwritten(serialized.size(), 0x5A);
  saved->SerializeCompact(overwritten);
  Expect(overwritten == serialized,
         "FP32 snapshot must overwrite every destination byte");
  for (const bool disk : {false, true}) {
    HIP_CHECK(
        hipMemset(fp32_arena.d_kv_cache, 0, source.size() * sizeof(float)));
    HIP_CHECK(hipDeviceSynchronize());
    if (disk)
      fp32_arena.RestoreCompactSnapshot(serialized, 7);
    else
      fp32_arena.RestoreSnapshot(*saved);
    HIP_CHECK(hipMemcpy(actual.data(), fp32_arena.d_kv_cache,
                        actual.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (std::size_t i = 0; i < source.size(); ++i) {
      const auto position = (i / config.head_dim) % context;
      Expect(actual[i] == (position < 7 ? source[i] : 0.0F),
             "FP32 snapshot lost a head's valid prefix or restored its tail");
    }
  }

  // Use disjoint ranges of the backed KV reservation. Different pitches put
  // the first source row and the second destination row across page edges.
  const auto page = gufo::mem::kPageBytes / sizeof(float);
  auto* src = fp32_arena.d_kv_cache + 3 * page - 2;
  const auto dst_pitch = page / 2 + 3;
  auto* dst = fp32_arena.d_kv_cache + page - dst_pitch - 2;
  constexpr std::size_t width = 5, rows = 5, src_pitch = 7;
  auto copy = [&](float* out, std::size_t out_pitch, const float* in,
                  std::size_t in_pitch) {
    gufo::hip::CopyKvRows(out, out_pitch * sizeof(float), in,
                          in_pitch * sizeof(float), width * sizeof(float), rows,
                          hipMemcpyDeviceToDevice, fp32_arena.stream);
    HIP_CHECK(hipStreamSynchronize(fp32_arena.stream));
  };
  copy(dst, dst_pitch, src, src_pitch);
  HIP_CHECK(hipMemset(src, 0, rows * src_pitch * sizeof(float)));
  HIP_CHECK(hipDeviceSynchronize());
  copy(src, src_pitch, dst, dst_pitch);
  HIP_CHECK(hipMemcpy(actual.data(), src, rows * src_pitch * sizeof(float),
                      hipMemcpyDeviceToHost));
  for (std::size_t row = 0; row < rows; ++row) {
    Expect(std::memcmp(actual.data() + row * src_pitch,
                       source.data() + 3 * page - 2 + row * src_pitch,
                       width * sizeof(float)) == 0,
           "mapped KV copies changed row bytes");
    for (std::size_t i = width; i < src_pitch; ++i)
      Expect(actual[row * src_pitch + i] == 0, "mapped KV copy wrote padding");
  }
}

void TestCompactPersistentSnapshotRoundTrip() {
  const auto config = gufo::models::qwen::make_small_qwen_config();
  constexpr std::uint32_t context = 32;
  constexpr std::uint32_t valid_context = 7;
  constexpr std::size_t header_bytes = 80;
  const auto policy = Fp16Policy();
  QwenGpuArena source(config, context, policy);
  source.EnsureKvRows(context);
  HIP_CHECK(hipStreamSynchronize(source.stream));

  const std::size_t attention_layers = config.FullAttentionLayerCount();
  const std::size_t kv_width =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t full_kv_elements_per_plane =
      attention_layers * context * kv_width;
  const std::size_t live_kv_elements_per_plane =
      attention_layers * valid_context * kv_width;
  std::vector<std::uint16_t> source_kv(2U * full_kv_elements_per_plane);
  for (std::size_t index = 0; index < source_kv.size(); ++index) {
    source_kv[index] = static_cast<std::uint16_t>(0x1000U + (index % 0x0FFFU));
  }

  const std::size_t conv_elements =
      static_cast<std::size_t>(config.SsmLayerCount()) * config.SsmQkvSize() *
      config.ssm_conv_kernel;
  const std::size_t deltanet_elements =
      static_cast<std::size_t>(config.SsmLayerCount()) *
      config.ssm_time_step_rank * config.ssm_state_size * config.SsmValueSize();
  const std::size_t recurrent_layers = config.SsmLayerCount();
  const std::size_t conv_elements_per_layer =
      config.SsmQkvSize() * config.ssm_conv_kernel;
  const std::size_t deltanet_elements_per_layer =
      static_cast<std::size_t>(config.ssm_time_step_rank) *
      config.ssm_state_size * config.SsmValueSize();
  std::vector<float> source_conv(conv_elements);
  std::vector<float> source_deltanet(deltanet_elements);
  for (std::size_t index = 0; index < source_conv.size(); ++index) {
    source_conv[index] = static_cast<float>(index + 1U) * 0.000125F;
  }
  for (std::size_t index = 0; index < source_deltanet.size(); ++index) {
    source_deltanet[index] =
        static_cast<float>((index % 257U) + 1U) * -0.00025F;
  }

  HIP_CHECK(hipMemcpy(source.d_attention_kv_f16, source_kv.data(),
                      source_kv.size() * sizeof(std::uint16_t),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(source.d_ssm_conv_state, source_conv.data(),
                      source_conv.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(source.d_ssm_deltanet_state, source_deltanet.data(),
                      source_deltanet.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipDeviceSynchronize());

  auto snapshot = source.SaveSnapshot(valid_context);
  const std::size_t expected_compact_bytes =
      header_bytes + 2U * live_kv_elements_per_plane * sizeof(std::uint16_t) +
      recurrent_layers * conv_elements_per_layer * sizeof(float) +
      recurrent_layers * deltanet_elements_per_layer * sizeof(float);
  Expect(snapshot->CompactPayloadBytes() == expected_compact_bytes,
         "compact snapshot must contain only live KV rows and recurrent state");
  Expect(snapshot->CompactPayloadBytes() ==
             snapshot->PayloadBytes() + header_bytes,
         "GPU and disk snapshots must retain the same compact state");

  std::vector<std::uint8_t> payload(snapshot->CompactPayloadBytes(), 0xA5);
  Expect(snapshot->SerializeCompact(payload) == payload.size(),
         "compact snapshot serializer byte count");
  std::vector<std::uint8_t> overwritten(payload.size(), 0x5A);
  Expect(snapshot->SerializeCompact(overwritten) == overwritten.size() &&
             overwritten == payload,
         "compact snapshot must overwrite every destination byte");

  QwenGpuArena restored(config, context, policy);
  restored.EnsureKvRows(context);
  HIP_CHECK(hipMemset(restored.d_attention_kv_f16, 0xA5,
                      source_kv.size() * sizeof(std::uint16_t)));
  // The arena restores on a nonblocking stream; finish the default-stream
  // sentinel fill before starting those copies.
  HIP_CHECK(hipDeviceSynchronize());
  restored.RestoreCompactSnapshot(payload, valid_context);
  std::vector<std::uint16_t> restored_kv(source_kv.size());
  std::vector<float> restored_conv(source_conv.size());
  std::vector<float> restored_deltanet(source_deltanet.size());
  HIP_CHECK(hipMemcpy(restored_kv.data(), restored.d_attention_kv_f16,
                      restored_kv.size() * sizeof(std::uint16_t),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(restored_conv.data(), restored.d_ssm_conv_state,
                      restored_conv.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(restored_deltanet.data(), restored.d_ssm_deltanet_state,
                      restored_deltanet.size() * sizeof(float),
                      hipMemcpyDeviceToHost));

  for (std::size_t plane = 0; plane < 2; ++plane) {
    for (std::size_t layer = 0; layer < attention_layers; ++layer) {
      for (std::size_t position = 0; position < context; ++position) {
        for (std::size_t column = 0; column < kv_width; ++column) {
          const std::size_t index = plane * full_kv_elements_per_plane +
                                    layer * context * kv_width +
                                    position * kv_width + column;
          if (position < valid_context) {
            Expect(restored_kv[index] == source_kv[index],
                   "compact snapshot changed a live KV element");
          } else {
            Expect(restored_kv[index] == 0xA5A5,
                   "compact snapshot touched an unused KV-tail element");
          }
        }
      }
    }
  }
  Expect(restored_conv == source_conv,
         "compact snapshot changed convolution state");
  Expect(restored_deltanet == source_deltanet,
         "compact snapshot changed DeltaNet state");

  const auto retained_kv = restored_kv;
  auto truncated = payload;
  truncated.pop_back();
  bool rejected = false;
  try {
    restored.RestoreCompactSnapshot(truncated, valid_context);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Expect(rejected, "truncated compact snapshot must be rejected");
  HIP_CHECK(hipMemcpy(restored_kv.data(), restored.d_attention_kv_f16,
                      restored_kv.size() * sizeof(std::uint16_t),
                      hipMemcpyDeviceToHost));
  Expect(restored_kv == retained_kv,
         "truncated compact snapshot mutated the destination arena");

  auto incompatible = payload;
  incompatible[24] ^= 1U;
  rejected = false;
  try {
    restored.RestoreCompactSnapshot(incompatible, valid_context);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Expect(rejected, "incompatible compact snapshot must be rejected");
}

void TestCompactImageLayout() {
  // A compact layout-only payload isolates validation from device allocation.
  constexpr std::uint32_t images = 257, header = 80;
  std::vector<std::uint8_t> payload(header + images * 12);
  std::memcpy(payload.data(), "GQKVSNP1", 8);
  const auto put = [&](std::size_t offset, std::uint32_t value) {
    for (unsigned byte = 0; byte < 4; ++byte)
      payload[offset + byte] = value >> (byte * 8);
  };
  put(8, 2);
  put(12, header);
  put(24, images);
  put(28, images);
  put(64, payload.size());
  put(72, images);
  for (std::uint32_t i = 0; i < images; ++i) {
    put(header + i * 12, i);
    put(header + i * 12 + 4, 1);
    put(header + i * 12 + 8, 1);
  }
  const auto layout = gufo::hip::QwenGpuSnapshot::ReadRopeLayout(payload);
  Expect(layout.images.size() == images &&
             layout.images.back().offset == images - 1,
         "compact snapshots retain every image beyond 256");
  const auto rejected = [&] {
    try {
      gufo::hip::QwenGpuSnapshot::ReadRopeLayout(payload);
      return false;
    } catch (const std::invalid_argument&) {
      return true;
    }
  };
  put(28, images - 1);
  Expect(rejected(), "image count cannot exceed populated tokens");
  put(28, images);
  put(8, 1);
  Expect(rejected(), "version one cannot contain image grids");
  put(8, 2);
  payload.pop_back();
  Expect(rejected(), "truncated image grids must be rejected");
}

void FillDecodeInputs(std::vector<float>* query, std::vector<float>* key,
                      std::vector<float>* value, std::vector<float>* gate,
                      std::size_t positions, std::uint32_t num_heads,
                      std::uint32_t num_kv_heads, std::uint32_t head_dim) {
  const std::size_t attention_width =
      static_cast<std::size_t>(num_heads) * head_dim;
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  query->resize(positions * attention_width);
  key->resize(positions * kv_width);
  value->resize(positions * kv_width);
  gate->resize(positions * attention_width);
  for (std::size_t index = 0; index < query->size(); ++index) {
    (*query)[index] =
        0.09F * std::sin(static_cast<float>((index % 509U) + 1U) * 0.013F);
    (*gate)[index] =
        0.4F * std::cos(static_cast<float>((index % 193U) + 1U) * 0.017F);
  }
  for (std::size_t index = 0; index < key->size(); ++index) {
    (*key)[index] =
        0.08F * std::cos(static_cast<float>((index % 251U) + 1U) * 0.019F);
    (*value)[index] =
        0.2F * std::sin(static_cast<float>((index % 239U) + 1U) * 0.023F);
  }
}

void TestOnlineAndGraphDecodeFp16Equivalence() {
  constexpr std::uint32_t num_heads = 6;
  constexpr std::uint32_t num_kv_heads = 1;
  constexpr std::uint32_t head_dim = 256;
  constexpr std::uint32_t max_context = 129;
  constexpr std::size_t positions = 128;
  const std::size_t attention_width =
      static_cast<std::size_t>(num_heads) * head_dim;
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t cache_elements =
      static_cast<std::size_t>(num_kv_heads) * max_context * head_dim;

  std::vector<float> query;
  std::vector<float> key;
  std::vector<float> value;
  std::vector<float> gate;
  FillDecodeInputs(&query, &key, &value, &gate, positions + 1, num_heads,
                   num_kv_heads, head_dim);

  float *d_query = nullptr, *d_key = nullptr, *d_value = nullptr;
  float *d_gate = nullptr, *d_fp32_cache = nullptr;
  void* d_fp16_cache = nullptr;
  float *d_fp32_out = nullptr, *d_fp16_out = nullptr;
  std::uint32_t* d_position = nullptr;
  HIP_CHECK(hipMalloc(&d_query, query.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_key, key.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_value, value.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_gate, gate.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_fp32_cache, 2U * cache_elements * sizeof(float)));
  HIP_CHECK(
      hipMalloc(&d_fp16_cache, 2U * cache_elements * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&d_fp32_out,
                      (positions + 1U) * attention_width * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_fp16_out,
                      (positions + 1U) * attention_width * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_position, sizeof(std::uint32_t)));
  HIP_CHECK(hipMemcpy(d_query, query.data(), query.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_key, key.data(), key.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_value, value.data(), value.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_gate, gate.data(), gate.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_fp32_cache, 0xFF, 2U * cache_elements * sizeof(float)));
  HIP_CHECK(hipMemset(d_fp16_cache, 0xFF,
                      2U * cache_elements * sizeof(std::uint16_t)));

  for (std::uint32_t position = 0; position < positions; ++position) {
    const std::size_t attention_offset =
        static_cast<std::size_t>(position) * attention_width;
    const std::size_t kv_offset = static_cast<std::size_t>(position) * kv_width;
    gufo::hip::LaunchAttention(
        d_query + attention_offset, d_key + kv_offset, d_value + kv_offset,
        d_gate + attention_offset, d_fp32_cache, d_fp32_cache + cache_elements,
        nullptr, nullptr, d_fp32_out + attention_offset, 0, position,
        max_context, num_heads, num_kv_heads, head_dim);
    gufo::hip::LaunchAttention(
        d_query + attention_offset, d_key + kv_offset, d_value + kv_offset,
        d_gate + attention_offset, nullptr, nullptr, d_fp16_cache,
        static_cast<std::uint16_t*>(d_fp16_cache) + cache_elements,
        d_fp16_out + attention_offset, 0, position, max_context, num_heads,
        num_kv_heads, head_dim);
  }

  const std::uint32_t graph_position = positions;
  HIP_CHECK(hipMemcpy(d_position, &graph_position, sizeof(graph_position),
                      hipMemcpyHostToDevice));
  const std::size_t graph_attention_offset = positions * attention_width;
  const std::size_t graph_kv_offset = positions * kv_width;
  gufo::hip::LaunchAttention(d_query + graph_attention_offset,
                             d_key + graph_kv_offset, d_value + graph_kv_offset,
                             d_gate + graph_attention_offset, d_fp32_cache,
                             d_fp32_cache + cache_elements, nullptr, nullptr,
                             d_fp32_out + graph_attention_offset, 0, d_position,
                             max_context, num_heads, num_kv_heads, head_dim);
  gufo::hip::LaunchAttention(
      d_query + graph_attention_offset, d_key + graph_kv_offset,
      d_value + graph_kv_offset, d_gate + graph_attention_offset, nullptr,
      nullptr, d_fp16_cache,
      static_cast<std::uint16_t*>(d_fp16_cache) + cache_elements,
      d_fp16_out + graph_attention_offset, 0, d_position, max_context,
      num_heads, num_kv_heads, head_dim);
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> fp32((positions + 1U) * attention_width);
  std::vector<float> fp16(fp32.size());
  HIP_CHECK(hipMemcpy(fp32.data(), d_fp32_out, fp32.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(fp16.data(), d_fp16_out, fp16.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  float max_diff = 0.0F;
  for (std::size_t index = 0; index < fp32.size(); ++index) {
    Expect(std::isfinite(fp16[index]),
           "FP16 online/graph decode produced a non-finite result");
    max_diff = std::max(max_diff, std::abs(fp32[index] - fp16[index]));
  }
  std::cout << "FP16 online+graph decode max FP32 diff: " << max_diff << '\n';
  Expect(max_diff < 7e-4F,
         "FP16 online/graph decode exceeded the numerical envelope");

  HIP_CHECK(hipFree(d_query));
  HIP_CHECK(hipFree(d_key));
  HIP_CHECK(hipFree(d_value));
  HIP_CHECK(hipFree(d_gate));
  HIP_CHECK(hipFree(d_fp32_cache));
  HIP_CHECK(hipFree(d_fp16_cache));
  HIP_CHECK(hipFree(d_fp32_out));
  HIP_CHECK(hipFree(d_fp16_out));
  HIP_CHECK(hipFree(d_position));
}

void TestSplitKDecodeFp16Equivalence() {
  constexpr std::size_t positions = 4096;
  constexpr std::uint32_t num_heads = 6;
  constexpr std::uint32_t num_kv_heads = 1;
  constexpr std::uint32_t head_dim = 256;
  constexpr std::uint32_t max_context = positions;
  constexpr std::uint32_t rotary_dim = 64;
  const std::size_t attention_width =
      static_cast<std::size_t>(num_heads) * head_dim;
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t cache_elements =
      static_cast<std::size_t>(num_kv_heads) * max_context * head_dim;

  std::vector<float> query;
  std::vector<float> key;
  std::vector<float> value;
  std::vector<float> gate;
  FillDecodeInputs(&query, &key, &value, &gate, positions, num_heads,
                   num_kv_heads, head_dim);
  std::vector<float> q_weight(head_dim, 1.0F);
  std::vector<float> k_weight(head_dim, 1.0F);

  float *d_query = nullptr, *d_key = nullptr, *d_value = nullptr;
  float *d_gate = nullptr, *d_q_weight = nullptr, *d_k_weight = nullptr;
  float *d_fp32_cache = nullptr, *d_fp32_out = nullptr, *d_fp16_out = nullptr;
  void* d_fp16_cache = nullptr;
  float *d_fp32_scratch = nullptr, *d_fp16_scratch = nullptr;
  HIP_CHECK(hipMalloc(&d_query, query.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_key, key.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_value, value.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_gate, gate.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_q_weight, q_weight.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k_weight, k_weight.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_fp32_cache, 2U * cache_elements * sizeof(float)));
  HIP_CHECK(
      hipMalloc(&d_fp16_cache, 2U * cache_elements * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&d_fp32_out, attention_width * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_fp16_out, attention_width * sizeof(float)));
  const std::size_t scratch_elements =
      gufo::hip::detail::DecodeAttentionScratchElements(num_heads, head_dim);
  HIP_CHECK(hipMalloc(&d_fp32_scratch, scratch_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_fp16_scratch, scratch_elements * sizeof(float)));
  HIP_CHECK(hipMemcpy(d_query, query.data(), query.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_key, key.data(), key.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_value, value.data(), value.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_gate, gate.data(), gate.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_q_weight, q_weight.data(),
                      q_weight.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_k_weight, k_weight.data(),
                      k_weight.size() * sizeof(float), hipMemcpyHostToDevice));

  gufo::hip::LaunchBatchedFusedQKNormRoPEKvWrite(
      d_query, d_key, d_value, d_q_weight, d_k_weight, d_query, d_key,
      d_fp32_cache, d_fp32_cache + cache_elements, d_fp16_cache,
      static_cast<std::uint16_t*>(d_fp16_cache) + cache_elements, 0, 0,
      positions, max_context, num_heads, num_kv_heads, head_dim, rotary_dim,
      1000000.0F);
  const std::size_t final_attention_offset = (positions - 1U) * attention_width;
  const std::size_t final_kv_offset = (positions - 1U) * kv_width;
  gufo::hip::LaunchAttention(
      d_query + final_attention_offset, d_key + final_kv_offset,
      d_value + final_kv_offset, d_gate + final_attention_offset, d_fp32_cache,
      d_fp32_cache + cache_elements, nullptr, nullptr, d_fp32_out, 0,
      static_cast<std::uint32_t>(positions - 1U), max_context, num_heads,
      num_kv_heads, head_dim, nullptr, d_fp32_scratch,
      /*skip_kv_write=*/true);
  gufo::hip::LaunchAttention(
      d_query + final_attention_offset, d_key + final_kv_offset,
      d_value + final_kv_offset, d_gate + final_attention_offset, nullptr,
      nullptr, d_fp16_cache,
      static_cast<std::uint16_t*>(d_fp16_cache) + cache_elements, d_fp16_out, 0,
      static_cast<std::uint32_t>(positions - 1U), max_context, num_heads,
      num_kv_heads, head_dim, nullptr, d_fp16_scratch,
      /*skip_kv_write=*/true);
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> fp32(attention_width);
  std::vector<float> fp16(attention_width);
  HIP_CHECK(hipMemcpy(fp32.data(), d_fp32_out, fp32.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(fp16.data(), d_fp16_out, fp16.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  float max_diff = 0.0F;
  for (std::size_t index = 0; index < fp32.size(); ++index) {
    Expect(std::isfinite(fp16[index]),
           "FP16 split-K decode produced a non-finite result");
    max_diff = std::max(max_diff, std::abs(fp32[index] - fp16[index]));
  }
  std::cout << "FP16 split-K decode max FP32 diff: " << max_diff << '\n';
  Expect(max_diff < 1.5e-3F,
         "FP16 split-K decode exceeded the numerical envelope");

  HIP_CHECK(hipFree(d_query));
  HIP_CHECK(hipFree(d_key));
  HIP_CHECK(hipFree(d_value));
  HIP_CHECK(hipFree(d_gate));
  HIP_CHECK(hipFree(d_q_weight));
  HIP_CHECK(hipFree(d_k_weight));
  HIP_CHECK(hipFree(d_fp32_cache));
  HIP_CHECK(hipFree(d_fp16_cache));
  HIP_CHECK(hipFree(d_fp32_out));
  HIP_CHECK(hipFree(d_fp16_out));
  HIP_CHECK(hipFree(d_fp32_scratch));
  HIP_CHECK(hipFree(d_fp16_scratch));
}

}  // namespace
#endif  // defined(ENGINE_ENABLE_HIP)

int main() {
#if defined(ENGINE_ENABLE_HIP)
  const int device_status =
      gufo::test::GateHipDevice(gufo::test::HipDeviceRequirement::kOptional,
                                "Qwen FP16 KV storage ops test");
  if (device_status != 0) {
    return device_status;
  }
  for (const unsigned kv_heads : {1U, 2U, 4U}) {
    TestCausalDecodeRows(kv_heads);
  }
  // More rows than one wave64 group: the shared-KV wave64 fallback.
  TestCausalDecodeRows(4U, 16U);
  TestProductionMemoryScaling();
  TestCanonicalMemoryAccountingAndSnapshot();
  TestCompactPersistentSnapshotRoundTrip();
  TestCompactImageLayout();
  TestOnlineAndGraphDecodeFp16Equivalence();
  TestSplitKDecodeFp16Equivalence();
  TestQ8KvWriters();
  TestQ8KvStorage();
  TestQ8BatchedAttention();
  std::cout << "Qwen FP16 KV storage tests passed.\n";
#endif
  return 0;
}
