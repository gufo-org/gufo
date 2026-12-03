// GPU test of the Q8_0 K/V cache storage against fp16.
//
//   inkling2_kv_dtype_test --model GGUF --ids ids.bin [--n N] [--decode K]
//
// 1. Qualifies the persistent K/V rows a Q8_0 session stores: every 32-value
//    block whose values are not all zero must quantize its largest value to
//    +-127 (d = amax/127), every scale must be finite and non-negative, and the
//    blocks of a row must be laid out at the byte offsets kv_layout.hpp
//    documents. That catches a wrong scale index, group or stride without
//    needing the engine's fp32 K/V.
// 2. Runs the model twice, sequentially: fp16 storage, then Q8_0. For each
//    position of the prompt it compares the top-1 token and, for a few
//    positions, the KL over the fp16 run's top-64 plus a tail bucket (the
//    QUALITY.md convention). Then it decodes greedily in both and counts the
//    steps whose token agrees.
// 3. Prints the state bytes the engine claims for each storage, which is what
//    the runner's --sessions/--context admission arithmetic uses.
#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/kv_layout.hpp"
#include "src/models/inkling2/state_layout.hpp"

namespace i2 = gufo::models::inkling2;

namespace {

constexpr int kTop = 64;
constexpr std::size_t kSamplePositions = 8;

struct Reference {
  std::vector<std::int32_t> top1;
  // For sampled positions: the fp16 run's top-k ids and their probability,
  // and the probability mass outside them (bucket kTop).
  std::vector<std::array<std::int32_t, kTop>> ids;
  std::vector<std::array<float, kTop + 1>> p;
  std::vector<std::size_t> sampled;
};

/// Top-k (id, value) of one logits row, descending by value.
std::vector<std::pair<std::int32_t, float>> TopK(std::span<const float> l) {
  std::vector<std::int32_t> idx(l.size());
  for (std::size_t i = 0; i < idx.size(); ++i)
    idx[i] = static_cast<std::int32_t>(i);
  const std::size_t k = std::min<std::size_t>(kTop, idx.size());
  std::partial_sort(
      idx.begin(), idx.begin() + static_cast<long>(k), idx.end(),
      [&](std::int32_t a, std::int32_t b) { return l[a] > l[b]; });
  std::vector<std::pair<std::int32_t, float>> out(k);
  for (std::size_t i = 0; i < k; ++i)
    out[i] = {idx[i], l[idx[i]]};
  return out;
}

/// Softmax of one logits row: the k named entries, and the tail bucket that
/// holds every other token (the QUALITY.md convention).
std::array<float, kTop + 1> BucketProbabilities(
    std::span<const float> l, const std::array<std::int32_t, kTop>& ids) {
  const float mx = *std::max_element(l.begin(), l.end());
  double named = 0.0, all = 0.0;
  std::array<double, kTop> e{};
  for (std::size_t i = 0; i < kTop; ++i) {
    e[i] = std::exp(static_cast<double>(l[ids[i]]) - mx);
    named += e[i];
  }
  for (const float v : l)
    all += std::exp(static_cast<double>(v) - mx);
  std::array<float, kTop + 1> p{};
  for (std::size_t i = 0; i < kTop; ++i)
    p[i] = static_cast<float>(e[i] / all);
  p[kTop] = static_cast<float>((all - named) / all);
  return p;
}

/// The row checks of 1. above, over rows [first, first + rows) of every visit.
bool CheckStoredRows(i2::Session& s, std::size_t first, std::size_t rows,
                     std::string* why) {
  const std::size_t row_bytes = i2::kKvQ8RowBytes;
  std::vector<std::byte> buf(row_bytes * rows);
  long blocks = 0, saturated = 0, zero = 0;
  for (std::uint32_t visit = 0; visit < i2::kVisits; ++visit) {
    for (const bool value : {false, true}) {
      if (!i2::SessionStateAccess::Global(s, visit))
        continue;  // window rows are rings; the same writer fills them
      i2::SessionStateAccess::RowsOut(s, visit, value, first, first + rows,
                                      buf.data());
      for (std::size_t r = 0; r < rows; ++r) {
        const auto* row = buf.data() + r * row_bytes;
        const auto* scales =
            reinterpret_cast<const std::uint16_t*>(row);  // 32 fp16 values
        for (std::size_t b = 0; b < i2::kKvQ8Blocks; ++b) {
          // fp16 bits: exponent 0x7C00 with a zero mantissa is inf, 0x7FFF
          // patterns above it are NaN. A scale must be finite and >= 0.
          const std::uint16_t bits = scales[b];
          const bool finite = ((bits >> 10) & 0x1FU) != 0x1FU;
          if (!finite || (bits & 0x8000U) != 0) {
            *why = "scale is not a finite non-negative fp16 (visit " +
                   std::to_string(visit) + ", row " +
                   std::to_string(first + r) + ", block " + std::to_string(b) +
                   ")";
            return false;
          }
          const auto* q = reinterpret_cast<const std::int8_t*>(row) +
                          i2::kKvQ8QuantOffset + b * i2::kKvQ8Block;
          int amax = 0;
          for (std::size_t i = 0; i < i2::kKvQ8Block; ++i)
            amax = std::max(amax, std::abs(static_cast<int>(q[i])));
          ++blocks;
          if (amax == 0) {
            ++zero;
            continue;
          }
          // d = amax/127 rounds the block's largest value to +-127. A
          // mis-indexed scale or group cannot satisfy this for every block.
          // A subnormal d keeps too few mantissa bits for that identity (ggml
          // Q8_0 shares this), so the peak is only asserted where the scale is
          // a normal fp16; the model's K/V rows are O(1), far above that.
          const bool subnormal = ((bits >> 10) & 0x1FU) == 0;
          if (!subnormal && amax != 127) {
            *why = "block " + std::to_string(b) + " of visit " +
                   std::to_string(visit) + " row " + std::to_string(first + r) +
                   " peaks at |q| = " + std::to_string(amax) + ", not 127";
            return false;
          }
          ++saturated;
        }
      }
    }
  }
  std::printf("rows: %ld blocks checked, %ld saturated at 127, %ld all-zero\n",
              blocks, saturated, zero);
  if (blocks == zero) {
    *why = "no non-zero block in rows [" + std::to_string(first) + ", " +
           std::to_string(first + rows) + "): the rows were not written";
    return false;
  }
  return true;
}

struct Phase {
  std::vector<std::int32_t> top1;
  std::vector<std::vector<float>> sampled_logits;
  std::vector<std::int32_t> greedy;
  std::size_t session_bytes = 0, demand_mapped = 0, row_bytes = 0;
};

int Argmax(std::span<const float> l) {
  return static_cast<int>(std::max_element(l.begin(), l.end()) - l.begin());
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, idsf;
  std::size_t n = 512;
  int decode = 64;
  bool bytes_only = false;  // just report the per-session state bytes
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (k == "--model")
      model = next();
    else if (k == "--ids")
      idsf = next();
    else if (k == "--n")
      n = std::strtoull(next().c_str(), nullptr, 10);
    else if (k == "--decode")
      decode = std::atoi(next().c_str());
    else if (k == "--bytes-only")
      bytes_only = true;
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  if (model.empty() || idsf.empty()) {
    std::fprintf(stderr,
                 "usage: inkling2_kv_dtype_test --model GGUF --ids ids.bin "
                 "[--n N] [--decode K]\n");
    return 2;
  }
  std::ifstream f(idsf, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  const auto raw = ss.str();
  std::vector<std::int32_t> ids(raw.size() / 4);
  std::memcpy(ids.data(), raw.data(), ids.size() * 4);
  if (!bytes_only && ids.size() < n + static_cast<std::size_t>(decode) + 8) {
    std::fprintf(stderr, "need %zu ids, have %zu\n",
                 n + static_cast<std::size_t>(decode) + 8, ids.size());
    return 2;
  }
  const std::span<const std::int32_t> prompt(ids.data(), n);
  const std::size_t sample_every = n / kSamplePositions;

  gufo::core::GgufOpenOptions open;
  open.allow_unsized_tensors = true;
  std::string err;
  std::shared_ptr<const gufo::core::GgufReader> reader =
      gufo::core::GgufReader::OpenFile(model, &err, open);
  if (!reader) {
    std::fprintf(stderr, "open: %s\n", err.c_str());
    return 1;
  }

  std::array<Phase, 2> run;
  const std::array<i2::KvDtype, 2> dtypes = {i2::KvDtype::kF16,
                                             i2::KvDtype::kQ8_0};
  for (std::size_t phase = 0; phase < 2; ++phase) {
    const auto capacity =
        static_cast<std::uint32_t>(n + static_cast<std::size_t>(decode) + 64);
    auto engine = i2::Engine::Create(reader, capacity, &err, dtypes[phase]);
    if (!engine) {
      std::fprintf(stderr, "engine (%s): %s\n",
                   std::string(i2::KvDtypeName(dtypes[phase])).c_str(),
                   err.c_str());
      return 1;
    }
    if (bytes_only) {
      Phase& b = run[phase];
      b.session_bytes = engine->session_bytes();
      b.demand_mapped = engine->demand_mapped_bytes();
      b.row_bytes = engine->kv_row_bytes();
      std::printf(
          "%s: %zu B per row, session %zu B (%.3f GiB), mapped "
          "%zu B\n",
          std::string(i2::KvDtypeName(dtypes[phase])).c_str(), b.row_bytes,
          b.session_bytes, static_cast<double>(b.session_bytes) / 1073741824.0,
          b.demand_mapped);
      continue;
    }
    auto session = engine->NewSession();
    Phase& p = run[phase];
    p.session_bytes = engine->session_bytes();
    p.demand_mapped = engine->demand_mapped_bytes();
    p.row_bytes = engine->kv_row_bytes();
    const std::string name(i2::KvDtypeName(dtypes[phase]));
    std::printf("%s: %zu B per row, session %zu B (%.3f GiB), mapped %zu B\n",
                name.c_str(), p.row_bytes, p.session_bytes,
                static_cast<double>(p.session_bytes) / 1073741824.0,
                p.demand_mapped);
    std::size_t at = 0;
    engine->Forward(*session, prompt,
                    [&](std::size_t first, std::size_t count, const float* d) {
                      for (std::size_t i = 0; i < count; ++i, ++first) {
                        const std::size_t vocab = engine->config().n_vocab_text;
                        const std::span<const float> l(d + i * vocab, vocab);
                        p.top1.push_back(Argmax(l));
                        if ((first + 1) % sample_every == 0 &&
                            p.sampled_logits.size() < kSamplePositions)
                          p.sampled_logits.emplace_back(l.begin(), l.end());
                      }
                      at += count;
                    });
    (void)at;
    if (dtypes[phase] == i2::KvDtype::kQ8_0) {
      // The row check reads kKvQ8RowBytes per row; a silent f16 fallback would
      // overflow its buffer instead of failing, so pin the engine's row size.
      if (p.row_bytes != i2::kKvQ8RowBytes) {
        std::fprintf(stderr, "q8_0 phase reports %zu B rows\n", p.row_bytes);
        return 1;
      }
      std::string why;
      if (!CheckStoredRows(*session, 0, std::min<std::size_t>(n, 16), &why)) {
        std::fprintf(stderr, "stored rows: %s\n", why.c_str());
        return 1;
      }
    }

    // Greedy decode: each run follows its own tokens.
    std::int32_t next = p.top1.back();
    for (int i = 0; i < decode; ++i) {
      engine->Decode(*session, next);
      next = Argmax(session->logits());
      p.greedy.push_back(next);
      if (dtypes[phase] == i2::KvDtype::kQ8_0 && i < 3) {
        // The decode writer must leave rows that satisfy the same invariant as
        // the prefill writer's: same layout, same block saturation.
        std::string why;
        if (!CheckStoredRows(*session, n + static_cast<std::size_t>(i), 1,
                             &why)) {
          std::fprintf(stderr, "decoded rows: %s\n", why.c_str());
          return 1;
        }
      }
    }
  }

  if (bytes_only) {
    std::printf("state bytes: f16 %zu, q8_0 %zu (%.1f%%)\n",
                run[0].session_bytes, run[1].session_bytes,
                100.0 * static_cast<double>(run[1].session_bytes) /
                    static_cast<double>(run[0].session_bytes));
    return 0;
  }
  const Phase& ref = run[0];
  const Phase& q8 = run[1];
  if (ref.top1.size() != q8.top1.size()) {
    std::fprintf(stderr, "position count differs\n");
    return 1;
  }
  std::size_t same = 0;
  for (std::size_t i = 0; i < ref.top1.size(); ++i)
    same += ref.top1[i] == q8.top1[i];
  std::printf(
      "prompt top-1 agreement: %zu/%zu (%.2f%%)\n", same, ref.top1.size(),
      100.0 * static_cast<double>(same) / static_cast<double>(ref.top1.size()));

  // KL over the fp16 run's top-64 plus a tail bucket.
  double kl_sum = 0.0, kl_max = 0.0, dmax = 0.0;
  std::size_t kl_n = 0;
  for (std::size_t s = 0;
       s < ref.sampled_logits.size() && s < q8.sampled_logits.size(); ++s) {
    const std::span<const float> fr(ref.sampled_logits[s]);
    const std::span<const float> fq(q8.sampled_logits[s]);
    const auto top = TopK(fr);
    std::array<std::int32_t, kTop> top_ids{};
    for (std::size_t i = 0; i < kTop; ++i)
      top_ids[i] = top[i].first;
    const auto pr = BucketProbabilities(fr, top_ids);
    const auto pq = BucketProbabilities(fq, top_ids);
    double kl = 0.0;
    for (std::size_t i = 0; i <= kTop; ++i) {
      if (pr[i] <= 0.0f)
        continue;
      const double q = std::max<double>(pq[i], 1e-30);
      kl += pr[i] * std::log(static_cast<double>(pr[i]) / q);
    }
    kl_sum += kl;
    kl_max = std::max(kl_max, kl);
    ++kl_n;
    for (std::size_t i = 0; i < kTop; ++i)
      dmax = std::max(dmax, std::fabs(static_cast<double>(fr[top_ids[i]]) -
                                      static_cast<double>(fq[top_ids[i]])));
  }
  if (kl_n > 0)
    std::printf(
        "logit KL (fp16 || q8_0): mean %.3e  max %.3e  top-64 max |d| "
        "%.3e over %zu positions\n",
        kl_sum / static_cast<double>(kl_n), kl_max, dmax, kl_n);

  std::size_t greedy_same = 0, first_split = 0;
  bool split = false;
  for (std::size_t i = 0; i < ref.greedy.size() && i < q8.greedy.size(); ++i) {
    greedy_same += ref.greedy[i] == q8.greedy[i];
    if (!split && ref.greedy[i] != q8.greedy[i]) {
      split = true;
      first_split = i;
    }
  }
  std::printf("greedy decode agreement: %zu/%zu%s\n", greedy_same,
              std::min(ref.greedy.size(), q8.greedy.size()),
              split ? (" (same tokens up to step " +
                       std::to_string(first_split) + ", then diverged)")
                          .c_str()
                    : "");
  std::printf(
      "state bytes: f16 %zu, q8_0 %zu (%.1f%%), saved %.3f GiB per "
      "session at this context\n",
      ref.session_bytes, q8.session_bytes,
      100.0 * static_cast<double>(q8.session_bytes) /
          static_cast<double>(ref.session_bytes),
      (static_cast<double>(ref.session_bytes) -
       static_cast<double>(q8.session_bytes)) /
          1073741824.0);
  // The stored-row checks and the top-1 agreement gate this test; the greedy
  // count is reported because rounding may legitimately change a later token.
  const double agreement =
      static_cast<double>(same) / static_cast<double>(ref.top1.size());
  if (agreement < 0.95) {
    std::fprintf(stderr, "top-1 agreement %.2f%% is below 95%%\n",
                 100.0 * agreement);
    return 1;
  }
  return 0;
}
