#include "src/families/qwen/qwen4exp_engine/rocm/c11_weights.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr unsigned kPairs = 1024;
constexpr unsigned kCodedPairs = 192;  // the others take the escape code
constexpr unsigned kLanes = 32;
constexpr unsigned kSteps = kC11ChunkK / (4 * kLanes);
constexpr int kMaxField = 30;
constexpr int kMaxShift = 8;
constexpr unsigned kShifts = 2 * kMaxShift + 1;
constexpr std::uint8_t kUnfit = 0xff;

/// Field (bits 8-15, kUnfit above kMaxField) and code byte (bits 0-7) of
/// every BF16 value after HalfProjection's rounding to F16.
std::vector<std::uint16_t> FieldTable() {
  std::vector<std::uint16_t> table(1U << 16);
  for (std::uint32_t b = 0; b < table.size(); ++b) {
    const auto half = static_cast<_Float16>(std::bit_cast<float>(b << 16));
    // F16 keeps at least the bits a BF16 value has left after rounding.
    const std::uint32_t r =
        std::bit_cast<std::uint32_t>(static_cast<float>(half)) >> 16;
    const int e = static_cast<int>((r >> 7) & 0xffU);
    const int field = e == 0 ? 0 : e - 102;
    table[b] = static_cast<std::uint16_t>(
        (field > kMaxField ? kUnfit : field) << 8 | (r & 0x7fU) << 1 | r >> 15);
  }
  return table;
}

unsigned ShiftedPair(unsigned pair, int shift) {
  unsigned a = pair & 31U;
  unsigned b = pair >> 5;
  a += a != 0 ? shift : 0;
  b += b != 0 ? shift : 0;
  return a | b << 5;
}

/// Lengths of an optimal prefix code with codes of at most kC11TableBits
/// (package-merge). `weights` ascend.
std::vector<unsigned> CodeLengths(const std::vector<std::uint64_t>& weights) {
  struct Item {
    std::uint64_t weight;
    bool leaf;
  };
  const std::size_t n = weights.size();
  if (n == 1)
    return {1};
  std::vector<std::vector<Item>> levels;
  for (unsigned l = 0; l < kC11TableBits; ++l) {
    std::vector<Item> packages;
    if (l != 0) {
      const auto& below = levels.back();
      for (std::size_t i = 0; i + 1 < below.size(); i += 2)
        packages.push_back({below[i].weight + below[i + 1].weight, false});
    }
    std::vector<Item> leaves;
    for (const std::uint64_t w : weights)
      leaves.push_back({w, true});
    auto& level = levels.emplace_back(leaves.size() + packages.size());
    std::merge(leaves.begin(), leaves.end(), packages.begin(), packages.end(),
               level.begin(), [](const Item& a, const Item& b) {
                 return a.weight < b.weight;
               });
  }
  std::vector<unsigned> lengths(n, 0);
  std::size_t taken = 2 * n - 2;
  for (std::size_t l = levels.size(); l-- > 0;) {
    const auto leaves = static_cast<std::size_t>(
        std::count_if(levels[l].begin(), levels[l].begin() + taken,
                      [](const Item& i) { return i.leaf; }));
    for (std::size_t i = 0; i < leaves; ++i)
      ++lengths[i];
    taken = 2 * (taken - leaves);
  }
  return lengths;
}

/// A tensor's exponent code: per pair its bits (0-25) and their number
/// (bits 26-31), an escaped pair's raw bits included.
struct ExponentCode {
  std::array<std::uint32_t, kPairs> bits{};
  std::vector<std::uint32_t> table;
};

ExponentCode MakeCode(const std::vector<std::uint64_t>& counts) {
  std::vector<unsigned> order(kPairs);
  std::iota(order.begin(), order.end(), 0U);
  std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
    return counts[a] > counts[b];
  });
  struct Symbol {
    std::uint64_t weight;
    unsigned pair;  // kPairs: the escape code
  };
  std::vector<Symbol> symbols;
  std::uint64_t escaped =
      std::accumulate(counts.begin(), counts.end(), std::uint64_t{0});
  for (unsigned i = 0; i < kCodedPairs && counts[order[i]] != 0; ++i) {
    symbols.push_back({counts[order[i]], order[i]});
    escaped -= counts[order[i]];
  }
  symbols.push_back({std::max<std::uint64_t>(escaped, 1), kPairs});
  std::stable_sort(
      symbols.begin(), symbols.end(),
      [](const Symbol& a, const Symbol& b) { return a.weight < b.weight; });
  std::vector<std::uint64_t> weights;
  for (const Symbol& s : symbols)
    weights.push_back(s.weight);
  const auto lengths = CodeLengths(weights);
  ExponentCode code;
  code.table.assign(std::size_t{1} << kC11TableBits, 0);
  // Canonical codes, shortest (heaviest) first, read from the low bit up.
  std::uint32_t next = 0;
  unsigned length = lengths.back();
  std::uint32_t escape = 0;
  for (std::size_t i = symbols.size(); i-- > 0;) {
    next <<= lengths[i] - length;
    length = lengths[i];
    std::uint32_t reversed = 0;
    for (unsigned b = 0; b < length; ++b)
      reversed |= (next >> b & 1U) << (length - 1 - b);
    ++next;
    const unsigned pair = symbols[i].pair;
    std::uint32_t entry = length;
    if (pair == kPairs) {
      entry |= 0x80000000U;
      escape = reversed | length << 26;
    } else {
      entry |= (pair & 31U) << 16 | (pair >> 5) << 24;
      code.bits[pair] = reversed | length << 26;
    }
    for (std::uint32_t u = reversed; u < code.table.size(); u += 1U << length)
      code.table[u] = entry;
  }
  const unsigned escape_length = escape >> 26;
  for (unsigned p = 0; p < kPairs; ++p) {
    if (code.bits[p] == 0)
      code.bits[p] = (escape & 0x3ffffffU) | p << escape_length |
                     (escape_length + 10) << 26;
  }
  return code;
}

template<typename F>
void Parallel(std::size_t count, F&& body) {
  const std::size_t workers = std::min<std::size_t>(
      count,
      std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 32));
  std::vector<std::thread> threads;
  for (std::size_t w = 1; w < workers; ++w)
    threads.emplace_back(
        [&, w] { body(w, count * w / workers, count * (w + 1) / workers); });
  if (workers != 0)
    body(std::size_t{0}, std::size_t{0}, count / workers);
  for (auto& t : threads)
    t.join();
}

}  // namespace

bool EncodeC11(const std::vector<const std::uint16_t*>& rows, std::size_t cols,
               C11Host* out) {
  if (cols != kC11ChunkK && cols != 2 * std::size_t{kC11ChunkK})
    return false;
  const std::size_t m = rows.size();
  const std::size_t per_row = cols / kC11ChunkK;
  const std::size_t chunks = m * per_row;
  if (chunks == 0 || chunks % 2 != 0)
    return false;
  static const std::vector<std::uint16_t> kFields = FieldTable();
  constexpr std::size_t kWorkers = 32;

  // Rows whose exponents sit higher or lower than the tensor's share its code
  // after a shift. Choose it from the row's own field counts.
  std::vector<std::array<std::uint32_t, 32>> fields(m);
  std::atomic<bool> fits{true};
  Parallel(m, [&](std::size_t, std::size_t first, std::size_t last) {
    for (std::size_t r = first; r < last; ++r) {
      auto& h = fields[r];
      h.fill(0);
      bool unfit = false;
      for (std::size_t i = 0; i < cols; ++i) {
        const unsigned f = kFields[rows[r][i]] >> 8;
        unfit |= f == kUnfit;
        ++h[f & 31U];
      }
      if (unfit)
        fits = false;
    }
  });
  if (!fits)
    return false;
  std::vector<std::int8_t> shifts(m, 0);
  for (int pass = 0; pass < 2; ++pass) {
    std::array<double, 32> total{};
    for (std::size_t r = 0; r < m; ++r)
      for (int f = 1; f <= kMaxField; ++f)
        if (fields[r][f] != 0)
          total[f + shifts[r]] += fields[r][f];
    std::array<double, 32> cost{};
    const double sum = std::accumulate(total.begin(), total.end(), 1.0);
    for (int f = 1; f <= kMaxField; ++f)
      cost[f] = std::log2(sum / (total[f] + 1.0));
    Parallel(m, [&](std::size_t, std::size_t first, std::size_t last) {
      for (std::size_t r = first; r < last; ++r) {
        double best = std::numeric_limits<double>::infinity();
        for (int s = -kMaxShift; s <= kMaxShift; ++s) {
          double bits = 0;
          for (int f = 1; f <= kMaxField; ++f) {
            if (fields[r][f] == 0)
              continue;
            bits += f + s < 1 || f + s > kMaxField
                        ? std::numeric_limits<double>::infinity()
                        : fields[r][f] * cost[f + s];
          }
          // The unshifted row wins a tie.
          if (bits < best || (s == 0 && bits <= best)) {
            best = bits;
            shifts[r] = static_cast<std::int8_t>(s);
          }
        }
      }
    });
  }
  fields = {};

  const auto fields_of = [&](std::size_t r, std::size_t at) {
    return static_cast<unsigned>(kFields[rows[r][at]] >> 8 |
                                 kFields[rows[r][at + 1]] >> 8 << 5);
  };
  std::vector<std::vector<std::uint64_t>> counted(
      kWorkers, std::vector<std::uint64_t>(kShifts * kPairs, 0));
  Parallel(m, [&](std::size_t w, std::size_t first, std::size_t last) {
    for (std::size_t r = first; r < last; ++r) {
      std::uint64_t* row = counted[w].data() + (shifts[r] + kMaxShift) * kPairs;
      for (std::size_t i = 0; i < cols; i += 2)
        ++row[fields_of(r, i)];
    }
  });
  std::vector<std::uint64_t> counts(kPairs, 0);
  for (const auto& c : counted)
    for (unsigned s = 0; s < kShifts; ++s)
      for (unsigned p = 0; p < kPairs; ++p)
        if (const auto n = c[s * kPairs + p]; n != 0)
          counts[ShiftedPair(p, static_cast<int>(s) - kMaxShift)] += n;
  const ExponentCode code = MakeCode(counts);
  std::vector<std::array<std::uint32_t, kPairs>> coded(kShifts);
  for (unsigned s = 0; s < kShifts; ++s)
    for (unsigned p = 0; p < kPairs; ++p)
      coded[s][p] =
          code.bits[ShiftedPair(p, static_cast<int>(s) - kMaxShift) % kPairs];

  auto& parts = out->parts;
  parts.resize(kWorkers);
  for (auto& part : parts) {
    part.data.clear();
    part.lengths.clear();
    part.streams.clear();
    part.longest = part.window = 0;
    part.shortest = std::numeric_limits<unsigned>::max();
  }
  const std::size_t units = chunks / 2;
  Parallel(units, [&](std::size_t w, std::size_t first, std::size_t last) {
    C11Host::Part& part = parts[w];
    part.data.reserve((last - first) * (kC11CodeWords + kC11CodeWords * 3 / 8));
    std::array<std::uint32_t, 2 * kC11ChunkK * 21 / 64 + 2> stream;
    for (std::size_t u = first; u < last; ++u) {
      const std::size_t at = part.data.size();
      part.data.resize(at + kC11CodeWords);
      auto* codes = reinterpret_cast<std::uint8_t*>(part.data.data() + at);
      for (std::size_t c = 2 * u; c < 2 * u + 2; ++c) {
        const std::size_t r = c / per_row;
        const std::uint16_t* src = rows[r] + c % per_row * kC11ChunkK;
        const auto& bits_of = coded[shifts[r] + kMaxShift];
        std::uint64_t window = 0;
        unsigned held = 2;  // the unused bits before the first lane
        std::size_t words = 0;
        for (unsigned lane = 0; lane < kLanes; ++lane) {
          const std::size_t begin = words * 32 + held;
          for (unsigned s = 0; s < kSteps; ++s) {
            const std::uint16_t* v = src + s * 128 + lane * 4;
            for (unsigned i = 0; i < 4; i += 2) {
              const std::uint32_t a = kFields[v[i]];
              const std::uint32_t b = kFields[v[i + 1]];
              auto* code_bytes = codes + (v - src) + i;
              code_bytes[0] = static_cast<std::uint8_t>(a);
              code_bytes[1] = static_cast<std::uint8_t>(b);
              const std::uint32_t e = bits_of[a >> 8 | b >> 8 << 5];
              window |= std::uint64_t{e & 0x3ffffffU} << held;
              held += e >> 26;
              if (held >= 32) {
                stream[words++] = static_cast<std::uint32_t>(window);
                window >>= 32;
                held -= 32;
              }
            }
          }
          const auto length = static_cast<unsigned>(words * 32 + held - begin);
          part.lengths.push_back(static_cast<std::uint16_t>(length));
          part.longest = std::max(part.longest, length);
          part.shortest = std::min(part.shortest, length);
          part.window =
              std::max(part.window,
                       static_cast<unsigned>((begin - 2) % 32) + 2 + length);
        }
        if (held != 0)
          stream[words++] = static_cast<std::uint32_t>(window);
        codes += kC11ChunkK;
        const std::size_t code_at =
            codes - reinterpret_cast<std::uint8_t*>(part.data.data());
        part.streams.push_back(static_cast<std::uint32_t>(part.data.size()));
        part.data.insert(part.data.end(), stream.begin(),
                         stream.begin() + static_cast<std::ptrdiff_t>(words));
        codes = reinterpret_cast<std::uint8_t*>(part.data.data()) + code_at;
      }
    }
  });
  C11Host::Part all;
  all.shortest = std::numeric_limits<unsigned>::max();
  std::size_t words = 0;
  for (const auto& p : parts) {
    if (p.lengths.empty())
      continue;
    all.longest = std::max(all.longest, p.longest);
    all.shortest = std::min(all.shortest, p.shortest);
    all.window = std::max(all.window, p.window);
    words += p.data.size();
  }
  // The highest lane position in a chunk and a length offset each take one
  // halfword or byte in the kernel; the position fits by the window bound.
  if (all.window > kC11StreamWords * 32 || all.longest - all.shortest > 255 ||
      words >= std::size_t{1} << 26 ||
      static_cast<double>(words) * 32 >
          kC11MaxBits * static_cast<double>(m * cols))
    return false;
  out->table = code.table;
  out->min_length = all.shortest;
  out->header_bytes = units * kC11HeaderBytes;
  out->data_words = words + kC11TailWords;
  if (out->headers.size() < out->header_bytes)
    out->headers.resize(out->header_bytes);
  if (out->data.size() < out->data_words)
    out->data.resize(out->data_words);
  std::fill_n(out->data.begin() + static_cast<std::ptrdiff_t>(words),
              kC11TailWords, 0U);
  std::vector<std::size_t> starts(kWorkers, 0);
  for (std::size_t w = 1; w < kWorkers; ++w)
    starts[w] = starts[w - 1] + parts[w - 1].data.size();
  Parallel(units, [&](std::size_t w, std::size_t first, std::size_t last) {
    const auto& part = parts[w];
    std::memcpy(out->data.data() + starts[w], part.data.data(),
                part.data.size() * sizeof(std::uint32_t));
    for (std::size_t u = first; u < last; ++u) {
      std::uint8_t* header = out->headers.data() + u * kC11HeaderBytes;
      for (std::size_t h = 0; h < 2; ++h) {
        const std::size_t c = (u - first) * 2 + h;
        const std::size_t r = (2 * u + h) / per_row;
        const auto position = static_cast<std::uint32_t>(
            (starts[w] + part.streams[c]) |
            static_cast<std::size_t>(shifts[r] + 16) << 26);
        std::memcpy(header + 4 * h, &position, sizeof(position));
        for (unsigned lane = 0; lane < kLanes; ++lane)
          header[8 + 2 * lane + h] = static_cast<std::uint8_t>(
              part.lengths[c * kLanes + lane] - out->min_length);
      }
    }
  });
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
