#include "src/platform/npu/bfp_gemm.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "src/platform/npu/host_ops.hpp"
#include "src/platform/os/module.hpp"

// bfpgemm.py's layouts. A matrix pads to Kp (a multiple of 512 inputs) by Np
// (a multiple of 1024 outputs, G groups) and lies in the arena as the eight
// core columns read it: [column c][group][k block of 64][tile of 2304 words],
// tile = the 1x2 8x8-block shuffle of the 64 x 128 slice (Lc = 8 group + c).
//
// Rows are staged in blocks of up to 64 bands of 512 rows, laid out as
// [core row][band][K / 512][128][512] bf16. A band holds rows of one call; a
// block holds either consecutive bands of one call or one band of each of
// several calls of the same shape whose matrices lie at a constant arena
// stride (a batch, such as per-head attention products). A job is one band by
// up to `ng` groups, or one group by up to `nb` bands (the matrix advancing by
// `b_rep` words per band, 0 within one call); its output comes back as
// [column][tile][512][128] bf16, tiles in the job's order.
namespace gufo::npu {
namespace {

constexpr int kGroup = 1024, kKc = 512, kKb = 64;
// Rows per band of the two programs: bfpgemm (512) and bfpgemm_s (128).
constexpr int kBands[2] = {512, 128};
// Runs whose calls all have at most this many rows use bfpgemm_s.
constexpr int kSmallRows = 128;
constexpr int kMaxRepeat = 64, kMaxWrap = 1023;         // shim BD limits
constexpr std::size_t kMaxStep = std::size_t(1) << 20;  // in words
constexpr std::size_t kTileWords = 2304;
constexpr std::size_t kABytes = std::size_t(64) << 20, kCBytes = std::size_t(64)
                                                                 << 20;
constexpr unsigned kArgA = 3, kArgW = 4, kArgC = 5;
constexpr std::size_t kLaneWords = std::size_t(1) << 18;
constexpr int kLanes = 6;
constexpr std::size_t kMaxArenaBytes = std::size_t(512) << 22;  // bfpgemm.py W
constexpr int kScratchIds = 1 << 16;  // ids per scratch region
// Scalars: ng nb kb tiles nb*kc ng*kb b_rep a_base a_row b_base b_col c_base
// c_col t1 t2 t3. t1, t2, t3: the tiles core columns 2-3, 4-5 and 6-7
// compute and drain: all of them, or 1 when those columns have no outputs in
// the job (they then only pass the other tiles' A and B objects and drain one
// unused tile, since DMA sizes cannot be 0).
constexpr int kScalars = 16;
constexpr int kVar[3] = {7, 9, 11};  // the offsets; the rest is the shape

struct Matrix {
  int n{}, k{}, kp{}, groups{};
  std::size_t b_words{};
};

struct BandSrc {
  std::size_t call;
  int r0, nr;  // the call's rows [r0, r0 + nr)
};

struct Block {
  std::vector<BandSrc> bands;
  int kc;
  std::size_t a_words;
};

struct Job {
  Matrix m;  // of the job's first band
  std::size_t block;
  int g0, ng, b0, nb;
  std::size_t b_rep;  // arena words between the matrices of consecutive bands
  std::size_t c_words;
  int Tiles() const { return ng * nb; }
  // Where tile t of core column col lands: group, band (in the block) and
  // first output.
  void Place(int t, int col, int* g, int* band, int* n0) const {
    *g = g0 + (nb == 1 ? t : 0);
    *band = b0 + (nb == 1 ? 0 : t);
    *n0 = (*g * 8 + col) * 128;
  }
};

struct Dispatch {
  std::vector<Block> blocks;
  std::vector<Job> jobs;
  std::size_t a_end{}, c_end{};
};

// Staging buffers of one thread's dispatches.
struct Lane {
  Buffer a, c;
  Instructions ins[2];  // the current dispatch's stream, per program
  // Rows last written per band of each staged block slot (word offset), with
  // the block's kc: padding rows only need zeroing where an earlier block
  // wrote.
  std::map<std::size_t, std::pair<int, std::vector<int>>> a_rows;
  bool busy{};
};

struct Region {
  std::size_t begin, end, cursor;  // arena words
  std::vector<Matrix> matrices;
  // UploadMany's f32 rows of gathered views, kept: fresh large allocations
  // fault in every page again.
  std::vector<float> staging;
};

Matrix Shape(int n, int k) {
  return Matrix{n, k, (k + kKc - 1) / kKc * kKc, (n + kGroup - 1) / kGroup, 0};
}

std::size_t Words(const Matrix& m) {
  return std::size_t(m.groups) * 8 * std::size_t(m.kp / kKb) * kTileWords;
}

float FromBf16(std::uint16_t h) {
  return std::bit_cast<float>(std::uint32_t(h) << 16);
}

}  // namespace

void BfpGemm::EncodeBlock(const float* values, std::uint8_t* out) {
  host::EncodeBfp16Block(values, out);
}

struct BfpGemm::Impl {
  // Per job shape: the stream at zero offsets and how its words change with
  // the A, W and C offsets (dispatch_generate is linear in them).
  struct Template {
    std::vector<std::uint32_t> words;
    std::vector<Instructions::Patch> patches[3];
  };
  // One program: bfpgemm (512-row bands) or bfpgemm_s (128-row bands). Both
  // read the same weight arena and staging buffers.
  struct Mode {
    Program program;
    DispatchLibrary generate;
    std::map<std::array<std::int32_t, kScalars - 3>, Template> templates;
    int band{};           // rows per band
    std::size_t strip{};  // words of one core row's 512-wide K chunk of A
    bool loaded{};
  };
  Mode modes[2];
  Buffer arena;
  // Switching programs costs about 2.3 ms, so bfpgemm_s takes over only after
  // kSmallStreak consecutive short Runs and hands back at the first long one.
  std::mutex mode_mutex;
  int current_mode{}, small_streak{};
  static constexpr int kSmallStreak = 4;

  Mode& Choose(int max_rows) {
    std::lock_guard lock(mode_mutex);
    if (!modes[1].loaded || max_rows > kSmallRows) {
      small_streak = 0;
      current_mode = 0;
    } else if (current_mode == 1 || ++small_streak >= kSmallStreak) {
      current_mode = 1;
    }
    return modes[current_mode];
  }
  // Guards the matrix tables, the arena cursor, the regions and templates.
  std::mutex mutex;
  std::size_t arena_used{};
  std::deque<Matrix> matrices;
  // The shapes in UseArena's manifest; Adopt takes those past `matrices`.
  std::vector<std::uint64_t> saved;
  std::deque<Region> regions;
  Lane lanes[kLanes];
  // Gives a lane staging buffers of at least these sizes: the first lane all it
  // can ever need at Open, the others what their dispatches do, since most
  // callers never need them or only for small products. One that grows takes at
  // least twice its size, so that it seldom does.
  void Stage(Lane& lane, std::size_t a_bytes, std::size_t c_bytes) const {
    constexpr std::size_t kStep = std::size_t(4) << 20;
    const auto grow = [&](Buffer& buffer, std::size_t bytes, std::size_t most,
                          unsigned arg) {
      if (buffer.size() >= bytes)
        return false;
      bytes = std::max((bytes + kStep - 1) / kStep * kStep, buffer.size() * 2);
      buffer = {};  // before the new one, not to hold both
      buffer = modes[0].program.Allocate(std::min(bytes, most), arg);
      return true;
    };
    if (grow(lane.a, a_bytes, kABytes, kArgA))
      lane.a_rows.clear();  // nothing is written there yet
    grow(lane.c, c_bytes, kCBytes, kArgC);
  }
  std::mutex lane_mutex;
  std::condition_variable lane_free;
  bool profile{std::getenv("GUFO_NPU_PROFILE") != nullptr};
  // NPU busy time: the union of in-flight dispatches (profile only).
  std::mutex busy_mutex;
  int inflight{};
  std::chrono::steady_clock::time_point busy_since;
  double busy_us{};
  void Begin() {
    std::lock_guard lock(busy_mutex);
    if (inflight++ == 0)
      busy_since = std::chrono::steady_clock::now();
  }
  void End() {
    std::lock_guard lock(busy_mutex);
    if (--inflight == 0)
      busy_us += std::chrono::duration<double, std::micro>(
                     std::chrono::steady_clock::now() - busy_since)
                     .count();
  }

  // Where tile t (of 8 groups kb) of matrix `m` lies in the arena at `to`, its
  // K block `lr` and output tile `lc`; null when the tile is all padding (then
  // zeroed).
  static std::uint8_t* TileAt(std::byte* to, const Matrix& m, std::size_t t,
                              int* lr, int* lc) {
    const int kb = m.kp / kKb;
    *lr = int(t % std::size_t(kb));
    const int cg = int(t / std::size_t(kb));
    const int col = cg / m.groups, g = cg % m.groups;
    *lc = 8 * g + col;
    auto* base = reinterpret_cast<std::uint8_t*>(to) + m.b_words * 4;
    std::uint8_t* out =
        base + ((std::size_t(col) * std::size_t(m.groups) + std::size_t(g)) *
                    std::size_t(kb) +
                std::size_t(*lr)) *
                   kTileWords * 4;
    if (*lc * 128 >= m.n || *lr * kKb >= m.k) {  // all padding
      std::memset(out, 0, kTileWords * 4);
      return nullptr;
    }
    return out;
  }

  // Encodes tile t (of 8 groups kb) of matrix `m` from rows w[o * ld + i] into
  // the arena at `to`.
  static void EncodeTile(std::byte* to, const Matrix& m, const float* w,
                         std::size_t ld, std::size_t t, std::uint8_t* tile) {
    int lr, lc;
    std::uint8_t* out = TileAt(to, m, t, &lr, &lc);
    if (!out)
      return;
    std::uint8_t* dst = tile;
    float v[8];
    // [superblock 8][block row 8][b 2][c 8]: 8 consecutive k at one n.
    for (int sb = 0; sb < 8; ++sb)
      for (int br = 0; br < 8; ++br) {
        const int k0 = lr * kKb + br * 8;
        const int nn0 = lc * 128 + sb * 16;
        if (nn0 + 16 <= m.n && k0 + 8 <= m.k) {  // 16 full blocks, one per row
          host::EncodeBfp16Blocks(w + std::size_t(nn0) * ld + std::size_t(k0),
                                  16, dst, 9, ld);
          dst += 16 * 9;
          continue;
        }
        for (int b = 0; b < 2; ++b)
          for (int cc = 0; cc < 8; ++cc, dst += 9) {
            const int nn = lc * 128 + sb * 16 + b * 8 + cc;
            const float* src = w + std::size_t(nn) * ld + std::size_t(k0);
            if (nn < m.n && k0 + 8 <= m.k) {
              EncodeBlock(src, dst);
              continue;
            }
            if (nn >= m.n || k0 >= m.k) {
              std::memset(dst, 0, 9);
              continue;
            }
            for (int r = 0; r < 8; ++r)
              v[r] = (nn < m.n && k0 + r < m.k) ? src[r] : 0.0f;
            EncodeBlock(v, dst);
          }
      }
    std::memcpy(out, tile, kTileWords * 4);
  }

  // As EncodeTile, from bf16 elements w[o * rs + i * cs]: rows (cs = 1) or a
  // transposed view (rs = 1), encoded without an f32 copy of the matrix.
  void EncodeTileBf16(const Matrix& m, const std::uint16_t* w, std::size_t rs,
                      std::size_t cs, std::size_t t, std::uint8_t* tile) {
    int lr, lc;
    std::uint8_t* out = TileAt(arena.data(), m, t, &lr, &lc);
    if (!out)
      return;
    std::uint8_t* dst = tile;
    float v[16][8];  // 16 outputs by 8 inputs: one block row
    for (int sb = 0; sb < 8; ++sb)
      for (int br = 0; br < 8; ++br, dst += 16 * 9) {
        const int k0 = lr * kKb + br * 8;
        const int nn0 = lc * 128 + sb * 16;
        const bool full = nn0 + 16 <= m.n && k0 + 8 <= m.k;
        if (full && cs == 1) {
          for (int j = 0; j < 16; ++j)
            host::Bf16ToFloat(w + std::size_t(nn0 + j) * rs + std::size_t(k0),
                              v[j], 8);
        } else if (full && rs == 1) {
          // 8 runs of 16 consecutive outputs, one per input.
          float run[8][16];
          for (int i = 0; i < 8; ++i)
            host::Bf16ToFloat(w + std::size_t(nn0) + std::size_t(k0 + i) * cs,
                              run[i], 16);
          for (int j = 0; j < 16; ++j)
            for (int i = 0; i < 8; ++i)
              v[j][i] = run[i][j];
        } else {
          for (int j = 0; j < 16; ++j)
            for (int i = 0; i < 8; ++i)
              v[j][i] = nn0 + j < m.n && k0 + i < m.k
                            ? host::Bf16ToFloat(w[std::size_t(nn0 + j) * rs +
                                                  std::size_t(k0 + i) * cs])
                            : 0.0f;
        }
        host::EncodeBfp16Blocks(v[0], 16, dst, 9, 8);
      }
    std::memcpy(out, tile, kTileWords * 4);
  }

  static std::size_t Tiles(const Matrix& m) {
    return std::size_t(8) * std::size_t(m.groups) * std::size_t(m.kp / kKb);
  }

  // Packs matrix `m` (placed at m.b_words) from row-major f32 rows
  // w[o * ld + i] into the arena.
  void Encode(const Matrix& m, const float* w, std::size_t ld) {
    host::ParallelFor(Tiles(m), 4, [&](std::size_t lo, std::size_t hi) {
      std::vector<std::uint8_t> tile(kTileWords * 4);
      for (std::size_t t = lo; t < hi; ++t)
        EncodeTile(arena.data(), m, w, ld, t, tile.data());
    });
    arena.ToDevice(m.b_words * 4, Words(m) * 4);
  }

  // A manifest's entry for an n x k matrix.
  static std::uint64_t Entry(int n, int k) {
    return std::uint64_t(std::uint32_t(n)) << 32 | std::uint32_t(k);
  }

  // Covers how this build packs, by packing a small matrix, and the shapes. A
  // change to the encoder or the tile order changes it without a version
  // number to remember. FNV-1a over words.
  static std::uint64_t Digest(std::span<const std::uint64_t> shapes) {
    const auto mix = [](std::uint64_t h, std::uint64_t word) {
      return (h ^ word) * 0x100000001b3;
    };
    static const std::uint64_t packing = [&] {
      const Matrix m = Shape(1700, 600);  // two groups, two K chunks, padding
      std::vector<float> w(std::size_t(m.n) * std::size_t(m.k));
      for (std::size_t i = 0; i < w.size(); ++i)
        w[i] = float(std::int32_t(std::uint32_t(i) * 2654435761u)) / 65536.0f;
      std::vector<std::uint32_t> words(Words(m));
      std::vector<std::uint8_t> tile(kTileWords * 4);
      for (std::size_t t = 0; t < Tiles(m); ++t)
        EncodeTile(reinterpret_cast<std::byte*>(words.data()), m, w.data(),
                   std::size_t(m.k), t, tile.data());
      std::uint64_t h = 0xcbf29ce484222325;
      for (const std::uint32_t word : words)
        h = mix(h, word);
      return h;
    }();
    std::uint64_t h = packing;
    for (const std::uint64_t shape : shapes)
      h = mix(h, shape);
    return h;
  }

  // Places an n x k matrix at the arena's cursor: the next one of a saved
  // arena (`adopt`) or a new one.
  Matrix Reserve(int n, int k, bool adopt, int* id) {
    if (n <= 0 || k <= 0)
      throw Error("BfpGemm: empty matrix");
    Matrix m = Shape(n, k);
    if (m.kp / kKb > kMaxWrap)
      throw Error("BfpGemm: k is too large");
    std::lock_guard lock(mutex);
    const std::size_t next = matrices.size();
    if (adopt ? next >= saved.size() || saved[next] != Entry(n, k)
              : next < saved.size())
      throw Error(adopt ? "BfpGemm: the saved arena has another matrix here"
                        : "BfpGemm: the saved arena's matrices come first");
    const std::size_t limit =
        regions.empty() ? arena.size() / 4 : regions.back().begin;
    if (arena_used + Words(m) > limit)
      throw Error("BfpGemm: the weight arena is full");
    m.b_words = arena_used;
    arena_used += Words(m);
    matrices.push_back(m);
    *id = int(matrices.size()) - 1;
    return m;
  }

  int Upload(int n, int k, const float* w, std::size_t ld) {
    int id;
    Encode(Reserve(n, k, false, &id), w, ld);
    return id;
  }

  // Under `mutex`.
  Matrix Resolve(int id) const {
    if (id >= 0)
      return matrices.at(std::size_t(id));
    const int r = (-id - 1) / kScratchIds, i = (-id - 1) % kScratchIds;
    return regions.at(std::size_t(r)).matrices.at(std::size_t(i));
  }

  // Appends `block` and its jobs to the plan. A job that no longer fits
  // the C buffer starts a new dispatch, which stages the block again.
  static void Add(const Mode& md, std::vector<Dispatch>& plan,
                  const Block& block, const std::vector<Job>& jobs) {
    const std::size_t a_words =
        block.bands.size() * 4 * std::size_t(block.kc) * md.strip;
    if (a_words * 4 > kABytes)
      throw Error("BfpGemm: one block exceeds the staging buffers");
    bool staged = false;
    for (Job j : jobs) {
      const std::size_t words =
          std::size_t(j.Tiles()) * 8 * std::size_t(md.band) * 64;
      if (words * 4 > kCBytes)
        throw Error("BfpGemm: one job exceeds the staging buffers");
      Dispatch* d = &plan.back();
      const bool fits =
          (staged ? d->a_end : d->a_end + a_words) * 4 <= kABytes &&
          (d->c_end + words) * 4 <= kCBytes;
      if (!fits) {
        if (!d->jobs.empty()) {
          plan.emplace_back();
          d = &plan.back();
        }
        staged = false;
      }
      if (!staged) {
        d->blocks.push_back(block);
        d->blocks.back().a_words = d->a_end;
        d->a_end += a_words;
        staged = true;
      }
      j.block = d->blocks.size() - 1;
      j.c_words = d->c_end;
      d->c_end += words;
      d->jobs.push_back(j);
    }
  }

  std::vector<Dispatch> Plan(const Mode& md, std::span<const Call> calls,
                             const std::vector<Matrix>& resolved) const {
    const int kBand = md.band;
    std::vector<Dispatch> plan(1);
    for (std::size_t i = 0; i < calls.size();) {
      const Matrix& m = resolved[i];
      const int kc = m.kp / kKc, kb = m.kp / kKb;
      // A batch: single-band calls of one output group and the same padded
      // k, matrices at a constant positive stride.
      std::size_t end = i + 1;
      if (calls[i].rows <= kBand && m.groups == 1) {
        const std::size_t batch_max = std::min<std::size_t>(
            kMaxRepeat,
            kABytes / (std::size_t(4) * std::size_t(kc) * md.strip * 4));
        while (end < calls.size() && end - i < batch_max &&
               std::size_t(kc) * (end - i + 1) <= std::size_t(kMaxWrap)) {
          const Matrix& e = resolved[end];
          if (calls[end].rows > kBand || calls[end].rows <= 0 || e.kp != m.kp ||
              e.groups != 1)
            break;
          const std::size_t stride = resolved[i + 1].b_words - m.b_words;
          if (resolved[i + 1].b_words <= m.b_words || stride > kMaxStep ||
              e.b_words != m.b_words + stride * (end - i))
            break;
          ++end;
        }
      }
      if (end - i > 1) {
        Block block{{}, kc, 0};
        for (std::size_t c = i; c < end; ++c)
          block.bands.push_back({c, 0, calls[c].rows});
        Job job{
            m, 0, 0, 1, 0, int(end - i), resolved[i + 1].b_words - m.b_words,
            0};
        std::vector<Job> jobs{job};
        Add(md, plan, block, jobs);
        i = end;
        continue;
      }
      const int bands_total = (calls[i].rows + kBand - 1) / kBand;
      // Bands per block: the shim's repeat limit and the A staging buffer.
      const int bands_max = std::max(
          1, std::min<int>(kMaxRepeat,
                           int(kABytes / (std::size_t(4) * std::size_t(kc) *
                                          md.strip * 4))));
      const int bands_cap = bands_max;
      for (int bb = 0; bb < bands_total; bb += bands_cap) {
        const int bands = std::min(bands_cap, bands_total - bb);
        Block block{{}, kc, 0};
        for (int b = 0; b < bands; ++b) {
          const int r0 = (bb + b) * kBand;
          block.bands.push_back({i, r0, std::min(kBand, calls[i].rows - r0)});
        }
        // One band by many groups, or one group by many bands: whichever
        // takes fewer jobs.
        std::vector<Job> jobs;
        if (bands == 1 || bands <= m.groups) {
          const int ng_max = std::max(1, std::min(kMaxRepeat, kMaxWrap / kb));
          for (int b = 0; b < bands; ++b)
            for (int g0 = 0; g0 < m.groups; g0 += ng_max)
              jobs.push_back(
                  Job{m, 0, g0, std::min(ng_max, m.groups - g0), b, 1, 0, 0});
        } else {
          for (int g = 0; g < m.groups; ++g)
            jobs.push_back(Job{m, 0, g, 1, 0, bands, 0, 0});
        }
        Add(md, plan, block, jobs);
      }
      ++i;
    }
    return plan;
  }

  std::vector<std::uint32_t> Generate(const Mode& md,
                                      const std::int32_t* s) const {
    try {
      const auto w =
          md.generate.Generate(std::span<const std::int32_t>(s, kScalars));
      if (w.size() > 4)
        return {w.begin(), w.end()};
    } catch (const Error&) {
    }
    std::string list;
    for (int i = 0; i < kScalars; ++i)
      list += (i ? " " : "") + std::to_string(s[i]);
    throw Error("BfpGemm: instruction generation failed for " + list);
  }

  // Under `mutex`: the template of one job's shape, checked against a direct
  // generation at its first offsets.
  const Template& TemplateFor(Mode& md, const std::int32_t* s) {
    std::array<std::int32_t, kScalars - 3> key{};
    for (int i = 0, j = 0; i < kScalars; ++i)
      if (i != kVar[0] && i != kVar[1] && i != kVar[2])
        key[std::size_t(j++)] = s[i];
    if (auto it = md.templates.find(key); it != md.templates.end())
      return it->second;
    std::int32_t z[kScalars];
    std::copy(s, s + kScalars, z);
    for (int v : kVar)
      z[v] = 0;
    Template t;
    t.words = Generate(md, z);
    for (int i = 0; i < 3; ++i) {
      std::int32_t one[kScalars];
      std::copy(z, z + kScalars, one);
      one[kVar[i]] = 1;
      t.patches[i] = DiffInstructions(t.words, Generate(md, one));
    }
    std::vector<std::uint32_t> check = t.words;
    for (int i = 0; i < 3; ++i)
      for (const auto& p : t.patches[i])
        check[p.index] += std::uint32_t(s[kVar[i]]) * p.delta;
    if (check != Generate(md, s))
      throw Error("BfpGemm: instruction streams are not linear in offsets");
    return md.templates.emplace(key, std::move(t)).first->second;
  }

  // Writes the concatenated stream of a dispatch's jobs into the lane.
  void Stream(Mode& md, Instructions& ins,
              const std::vector<std::int32_t>& scalars) {
    std::vector<std::uint32_t> txn(4, 0);
    std::uint32_t ops = 0;
    {
      std::lock_guard lock(mutex);
      for (std::size_t i = 0; i < scalars.size(); i += kScalars) {
        const std::int32_t* s = scalars.data() + i;
        const Template& t = TemplateFor(md, s);
        const std::size_t at = txn.size();
        txn.insert(txn.end(), t.words.begin() + 4, t.words.end());
        for (int v = 0; v < 3; ++v)
          for (const auto& p : t.patches[v])
            txn[at + p.index - 4] += std::uint32_t(s[kVar[v]]) * p.delta;
        if (ops == 0)
          txn[0] = t.words[0], txn[1] = t.words[1];
        ops += t.words[2];
      }
    }
    txn[2] = ops;
    txn[3] = std::uint32_t(txn.size() * 4);
    if (txn.size() > ins.capacity())
      ins = md.program.AllocateInstructions(txn.size() * 2);
    ins.Assign(txn);
  }

  // Stages the blocks' rows as bfp16 in the order the cores read them: per
  // core row r (128 rows), band and 512-wide K chunk, 32 sub-tile objects
  // [k block 8][32-row sub-tile 4] of 2304 bytes, each [row pair 2][column
  // block 8][half 2][row 8] groups of 8 k values.
  void Pack(const Mode& md, Lane& lane, const Dispatch& d,
            std::span<const Call> calls, const std::vector<Matrix>& resolved) {
    const int kBand = md.band;
    const std::size_t core_rows = std::size_t(md.band) / 4,
                      subs = core_rows / 32;
    struct Item {
      const Block* block;
      int band, i0, i1;
    };
    std::vector<Item> items;
    // Byte offset and size of each block up to its last written core row: a
    // flush costs time per cache line, so unused rows stay out of it.
    std::vector<std::pair<std::size_t, std::size_t>> staged;
    for (const Block& b : d.blocks) {
      std::vector<int> rows;
      for (const BandSrc& s : b.bands)
        rows.push_back(s.nr);
      auto it = lane.a_rows.find(b.a_words);
      const bool known = it != lane.a_rows.end() && it->second.first == b.kc &&
                         it->second.second.size() == rows.size();
      int written = 0;
      for (std::size_t band = 0; band < rows.size(); ++band) {
        const int end =
            known ? std::max(rows[band], it->second.second[band]) : kBand;
        written = std::max(written, end);
        for (int i0 = 0; i0 < end; i0 += 32)
          items.push_back({&b, int(band), i0, std::min(end, i0 + 32)});
      }
      staged.emplace_back(b.a_words * 4,
                          (std::size_t(written) + core_rows - 1) / core_rows *
                              rows.size() * std::size_t(b.kc) * md.strip * 4);
      lane.a_rows[b.a_words] = {b.kc, std::move(rows)};
    }
    auto* a8 = reinterpret_cast<std::uint8_t*>(lane.a.data());
    host::ParallelFor(items.size(), 1, [&](std::size_t lo, std::size_t hi) {
      float pad[kKb];
      for (std::size_t t = lo; t < hi; ++t) {
        const Item& it = items[t];
        const Block& b = *it.block;
        const BandSrc& src = b.bands[std::size_t(it.band)];
        const Call& call = calls[src.call];
        const std::size_t k = std::size_t(resolved[src.call].k);
        const std::size_t bands = b.bands.size(), kc = std::size_t(b.kc);
        for (int i = it.i0; i < it.i1; ++i) {
          const std::size_t r = std::size_t(i) / core_rows,
                            ri = std::size_t(i) % core_rows;
          const std::size_t sub = ri / 32, rs = ri % 32;
          const std::size_t rp = rs / 16, half = (rs % 16) / 8, rr = rs % 8;
          const bool live = i < src.nr;
          const std::size_t at = std::size_t(src.r0 + i) * k;
          for (std::size_t q = 0; q < kc; ++q) {
            std::uint8_t* chunk =
                a8 +
                (b.a_words +
                 ((r * bands + std::size_t(it.band)) * kc + q) * md.strip) *
                    4;
            for (std::size_t kb = 0; kb < 8; ++kb) {
              // 8 blocks of this row's k block, 144 bytes apart.
              std::uint8_t* out = chunk + (kb * subs + sub) * 2304 +
                                  (rp * 16 + half) * 72 + rr * 9;
              const std::size_t k0 = q * kKc + kb * kKb;
              if (!live || k0 >= k) {  // padding: zero blocks
                for (std::size_t b = 0; b < 8; ++b)
                  std::memset(out + b * 144, 0, 9);
                continue;
              }
              if (k0 + kKb <= k) {
                if (call.x16)
                  host::EncodeBfp16BlocksBf16(call.x16 + at + k0, 8, out, 144);
                else
                  host::EncodeBfp16Blocks(call.x + at + k0, 8, out, 144);
                continue;
              }
              for (std::size_t j = 0; j < std::size_t(kKb); ++j) {
                const std::size_t kk = k0 + j;
                pad[j] = !live || kk >= k ? 0.0f
                         : call.x16       ? host::Bf16ToFloat(call.x16[at + kk])
                                          : call.x[at + kk];
              }
              host::EncodeBfp16Blocks(pad, 8, out, 144);
            }
          }
        }
      }
    });
    for (const auto& [offset, bytes] : staged)
      lane.a.ToDevice(offset, bytes);
  }

  // Copies the jobs' output tiles into their calls' rows: one work item per
  // (job, column, tile) and block of 64 rows, read in place (host_only
  // buffers are cached host memory). Only rows that are read get invalidated:
  // by the items themselves, so the workers share that cost, or up front where
  // a buffer takes one sync at a time.
  void Unpack(const Mode& md, Lane& lane, const Dispatch& d,
              std::span<const Call> calls,
              const std::vector<Matrix>& resolved) {
    const int kBand = md.band;
    struct Item {
      const Job* job;
      int col, tile, r0, r1;
    };
    std::vector<Item> items;
    // Where a buffer takes one sync at a time: byte offset and size of the
    // rows to invalidate. A tile that starts where the one before ends joins
    // its range, so full tiles, which lie end to end, take one call.
    std::vector<std::pair<std::size_t, std::size_t>> used;
    // The bf16 offset of row `row` of a job's tile; a row has 128 outputs.
    const auto offset = [&](const Job& j, int col, int tile, int row) {
      return j.c_words * 2 +
             ((std::size_t(col) * std::size_t(j.Tiles()) + std::size_t(tile)) *
                  kBand +
              std::size_t(row)) *
                 128;
    };
    for (const Job& j : d.jobs) {
      const Block& b = d.blocks[j.block];
      for (int col = 0; col < 8; ++col)
        for (int t = 0; t < j.Tiles(); ++t) {
          int g, band, n0;
          j.Place(t, col, &g, &band, &n0);
          if (band >= int(b.bands.size()) || b.bands[std::size_t(band)].nr == 0)
            continue;
          const BandSrc& src = b.bands[std::size_t(band)];
          if (n0 >= resolved[src.call].n)
            continue;
          const int rows = src.nr;
          if constexpr (!Buffer::kConcurrentSync) {
            const std::size_t at = offset(j, col, t, 0) * 2,
                              bytes = std::size_t(rows) * 256;
            if (!used.empty() && used.back().first + used.back().second == at)
              used.back().second += bytes;
            else
              used.emplace_back(at, bytes);
          }
          for (int r0 = 0; r0 < rows; r0 += 64)
            items.push_back({&j, col, t, r0, std::min(rows, r0 + 64)});
        }
    }
    for (const auto& [at, bytes] : used)
      lane.c.FromDevice(at, bytes);
    const auto* base = reinterpret_cast<const std::uint16_t*>(lane.c.data());
    std::mutex error_mutex;
    std::exception_ptr error;  // the pool's workers must not throw
    host::ParallelFor(items.size(), 1, [&](std::size_t lo, std::size_t hi) {
      for (std::size_t t = lo; t < hi; ++t) {
        const Item& it = items[t];
        const Job& j = *it.job;
        const Block& b = d.blocks[j.block];
        int g, band, n0;
        j.Place(it.tile, it.col, &g, &band, &n0);
        const BandSrc& src = b.bands[std::size_t(band)];
        const Call& call = calls[src.call];
        const int n = resolved[src.call].n;
        const int w = std::min(128, n - n0);
        const std::size_t at = offset(j, it.col, it.tile, it.r0);
        const std::uint16_t* p = base + at;
        const std::size_t rows = std::size_t(it.r1 - it.r0);
        if constexpr (Buffer::kConcurrentSync) {
          try {
            lane.c.FromDevice(at * 2, rows * 256);
          } catch (...) {
            std::lock_guard lock(error_mutex);
            error = std::current_exception();
            return;
          }
        }
        if (call.epilogue) {
          (*call.epilogue)(src.r0 + it.r0, int(rows), n0, w, p);
          continue;
        }
        for (std::size_t i = 0; i < rows; ++i)
          host::Bf16ToFloat(
              p + i * 128,
              call.y + std::size_t(src.r0 + it.r0 + int(i)) * std::size_t(n) +
                  std::size_t(n0),
              std::size_t(w));
      }
    });
    if (error)
      std::rethrow_exception(error);
  }

  void Run(std::span<const Call> calls) {
    std::vector<Matrix> resolved;
    {
      std::lock_guard lock(mutex);
      for (const Call& call : calls)
        resolved.push_back(Resolve(call.id));
    }
    int max_rows = 0;
    for (const Call& call : calls)
      max_rows = std::max(max_rows, call.rows);
    Mode& md = Choose(max_rows);
    const int kBand = md.band;
    const std::vector<Dispatch> plan = Plan(md, calls, resolved);
    Lane* lane;
    {
      std::unique_lock lock(lane_mutex);
      lane_free.wait(lock, [&] {
        return std::any_of(std::begin(lanes), std::end(lanes),
                           [](const Lane& l) { return !l.busy; });
      });
      lane = std::find_if(std::begin(lanes), std::end(lanes),
                          [](const Lane& l) { return !l.busy; });
      lane->busy = true;
    }
    struct Release {
      Impl* impl;
      Lane* lane;
      ~Release() {
        {
          std::lock_guard lock(impl->lane_mutex);
          lane->busy = false;
        }
        impl->lane_free.notify_all();
      }
    } release{this, lane};
    if (arena.size() == 0)
      throw Error("BfpGemm: no weight arena");
    std::size_t a_words = 0, c_words = 0;
    for (const Dispatch& d : plan) {
      a_words = std::max(a_words, d.a_end);
      c_words = std::max(c_words, d.c_end);
    }
    Stage(*lane, a_words * 4, c_words * 4);

    using Clock = std::chrono::steady_clock;
    auto us = [](Clock::time_point t) {
      return std::chrono::duration<double, std::micro>(Clock::now() - t)
          .count();
    };
    for (const Dispatch& d : plan) {
      if (d.jobs.empty())
        continue;
      std::vector<std::int32_t> scalars;
      for (const Job& j : d.jobs) {
        const Block& b = d.blocks[j.block];
        const int kc = j.m.kp / kKc, kb = j.m.kp / kKb;
        // Columns past the job's widest output range idle (no C drained).
        int width = 0;
        for (int t = 0; t < j.nb; ++t)
          if (b.bands[std::size_t(j.b0 + t)].nr > 0)
            width = std::max(width,
                             resolved[b.bands[std::size_t(j.b0 + t)].call].n);
        const int tiles = j.Tiles();
        const std::size_t a_row = b.bands.size() * std::size_t(kc) * md.strip,
                          b_col = std::size_t(j.m.groups) * std::size_t(kb) *
                                  kTileWords;
        const int cols =
            j.ng > 1 ? 8
                     : std::clamp((width - j.g0 * kGroup + 127) / 128, 1, 8);
        const int t1 = cols > 2 ? tiles : 1, t2 = cols > 4 ? tiles : 1,
                  t3 = cols > 6 ? tiles : 1;
        const int iters = j.nb;  // B repeats (iteration)
        const std::int32_t s[kScalars] = {
            j.ng,
            iters,
            kb,
            tiles,
            iters * kc,
            j.ng * kb,
            std::int32_t(j.b_rep),
            std::int32_t(b.a_words +
                         std::size_t(j.b0) * std::size_t(kc) * md.strip),
            std::int32_t(a_row),
            std::int32_t(j.m.b_words +
                         std::size_t(j.g0) * std::size_t(kb) * kTileWords),
            std::int32_t(b_col),
            std::int32_t(j.c_words),
            tiles * kBand * 128 / 2,
            t1,
            t2,
            t3};
        scalars.insert(scalars.end(), s, s + kScalars);
      }
      auto t = Clock::now();
      Pack(md, *lane, d, calls, resolved);
      Instructions& ins = lane->ins[&md - modes];
      Stream(md, ins, scalars);
      const double t_pack = us(t);
      t = Clock::now();
      if (profile)
        Begin();
      md.program.Start(ins, {&lane->a, &arena, &lane->c}).Wait();
      if (profile)
        End();
      const double t_npu = us(t);
      t = Clock::now();
      Unpack(md, *lane, d, calls, resolved);
      if (profile)
        std::fprintf(stderr,
                     "bfpgemm: %zu jobs, pack %.1f npu %.1f unpack %.1f us\n",
                     d.jobs.size(), t_pack, t_npu, us(t));
    }
  }
};

BfpGemm BfpGemm::Open(Device& device, const std::filesystem::path& dir,
                      std::size_t arena_bytes, int lanes) {
  BfpGemm g;
  g.impl_ = std::make_unique<Impl>();
  auto& m = *g.impl_;
  // bfpgemm_s (128-row bands) is optional: designs built before it only have
  // bfpgemm.
  for (int i = 0; i < 2; ++i) {
    const std::string name = i == 0 ? "bfpgemm" : "bfpgemm_s";
    if (i == 1 && !std::filesystem::is_regular_file(dir / (name + ".xclbin")))
      break;
    Impl::Mode& md = m.modes[i];
    md.program = Program::Load(device, dir / (name + ".xclbin"));
    md.generate = DispatchLibrary::Open(
        dir / (name + "_dispatch" + std::string(platform::ModuleFileSuffix())),
        kScalars);
    md.band = kBands[i];
    md.strip = std::size_t(kBands[i] / 4) * kKc / 8 * 9 / 4;
    md.loaded = true;
  }
  for (Lane& lane : m.lanes) {
    for (int i = 0; i < 2; ++i)
      if (m.modes[i].loaded)
        lane.ins[i] = m.modes[i].program.AllocateInstructions(kLaneWords);
  }
  for (Lane& lane : std::span(m.lanes).first(std::size_t(lanes)))
    m.Stage(lane, kABytes, kCBytes);
  if (arena_bytes > kMaxArenaBytes)
    throw Error("BfpGemm: the weight arena exceeds the design's 2 GiB");
  m.arena = m.modes[0].program.Allocate(arena_bytes, kArgW);
  return g;
}

BfpGemm::BfpGemm() = default;
BfpGemm::~BfpGemm() = default;
BfpGemm::BfpGemm(BfpGemm&&) noexcept = default;
BfpGemm& BfpGemm::operator=(BfpGemm&&) noexcept = default;

int BfpGemm::Upload(int n, int k, std::span<const float> weights) {
  if (weights.size() < std::size_t(n) * std::size_t(k))
    throw Error("BfpGemm: too few weights");
  return impl_->Upload(n, k, weights.data(), std::size_t(k));
}

int BfpGemm::UploadBf16(int n, int k, std::span<const std::uint16_t> weights) {
  if (weights.size() < std::size_t(n) * std::size_t(k))
    throw Error("BfpGemm: too few weights");
  std::vector<float> rows(std::size_t(n) * std::size_t(k));
  host::ParallelFor(std::size_t(n), 16, [&](std::size_t lo, std::size_t hi) {
    host::Bf16ToFloat(weights.data() + lo * std::size_t(k),
                      rows.data() + lo * std::size_t(k),
                      (hi - lo) * std::size_t(k));
  });
  return impl_->Upload(n, k, rows.data(), std::size_t(k));
}

int BfpGemm::Adopt(int n, int k) {
  int id;
  impl_->Reserve(n, k, true, &id);
  return id;
}

std::vector<std::uint64_t> BfpGemm::ArenaManifest() const {
  std::lock_guard lock(impl_->mutex);
  std::vector<std::uint64_t> out{0};
  for (const Matrix& m : impl_->matrices)
    out.push_back(Impl::Entry(m.n, m.k));
  out[0] = Impl::Digest(std::span(out).subspan(1));
  return out;
}

void BfpGemm::UseArena(std::span<std::byte> memory,
                       std::span<const std::uint64_t> manifest) {
  auto& m = *impl_;
  if (manifest.empty() || manifest[0] != Impl::Digest(manifest.subspan(1)))
    throw Error("BfpGemm: the saved arena is damaged or packed differently");
  std::vector<std::uint64_t> saved(manifest.begin() + 1, manifest.end());
  std::size_t words = 0;
  for (const std::uint64_t shape : saved)
    words += Words(Shape(int(shape >> 32), int(std::uint32_t(shape))));
  std::lock_guard lock(m.mutex);
  if (!m.regions.empty())
    throw Error("BfpGemm: an arena with scratch regions cannot be replaced");
  if (m.matrices.size() > saved.size() ||
      !std::equal(m.matrices.begin(), m.matrices.end(), saved.begin(),
                  [](const Matrix& a, std::uint64_t shape) {
                    return Impl::Entry(a.n, a.k) == shape;
                  }))
    throw Error("BfpGemm: the saved arena holds other matrices");
  if (memory.size() > kMaxArenaBytes)
    throw Error("BfpGemm: the weight arena exceeds the design's 2 GiB");
  if (memory.size() < words * 4)
    throw Error("BfpGemm: the new weight arena is too small");
  // Import before releasing, so a refused import keeps the current arena.
  Buffer next = m.modes[0].program.Import(memory, kArgW);
  m.arena = std::move(next);
  m.saved = std::move(saved);
}

void BfpGemm::FreeArena() {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->regions.empty())
    throw Error("BfpGemm: an arena with scratch regions cannot be freed");
  impl_->arena = {};
}

std::span<std::byte> BfpGemm::arena() const {
  return {impl_->arena.data(), impl_->arena.size()};
}

std::size_t BfpGemm::arena_used() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->arena_used * 4;
}

void BfpGemm::FlushArena(std::size_t offset, std::size_t bytes) {
  // One sync at a time: overlapping syncs of one buffer left stale lines with
  // the Windows driver.
  std::lock_guard lock(impl_->mutex);
  impl_->arena.ToDevice(offset, bytes);
}

BfpGemm::Scratch BfpGemm::NewScratch(std::size_t bytes) {
  auto& m = *impl_;
  std::lock_guard lock(m.mutex);
  const std::size_t words = (bytes + 3) / 4;
  const std::size_t end =
      m.regions.empty() ? m.arena.size() / 4 : m.regions.back().begin;
  if (end < m.arena_used + words)
    throw Error("BfpGemm: no arena left for a scratch region");
  m.regions.push_back(Region{end - words, end, end - words, {}});
  Scratch s;
  s.owner_ = this;
  s.index_ = int(m.regions.size()) - 1;
  return s;
}

int BfpGemm::Scratch::Upload(int n, int k, const float* weights,
                             std::size_t row_stride, std::size_t col_stride) {
  auto& m = *owner_->impl_;
  if (n <= 0 || k <= 0)
    throw Error("BfpGemm: empty matrix");
  Matrix mat = Shape(n, k);
  int id;
  {
    std::lock_guard lock(m.mutex);
    Region& r = m.regions.at(std::size_t(index_));
    if (r.cursor + Words(mat) > r.end ||
        r.matrices.size() >= std::size_t(kScratchIds))
      throw Error("BfpGemm: the scratch region is full (" +
                  std::to_string(r.matrices.size()) + " matrices, " +
                  std::to_string((r.cursor - r.begin) * 4 >> 20) + " of " +
                  std::to_string((r.end - r.begin) * 4 >> 20) + " MiB used, " +
                  std::to_string(n) + " x " + std::to_string(k) + " asked)");
    mat.b_words = r.cursor;
    r.cursor += Words(mat);
    r.matrices.push_back(mat);
    id = -(1 + index_ * kScratchIds + int(r.matrices.size()) - 1);
  }
  if (col_stride == 1) {
    m.Encode(mat, weights, row_stride);
  } else {
    // A transposed view: gather it into rows first.
    std::vector<float> rows(std::size_t(n) * std::size_t(k));
    host::ParallelFor(std::size_t(k), 64, [&](std::size_t lo, std::size_t hi) {
      for (std::size_t i = lo; i < hi; ++i)
        for (std::size_t o = 0; o < std::size_t(n); ++o)
          rows[o * std::size_t(k) + i] =
              weights[o * row_stride + i * col_stride];
    });
    m.Encode(mat, rows.data(), std::size_t(k));
  }
  return id;
}

std::vector<int> BfpGemm::Scratch::UploadMany(std::span<const Spec> specs) {
  auto& m = *owner_->impl_;
  std::vector<Matrix> mats;
  std::vector<int> ids;
  std::size_t first = 0, last = 0;
  Region* region;
  {
    std::lock_guard lock(m.mutex);
    Region& r = m.regions.at(std::size_t(index_));
    region = &r;
    first = r.cursor;
    for (const Spec& sp : specs) {
      if (sp.n <= 0 || sp.k <= 0)
        throw Error("BfpGemm: empty matrix");
      Matrix mat = Shape(sp.n, sp.k);
      if (r.cursor + Words(mat) > r.end ||
          r.matrices.size() >= std::size_t(kScratchIds))
        throw Error("BfpGemm: the scratch region is full (" +
                    std::to_string((r.cursor - r.begin) * 4 >> 20) + " of " +
                    std::to_string((r.end - r.begin) * 4 >> 20) + " MiB)");
      mat.b_words = r.cursor;
      r.cursor += Words(mat);
      r.matrices.push_back(mat);
      ids.push_back(-(1 + index_ * kScratchIds + int(r.matrices.size()) - 1));
      mats.push_back(mat);
    }
    last = r.cursor;
  }
  // bf16 views encode straight from their elements; transposed f32 views
  // are gathered into rows first (into the region's staging, which only this
  // scratch's thread uses).
  std::vector<float*> rows(specs.size());
  std::vector<std::size_t> transposed, at(specs.size());
  std::size_t staged = 0;
  for (std::size_t i = 0; i < specs.size(); ++i)
    if (specs[i].col_stride != 1 && !specs[i].weights16 &&
        specs[i].same_as < 0) {
      transposed.push_back(i);
      at[i] = staged;
      staged += std::size_t(specs[i].n) * std::size_t(specs[i].k);
    }
  if (region->staging.size() < staged)
    region->staging.resize(staged);
  for (std::size_t i : transposed)
    rows[i] = region->staging.data() + at[i];
  host::ParallelFor(transposed.size(), 1, [&](std::size_t lo, std::size_t hi) {
    for (std::size_t t = lo; t < hi; ++t) {
      const Spec& sp = specs[transposed[t]];
      float* out = rows[transposed[t]];
      const std::size_t n = std::size_t(sp.n), k = std::size_t(sp.k);
      for (std::size_t i = 0; i < k; ++i)
        for (std::size_t o = 0; o < n; ++o)
          out[o * k + i] = sp.weights[o * sp.row_stride + i * sp.col_stride];
    }
  });
  std::vector<std::size_t> start(specs.size() + 1, 0);
  for (std::size_t i = 0; i < specs.size(); ++i)
    start[i + 1] = start[i] + (specs[i].same_as < 0 ? Impl::Tiles(mats[i]) : 0);
  host::ParallelFor(start.back(), 8, [&](std::size_t lo, std::size_t hi) {
    std::vector<std::uint8_t> tile(kTileWords * 4);
    std::size_t i = std::size_t(
        std::upper_bound(start.begin(), start.end(), lo) - start.begin() - 1);
    for (std::size_t t = lo; t < hi; ++t) {
      while (t >= start[i + 1])
        ++i;
      const Spec& sp = specs[i];
      if (sp.weights16)
        m.EncodeTileBf16(mats[i], sp.weights16, sp.row_stride, sp.col_stride,
                         t - start[i], tile.data());
      else
        m.EncodeTile(m.arena.data(), mats[i], rows[i] ? rows[i] : sp.weights,
                     rows[i] ? std::size_t(sp.k) : sp.row_stride, t - start[i],
                     tile.data());
    }
  });
  auto* base = reinterpret_cast<std::uint8_t*>(m.arena.data());
  for (std::size_t i = 0; i < specs.size(); ++i) {
    const int src = specs[i].same_as;
    if (src < 0)
      continue;
    if (std::size_t(src) >= i ||
        Words(mats[std::size_t(src)]) != Words(mats[i]))
      throw Error("BfpGemm: same_as must name an earlier matrix of one shape");
    std::memcpy(base + mats[i].b_words * 4,
                base + mats[std::size_t(src)].b_words * 4, Words(mats[i]) * 4);
  }
  if (last > first)
    m.arena.ToDevice(first * 4, (last - first) * 4);
  return ids;
}

int BfpGemm::Scratch::Duplicate(int id) {
  auto& m = *owner_->impl_;
  Matrix mat;
  int copy;
  {
    std::lock_guard lock(m.mutex);
    const Matrix src = m.Resolve(id);
    Region& r = m.regions.at(std::size_t(index_));
    if (r.cursor + Words(src) > r.end ||
        r.matrices.size() >= std::size_t(kScratchIds))
      throw Error("BfpGemm: the scratch region is full");
    mat = src;
    mat.b_words = r.cursor;
    r.cursor += Words(mat);
    r.matrices.push_back(mat);
    copy = -(1 + index_ * kScratchIds + int(r.matrices.size()) - 1);
    auto* base = reinterpret_cast<std::uint8_t*>(m.arena.data());
    std::memcpy(base + mat.b_words * 4, base + src.b_words * 4, Words(mat) * 4);
  }
  m.arena.ToDevice(mat.b_words * 4, Words(mat) * 4);
  return copy;
}

void BfpGemm::Scratch::Reset() {
  auto& m = *owner_->impl_;
  std::lock_guard lock(m.mutex);
  Region& r = m.regions.at(std::size_t(index_));
  r.cursor = r.begin;
  r.matrices.clear();
}

void BfpGemm::Run(std::span<const Call> calls) {
  impl_->Run(calls);
}

void BfpGemm::Enter(int rows) const {
  int mode = 0;
  {
    const std::lock_guard lock(impl_->mode_mutex);
    if (rows <= kSmallRows)
      mode = impl_->current_mode;
  }
  impl_->modes[mode].program.Enter();
}

double BfpGemm::TakeBusyMs() {
  std::lock_guard lock(impl_->busy_mutex);
  const double ms = impl_->busy_us / 1e3;
  impl_->busy_us = 0;
  return ms;
}

}  // namespace gufo::npu
