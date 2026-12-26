#include "src/models/embedding_gemma2/npu/vision_npu.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#include "src/models/embedding_gemma2/loader.hpp"
#include "src/models/embedding_gemma2/npu/patch_attention.hpp"
#include "src/models/embedding_gemma2/tensor.hpp"

namespace gufo::models::embedding_gemma2::npu {
namespace host = gufo::npu::host;

namespace {

constexpr std::size_t kWidth = 768, kHeads = 12, kHeadDim = 64, kFfn = 3072;
constexpr std::size_t kLayers = 16, kText = 512, kTableRows = 10240;
constexpr std::size_t kGates = 64;  // of a tile of outputs, then their factors
constexpr float kEps = 1e-6f, kRopeTheta = 100.0f;
// Attention scores held at once (floats): bounds the heads per pass.
constexpr std::size_t kScoreBudget = std::size_t(96) << 20;
constexpr std::size_t kScratchBytes = std::size_t(64) << 20;

std::vector<float> ToFloat(const Tensor& t) {
  const std::size_t n = std::size_t(*t.NumElements());
  std::vector<float> out(n);
  host::Bf16ToFloat(reinterpret_cast<const std::uint16_t*>(t.data), out.data(),
                    n);
  return out;
}

struct Layer {
  int qkv, o, gate_up, down;
  std::vector<float> input_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm,
      q_norm, k_norm;
};

}  // namespace

struct VisionTower::Impl {
  gufo::npu::BfpGemm& gemm;
  int input, projection;
  std::vector<std::uint16_t> table;  // [2][10240][768] bf16
  std::vector<Layer> layers;
  std::vector<std::unique_ptr<Pass>> passes;  // kept across requests
  std::mutex attending;  // the cores do it for one image at a time

  explicit Impl(gufo::npu::BfpGemm& g) : gemm(g) {}

  bool profile{std::getenv("GUFO_NPU_PROFILE") != nullptr};

  void Load(const std::string& model_dir) {
    auto loaded = LoadModelDirectory(model_dir, true, false);
    if (!loaded.ok)
      throw std::runtime_error(loaded.error);
    const TensorStore& store = *loaded.store;
    auto find = [&](const std::string& name) -> const Tensor& {
      const Tensor* t = store.Find(name);
      if (!t || t->dtype != DType::kBF16)
        throw std::runtime_error("missing BF16 tensor " + name);
      return *t;
    };
    auto upload = [&](std::initializer_list<std::string> names) {
      std::vector<std::uint16_t> rows;
      int n = 0, k = 0;
      for (const std::string& name : names) {
        const Tensor& t = find(name);
        n += int(t.shape[0]);
        k = int(t.shape[1]);
        const auto* p = reinterpret_cast<const std::uint16_t*>(t.data);
        rows.insert(rows.end(), p, p + t.shape[0] * t.shape[1]);
      }
      return gemm.UploadBf16(n, k, rows);
    };
    // Outputs [64 gates | their 64 up] and so on: an output tile holds both.
    auto upload_gated = [&](const std::string& gate, const std::string& up) {
      const Tensor* halves[] = {&find(gate), &find(up)};
      const std::size_t outputs = halves[0]->shape[0], k = halves[0]->shape[1];
      std::vector<std::uint16_t> rows(2 * outputs * k);
      for (std::size_t o = 0; o < 2 * outputs; ++o)
        std::memcpy(&rows[o * k],
                    reinterpret_cast<const std::uint16_t*>(
                        halves[o / kGates % 2]->data) +
                        (o / (2 * kGates) * kGates + o % kGates) * k,
                    k * 2);
      return gemm.UploadBf16(int(2 * outputs), int(k), rows);
    };
    input = upload({"vision_tower.patch_embedder.input_proj.weight"});
    projection = upload({"embed_vision.embedding_projection.weight"});
    const Tensor& t =
        find("vision_tower.patch_embedder.position_embedding_table");
    const auto* tp = reinterpret_cast<const std::uint16_t*>(t.data);
    table.assign(tp, tp + std::size_t(*t.NumElements()));
    if (table.size() != 2 * kTableRows * kWidth)
      throw std::runtime_error("vision position table shape");
    for (std::size_t i = 0; i < kLayers; ++i) {
      const std::string p =
          "vision_tower.encoder.layers." + std::to_string(i) + ".";
      Layer l;
      l.qkv = upload({p + "self_attn.q_proj.linear.weight",
                      p + "self_attn.k_proj.linear.weight",
                      p + "self_attn.v_proj.linear.weight"});
      l.o = upload({p + "self_attn.o_proj.linear.weight"});
      l.gate_up = upload_gated(p + "mlp.gate_proj.linear.weight",
                               p + "mlp.up_proj.linear.weight");
      l.down = upload({p + "mlp.down_proj.linear.weight"});
      l.input_norm = ToFloat(find(p + "input_layernorm.weight"));
      l.post_attn_norm = ToFloat(find(p + "post_attention_layernorm.weight"));
      l.pre_ffn_norm = ToFloat(find(p + "pre_feedforward_layernorm.weight"));
      l.post_ffn_norm = ToFloat(find(p + "post_feedforward_layernorm.weight"));
      l.q_norm = ToFloat(find(p + "self_attn.q_norm.weight"));
      l.k_norm = ToFloat(find(p + "self_attn.k_norm.weight"));
      layers.push_back(std::move(l));
    }
  }
};

// A second thread that takes one half of the work while the caller does the
// other. It sleeps in between.
class Beside {
public:
  Beside() : thread_([this](const std::stop_token& stop) { Work(stop); }) {}

  // work(0) here and work(1) beside it. Throws what either has thrown, when
  // both are done.
  void Both(const std::function<void(int)>& work) {
    {
      const std::lock_guard lock(mutex_);
      work_ = &work;
    }
    changed_.notify_all();
    std::exception_ptr failure;
    try {
      work(0);
    } catch (...) {
      failure = std::current_exception();
    }
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] { return work_ == nullptr; });
    if (!failure)
      failure = failure_;
    failure_ = nullptr;
    if (failure)
      std::rethrow_exception(failure);
  }

private:
  void Work(const std::stop_token& stop) {
    std::unique_lock lock(mutex_);
    while (changed_.wait(lock, stop, [&] { return work_ != nullptr; })) {
      const std::function<void(int)>& work = *work_;
      lock.unlock();
      std::exception_ptr failure;
      try {
        work(1);
      } catch (...) {
        failure = std::current_exception();
      }
      lock.lock();
      failure_ = failure;
      work_ = nullptr;
      changed_.notify_all();
    }
  }

  std::mutex mutex_;
  std::condition_variable_any changed_;
  const std::function<void(int)>* work_{};
  std::exception_ptr failure_;
  std::jthread thread_;  // last: it uses the members above
};

// One image's way through the tower.
struct VisionTower::Pass {
  Impl& tower;
  gufo::npu::BfpGemm& gemm;
  // The attention on the CPU; none where it can't: on the NPU.
  std::unique_ptr<PatchAttention> attention;
  gufo::npu::BfpGemm::Scratch scratch;
  std::vector<float> pixels, state, q, k, v, pooled;
  std::vector<std::uint16_t> normed16, qkv16, context16, added16, act16, q16,
      scores16;
  // Patches [first, first + count): they take the layers between two attentions
  // on their own, so that one half's work on the CPU overlaps the other's
  // products on the NPU.
  struct Half {
    std::size_t first, count;
  };
  std::unique_ptr<Beside> beside;
  explicit Pass(Impl& t) : tower(t), gemm(t.gemm) {
    if (PatchAttention::Supported())
      attention = std::make_unique<PatchAttention>();
    else
      scratch = gemm.NewScratch(kScratchBytes);
  }

  // GUFO_NPU_PROFILE: per-stage milliseconds of the last image.
  double t_gemm{}, t_qk{}, t_soft{}, t_pv{}, t_host{};
  using Clock = std::chrono::steady_clock;
  // Process CPU seconds (every thread on Linux), for the profile.
  static double Cpu() { return double(std::clock()) / CLOCKS_PER_SEC; }
  double c_gemm{}, c_qk{}, c_soft{}, c_pv{};
  static double Ms(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
  }

  // Axial RoPE: per head, channels [0, 32) rotate by the patch's column and
  // [32, 64) by its row, NeoX pairs (i, i + 16), inv freq 100^(-i / 16).
  std::vector<float> cos_x, sin_x, cos_y, sin_y;  // [position][16]
  void RopeTables(std::size_t rows, std::size_t columns) {
    auto fill = [](std::vector<float>& c, std::vector<float>& s,
                   std::size_t positions) {
      c.resize(positions * 16);
      s.resize(positions * 16);
      for (std::size_t p = 0; p < positions; ++p)
        for (std::size_t i = 0; i < 16; ++i) {
          const float a = float(p) * std::pow(kRopeTheta, -float(i) / 16.0f);
          c[p * 16 + i] = std::cos(a);
          s[p * 16 + i] = std::sin(a);
        }
    };
    fill(cos_x, sin_x, columns);
    fill(cos_y, sin_y, rows);
  }
  void AxialRope(std::size_t n, std::size_t columns) {
    host::ParallelFor(n, 32, [&](std::size_t b, std::size_t e) {
      for (std::size_t p = b; p < e; ++p) {
        const float* cx = &cos_x[(p % columns) * 16];
        const float* sx = &sin_x[(p % columns) * 16];
        const float* cy = &cos_y[(p / columns) * 16];
        const float* sy = &sin_y[(p / columns) * 16];
        for (float* base : {q.data() + p * kWidth, k.data() + p * kWidth})
          for (std::size_t h = 0; h < kHeads; ++h)
            for (std::size_t half = 0; half < 2; ++half) {
              float* x = base + h * kHeadDim + half * 32;
              const float* c = half ? cy : cx;
              const float* sn = half ? sy : sx;
              for (std::size_t i = 0; i < 16; ++i) {
                const float x0 = x[i], x1 = x[i + 16];
                x[i] = x0 * c[i] - x1 * sn[i];
                x[i + 16] = x1 * c[i] + x0 * sn[i];
              }
            }
      }
    });
  }

  // Output tiles copied into rows `width` apart.
  static gufo::npu::BfpGemm::Epilogue CopyTo(std::uint16_t* out,
                                             std::size_t width) {
    return [=](int r0, int rows, int n0, int w, const std::uint16_t* tile) {
      for (int i = 0; i < rows; ++i)
        std::memcpy(out + std::size_t(r0 + i) * width + std::size_t(n0),
                    tile + std::size_t(i) * 128, std::size_t(w) * 2);
    };
  }
  // act(gate) times what it gates, of tiles of both.
  gufo::npu::BfpGemm::Epilogue Gated(std::uint16_t* out) {
    return [out](int r0, int rows, int n0, int w, const std::uint16_t* tile) {
      float both[2 * kGates], gated[kGates];
      for (int i = 0; i < rows; ++i) {
        host::Bf16ToFloat(tile + std::size_t(i) * 128, both, std::size_t(w));
        host::GatedRows(both, 0, both + kGates, 0, gated, 0, 1, kGates,
                        host::Activation::kGeluTanh);
        host::FloatToBf16(
            gated, out + std::size_t(r0 + i) * kFfn + std::size_t(n0) / 2,
            kGates);
      }
    };
  }
  void Product(int matrix, const std::uint16_t* x, std::size_t rows,
               const gufo::npu::BfpGemm::Epilogue& epilogue) {
    gemm.Run(gufo::npu::BfpGemm::Call{matrix, nullptr, int(rows), nullptr, x,
                                      &epilogue});
  }
  // state += norm(added), and the next product's input.
  void Add(Half half, const std::vector<float>& norm,
           const std::vector<float>* next) {
    host::ParallelFor(half.count, 16, [&](std::size_t b, std::size_t e) {
      std::vector<float> row(kWidth);
      for (std::size_t r = half.first + b; r < half.first + e; ++r) {
        float* x = &state[r * kWidth];
        host::Bf16ToFloat(&added16[r * kWidth], row.data(), kWidth);
        host::AddNormRows(x, row.data(), 1, kWidth, norm.data(), kEps, 1.0f);
        if (next)
          host::RmsNormRowsBf16(x, &normed16[r * kWidth], 1, kWidth,
                                next->data(), kEps);
      }
    });
  }

  void Project(const Layer& l, Half half) {
    Product(l.qkv, &normed16[half.first * kWidth], half.count,
            CopyTo(&qkv16[half.first * 3 * kWidth], 3 * kWidth));
  }
  // The rest of a layer after its attention.
  void Finish(const Layer& l, const Layer* next, Half half) {
    const std::size_t at = half.first * kWidth;
    std::uint16_t* act = &act16[half.first * kFfn];
    Product(l.o, &context16[at], half.count, CopyTo(&added16[at], kWidth));
    Add(half, l.post_attn_norm, &l.pre_ffn_norm);
    Product(l.gate_up, &normed16[at], half.count, Gated(act));
    Product(l.down, act, half.count, CopyTo(&added16[at], kWidth));
    Add(half, l.post_ffn_norm, next ? &next->input_norm : nullptr);
  }

  static void Grow16(std::vector<std::uint16_t>& v, std::size_t n) {
    if (v.size() < n)
      v.resize(n);
  }
  static void Grow(std::vector<float>& v, std::size_t n) {
    if (v.size() < n)
      v.resize(n);
  }

  // Bidirectional attention over the image's patches, scale 1: per head,
  // scores = Q K^T and context = P V on the NPU, the softmax on the CPU.
  void Attention(const Layer& l, std::size_t n, std::size_t columns) {
    Grow(q, n * kWidth);
    Grow(k, n * kWidth);
    Grow(v, n * kWidth);
    // Per-head norms (q, k weighted; v unweighted), then axial RoPE: the
    // first 32 channels of a head rotate by x, the last 32 by y.
    host::ParallelFor(n, 16, [&](std::size_t b, std::size_t e) {
      std::vector<float> row(3 * kWidth);
      for (std::size_t r = b; r < e; ++r) {
        host::Bf16ToFloat(&qkv16[r * 3 * kWidth], row.data(), 3 * kWidth);
        host::RmsNormRows(&row[0], &q[r * kWidth], kHeads, kHeadDim,
                          l.q_norm.data(), kEps);
        host::RmsNormRows(&row[kWidth], &k[r * kWidth], kHeads, kHeadDim,
                          l.k_norm.data(), kEps);
        host::RmsNormRows(&row[2 * kWidth], &v[r * kWidth], kHeads, kHeadDim,
                          nullptr, kEps);
      }
    });
    AxialRope(n, columns);
    host::RoundBf16(q.data(), n * kWidth);
    host::RoundBf16(k.data(), n * kWidth);
    host::RoundBf16(v.data(), n * kWidth);
    const std::size_t per_head = n * n;
    // Scratch bytes per head: keys (n outputs x 64) and values (64 x n), as
    // BfpGemm pads them (1024-output groups, 512-input blocks).
    const std::size_t tile = std::size_t(2304) * 4 * 8;
    const std::size_t head_bytes =
        (n + 1023) / 1024 * tile * 8 + (n + 511) / 512 * 8 * tile;
    const std::size_t group =
        std::max<std::size_t>(1, std::min({kHeads, kScoreBudget / per_head,
                                           kScratchBytes / head_bytes}));
    Grow16(scores16, group * per_head);
    Grow16(q16, group * n * kHeadDim);
    for (std::size_t h0 = 0; h0 < kHeads; h0 += group) {
      const std::size_t hs = std::min(group, kHeads - h0);
      scratch.Reset();
      std::vector<int> keys(hs), values(hs);
      for (std::size_t j = 0; j < hs; ++j) {
        const float* kh = k.data() + (h0 + j) * kHeadDim;
        const float* vh = v.data() + (h0 + j) * kHeadDim;
        keys[j] = scratch.Upload(int(n), int(kHeadDim), kh, kWidth, 1);
        values[j] = scratch.Upload(int(kHeadDim), int(n), vh, 1, kWidth);
      }
      // Queries as bf16 rows per head (already bf16-exact values).
      host::ParallelFor(hs * n, 64, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) {
          const std::size_t j = i / n, r = i % n;
          host::FloatToBf16(q.data() + r * kWidth + (h0 + j) * kHeadDim,
                            q16.data() + (j * n + r) * kHeadDim, kHeadDim);
        }
      });
      // Scores stay bf16: each output tile lands in its head's rows.
      std::vector<gufo::npu::BfpGemm::Epilogue> epilogues(hs);
      std::vector<gufo::npu::BfpGemm::Call> calls;
      for (std::size_t j = 0; j < hs; ++j) {
        std::uint16_t* dst = scores16.data() + j * per_head;
        epilogues[j] = [dst, n](int r0, int rows, int n0, int w,
                                const std::uint16_t* t) {
          for (int i = 0; i < rows; ++i)
            std::memcpy(dst + std::size_t(r0 + i) * n + std::size_t(n0),
                        t + std::size_t(i) * 128, std::size_t(w) * 2);
        };
        calls.push_back({keys[j], nullptr, int(n), nullptr,
                         q16.data() + j * n * kHeadDim, &epilogues[j]});
      }
      auto t = Clock::now();
      double c = Cpu();
      gemm.Run(calls);
      t_qk += Ms(t);
      c_qk += Cpu() - c;
      c = Cpu();
      t = Clock::now();
      host::ParallelFor(hs * n, 16, [&](std::size_t b, std::size_t e) {
        std::vector<float> row(n);
        for (std::size_t i = b; i < e; ++i) {
          std::uint16_t* s16 = scores16.data() + i * n;
          host::Bf16ToFloat(s16, row.data(), n);
          const float top = *std::max_element(row.begin(), row.end());
          float sum = 0;
          host::ExpInPlace(row.data(), n, top, &sum);
          const float inv = 1.0f / sum;
          for (float& x : row)
            x *= inv;
          host::FloatToBf16(row.data(), s16, n);
        }
      });
      t_soft += Ms(t);
      c_soft += Cpu() - c;
      // context = P V, written straight into the context rows.
      for (std::size_t j = 0; j < hs; ++j)
        epilogues[j] = CopyTo(&context16[(h0 + j) * kHeadDim], kWidth);
      calls.clear();
      for (std::size_t j = 0; j < hs; ++j)
        calls.push_back({values[j], nullptr, int(n), nullptr,
                         scores16.data() + j * per_head, &epilogues[j]});
      t = Clock::now();
      c = Cpu();
      gemm.Run(calls);
      t_pv += Ms(t);
      c_pv += Cpu() - c;
    }
  }

  // `alone`: no other image is on its way beside this one.
  std::vector<float> Run(const ImagePatches& image,
                         const std::function<bool()>& cancelled, bool alone) {
    const std::size_t n = std::size_t(image.rows) * image.columns;
    const std::size_t columns = image.columns;
    if (n == 0 || image.pixels.size() != n * kWidth || image.rows % 3 ||
        columns % 3)
      throw std::invalid_argument("embedding_gemma2: invalid image patches");
    Grow(pixels, n * kWidth);
    Grow(state, n * kWidth);
    Grow16(normed16, n * kWidth);
    Grow16(qkv16, n * 3 * kWidth);
    Grow16(context16, n * kWidth);
    Grow16(added16, n * kWidth);
    Grow16(act16, n * kFfn);

    // Patch embedding: bf16(2 (p - 0.5)) x input_proj + x/y position rows.
    host::ParallelFor(n, 16, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b * kWidth; i < e * kWidth; ++i)
        pixels[i] = 2.0f * (image.pixels[i] - 0.5f);
      host::RoundBf16(pixels.data() + b * kWidth, (e - b) * kWidth);
    });
    gemm.Run(tower.input, pixels.data(), int(n), state.data());
    host::ParallelFor(n, 16, [&](std::size_t b, std::size_t e) {
      for (std::size_t p = b; p < e; ++p) {
        const std::uint16_t* tx = tower.table.data() + (p % columns) * kWidth;
        const std::uint16_t* ty =
            tower.table.data() + (kTableRows + p / columns) * kWidth;
        float* s = state.data() + p * kWidth;
        for (std::size_t c = 0; c < kWidth; ++c)
          s[c] += host::Bf16ToFloat(tx[c]) + host::Bf16ToFloat(ty[c]);
      }
    });
    const auto t0 = Clock::now();
    t_gemm = t_qk = t_soft = t_pv = 0;
    c_gemm = c_qk = c_soft = c_pv = 0;
    const double c0 = Cpu();
    if (attention)
      attention->Begin(image.rows, columns, kRopeTheta);
    else
      RopeTables(image.rows, columns);

    host::RmsNormRowsBf16(state.data(), normed16.data(), n, kWidth,
                          tower.layers[0].input_norm.data(), kEps);
    // The array computes 512 rows at a time. A last part of a few rows would
    // take the program for short products, and switching costs milliseconds.
    constexpr std::size_t kBand = 512, kShort = 128;
    const std::size_t split = (n + 2 * kBand - 1) / (2 * kBand) * kBand;
    const bool halves = alone && n > split + kShort;
    const std::array<Half, 2> half{Half{0, halves ? split : n},
                                   Half{split, halves ? n - split : 0}};
    if (halves && !beside)
      beside = std::make_unique<Beside>();
    const auto products = [&](const std::function<void(Half)>& work) {
      const auto start = Clock::now();
      const double cpu = Cpu();
      if (halves)
        beside->Both([&](int i) {
          // Threads of its own for each: small work wakes fewer of them.
          const host::SharePool share(unsigned(i), 2);
          work(half[std::size_t(i)]);
        });
      else
        work(half[0]);
      t_gemm += Ms(start);
      c_gemm += Cpu() - cpu;
    };
    products([&](Half h) { Project(tower.layers[0], h); });
    for (std::size_t i = 0; i < kLayers; ++i) {
      const Layer& l = tower.layers[i];
      const Layer* next = i + 1 < kLayers ? &tower.layers[i + 1] : nullptr;
      if (cancelled && cancelled())
        throw std::runtime_error("embedding_gemma2: request cancelled");
      if (attention) {
        const auto start = Clock::now();
        const double cpu = Cpu();
        const std::lock_guard lock(tower.attending);
        attention->Run(qkv16.data(), l.q_norm, l.k_norm, kEps,
                       context16.data());
        t_soft += Ms(start);
        c_soft += Cpu() - cpu;
      } else {
        Attention(l, n, columns);
      }
      products([&](Half h) {
        Finish(l, next, h);
        if (next)
          Project(*next, h);
      });
    }

    // 3x3 average pool, x sqrt(768), unweighted RMS norm, bf16, projection.
    const std::size_t tokens = image.soft_tokens(), across = columns / 3;
    Grow(pooled, tokens * kWidth);
    host::ParallelFor(tokens, 8, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t) {
        const std::size_t x = t % across * 3, y = t / across * 3;
        float* o = pooled.data() + t * kWidth;
        for (std::size_t c = 0; c < kWidth; ++c) {
          float total = 0;
          for (std::size_t dy = 0; dy < 3; ++dy)
            for (std::size_t dx = 0; dx < 3; ++dx)
              total += state[((y + dy) * columns + x + dx) * kWidth + c] / 9.0f;
          o[c] = total * std::sqrt(float(kWidth));
        }
      }
    });
    host::RmsNormRows(pooled.data(), pooled.data(), tokens, kWidth, nullptr,
                      kEps);
    host::RoundBf16(pooled.data(), tokens * kWidth);
    std::vector<float> out(tokens * kText);
    gemm.Run(tower.projection, pooled.data(), int(tokens), out.data());
    host::RoundBf16(out.data(), out.size());
    if (tower.profile) {
      const double total = Ms(t0);
      std::fprintf(stderr,
                   "embedding_gemma2 npu vision: %zu patches, %.1f ms: gemm "
                   "%.1f qk %.1f softmax %.1f pv %.1f other %.1f; cpu s: total "
                   "%.2f gemm %.2f qk %.2f softmax %.2f pv %.2f\n",
                   n, total, t_gemm, t_qk, t_soft, t_pv,
                   total - t_gemm - t_qk - t_soft - t_pv, Cpu() - c0, c_gemm,
                   c_qk, c_soft, c_pv);
    }
    return out;
  }
};

VisionTower::VisionTower(gufo::npu::BfpGemm& gemm, const std::string& model_dir)
    : impl_(std::make_unique<Impl>(gemm)) {
  impl_->Load(model_dir);
}

VisionTower::~VisionTower() = default;

std::vector<std::vector<float>> VisionTower::Run(
    std::span<const Image> images) {
  Impl& m = *impl_;
  std::vector<std::vector<float>> tokens(images.size());
  // One's attention on the CPU overlaps the other's products on the NPU.
  const std::size_t beside =
      PatchAttention::Supported() ? std::min<std::size_t>(images.size(), 2) : 1;
  while (m.passes.size() < beside)
    m.passes.push_back(std::make_unique<Pass>(m));
  std::atomic<std::size_t> next{0};
  std::vector<std::exception_ptr> failures(beside);
  const auto run = [&](std::size_t p) {
    try {
      std::optional<host::SharePool> share;
      if (beside > 1)
        share.emplace(unsigned(p), unsigned(beside));
      for (std::size_t i; (i = next++) < images.size();)
        tokens[i] = m.passes[p]->Run(*images[i].patches, images[i].cancelled,
                                     beside == 1);
    } catch (...) {
      failures[p] = std::current_exception();
      next = images.size();
    }
  };
  {
    std::vector<std::jthread> others;
    for (std::size_t p = 1; p < beside; ++p)
      others.emplace_back(run, p);
    run(0);
  }
  for (const std::exception_ptr& failure : failures)
    if (failure)
      std::rethrow_exception(failure);
  return tokens;
}

}  // namespace gufo::models::embedding_gemma2::npu
