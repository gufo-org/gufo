#include "src/families/qwen/qwen4exp_engine/dflash2.hpp"

#include <algorithm>
#include <cstring>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <variant>

#include "src/families/qwen/qwen4exp_engine/dflash2_checkpoint.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/dflash2_kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::models::qwen4exp {
namespace {
void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("dflash2: ") + what + ": " +
                             hipGetErrorString(e));
}

using core::GgmlType;
using core::GgufReader;
using core::GgufTensorInfo;

constexpr int B = d2::kBlock;
constexpr int S = Dflash2::kMaxSessions;
// Rows per context GEMV pass. The GEMVs pick kernels by row count (Q4_K
// rounds differently above 16 rows, Q2_K above 8), and a position's row comes
// from a prompt pass, a decode commit (1..8 rows) or a restored window: the
// context launches are row-invariant (GemvK's `row_invariant`), so every row
// rounds as a commit does and the context, and a seeded request's drafts, do
// not depend on how its rows arrived. 64 rows per pass take an 8K prompt's
// window in 33 passes instead of 264.
constexpr int kInjectRows = 64;
// one session's attention split workspace (floats)
std::size_t AttnWs(const d2::Shape& sh) {
  return static_cast<std::size_t>(sh.heads) * d2::kAttnSplits * B *
         (d2::kHead + 2);
}
static_assert(d2::kTableRows == static_cast<int>(Dflash2::kTableRows));
static_assert(d2::kFeatures == 5);

/// A K-quant weight matrix of the Q4_K_M recipe (Q4_K or Q6_K).
struct Mat {
  const void* w = nullptr;
  int type = 0;  // ggml type
};

}  // namespace

struct Dflash2::Impl {
  std::unique_ptr<GgufReader> reader;
  std::unique_ptr<::gufo::hip::WeightUpload> upload;
  Target target{};
  d2::Shape sh{};  // the drafter's widths (a d2::kShapes entry)
  std::vector<void*> allocs;
  float theta = 1e4f, eps = 1e-6f, softcap = 0.f;
  bool causal = false;  // dflash.attention.causal: block-causal attention
  int mask_id = 0;
  int head_rows = 0;
  void* head2 = nullptr;  // draft-only Q2_K copy of the target head

  struct Layer {
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm, *aconv_base,
        *fconv_base;
    Mat wq, wk, wv, wo, wg, wu, wd, aconv, fconv;
  };
  std::array<Layer, kLayers> layer{};
  Mat fc, sel_hidden, pcb, scb;
  const float *enc_norm = nullptr, *out_norm = nullptr;

  // block scratch: kMaxSessions blocks of 8 rows
  float *x, *h, *q, *k, *v, *y, *g, *u, *coef, *hid, *logits, *wsa, *tk_ws,
      *tk_vals, *mask, *d_conf;
  int *tk_ids, *d_anchor, *d_pos, *d_tok;
  unsigned* d_mass;
  _Float16 *h16, *hc16, *a16, *o16;
  float *cand_v, *cand_x, *tab_x;
  int* cand_i;
  float *succ_f, *pred_f, *panc_f;
  void* qa = nullptr;
  float *qs = nullptr, *xs = nullptr, *xs16 = nullptr;
  // injection scratch
  _Float16* c16;
  float *c, *kraw, *vraw;
  // pinned transfers
  int* h_in = nullptr;
  char* h_out = nullptr;
  std::size_t h_out_bytes = 0;

  template<class T>
  T* Alloc(std::size_t n) {
    void* p = nullptr;
    Check(hipMalloc(&p, std::max<std::size_t>(1, n) * sizeof(T)), "scratch");
    allocs.push_back(p);
    return static_cast<T*>(p);
  }
  ~Impl() {
    if (upload) {
      std::string ignored;
      (void)upload->Finish(&ignored);
    }
    for (void* p : allocs)
      (void)hipFree(p);
    if (h_in)
      (void)hipHostFree(h_in);
    if (h_out)
      (void)hipHostFree(h_out);
  }

  /// y[i] = W[i] x for `n` matrices of one input (F16 rows of `k`
  /// values), the input quantized once; `ready`: its producer already wrote
  /// the int8 copy.
  void Gemv(hipStream_t s, int n, const Mat* w, const int* m, int kdim,
            const _Float16* x16, float* const* y, int rows, bool ready = false,
            bool row_invariant = false) {
    bool quantized = ready;
    for (const int type : {12, 14}) {
      const void* p[d2::kMaxGemvMats] = {};
      int mm[d2::kMaxGemvMats] = {};
      float* yy[d2::kMaxGemvMats] = {};
      int cnt = 0;
      for (int i = 0; i < n; ++i)
        if (w[i].type == type) {
          p[cnt] = w[i].w;
          mm[cnt] = m[i];
          yy[cnt++] = y[i];
        }
      if (cnt == 0)
        continue;
      d2::GemvK(s, type, cnt, p, mm, kdim, x16, yy, rows, qa, qs, xs, xs16,
                quantized, row_invariant);
      quantized = true;
    }
  }
  void Gemv(hipStream_t s, const Mat& w, int m, int kdim, const _Float16* x16,
            float* y, int rows, bool ready = false,
            bool row_invariant = false) {
    Gemv(s, 1, &w, &m, kdim, x16, &y, rows, ready, row_invariant);
  }
  d2::KqOut Kq() { return {.qa = qa, .qs = qs, .xs = xs}; }
};

Dflash2::Dflash2(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Dflash2::~Dflash2() = default;

std::unique_ptr<Dflash2> Dflash2::Open(const std::string& path,
                                       const Target& target,
                                       std::string* error) {
  try {
    auto ip = std::make_unique<Impl>();
    Impl& D = *ip;
    // The drafter's hyperparameters, from a converted GGUF or the original
    // checkpoint (dflash2_checkpoint.hpp).
    struct Spec {
      int layers = 0, block = 0, conv_kernel = 0, conv_group = 0, rank = 0,
          top_k = 0, window = 0;
      std::vector<std::int64_t> target_layers;
      Feature feature = Feature::kStreamMean;
      int mask = -1;
    } spec;
    std::optional<Dflash2Checkpoint> ckpt;
    if (Dflash2Checkpoint::Is(path)) {
      ckpt = Dflash2Checkpoint::Open(path);
      const Dflash2Checkpoint& c = *ckpt;
      if (c.vocab != target.vocab)
        throw std::runtime_error(
            "DFlash2 vocabulary " + std::to_string(c.vocab) +
            " is not the target's " + std::to_string(target.vocab));
      if (c.head_dim != d2::kHead)
        throw std::runtime_error("unsupported DFlash2 head width");
      D.sh = {
          .embd = c.embd, .heads = c.heads, .kv_heads = c.kv_heads, .ff = c.ff};
      spec = {.layers = c.layers,
              .block = c.block,
              .conv_kernel = c.conv_kernel,
              .conv_group = c.conv_group,
              .rank = c.rank,
              .top_k = c.top_k,
              .window = c.window,
              .target_layers = c.target_layers,
              // The checkpoint does not say what its features are: the
              // target model's traits do (Target::checkpoint_feature).
              .feature = target.checkpoint_feature,
              .mask = c.mask_token};
      D.theta = c.theta;
      D.eps = c.eps;
      D.softcap = c.softcap;
      D.causal = c.causal;
    } else {
      std::string err;
      D.reader = GgufReader::OpenFile(path, &err);
      if (!D.reader)
        throw std::runtime_error(err);
      const GgufReader& r = *D.reader;
      if (r.GetMetadataString("general.architecture").value_or("") != "dflash")
        throw std::runtime_error("not a DFlash GGUF");
      if (r.FindTensor("selector_hidden.weight") == nullptr)
        throw std::runtime_error("not a DFlash2 GGUF (no candidate selector)");
      auto dim = [&](const char* k) {
        return static_cast<int>(r.GetMetadataUint32(k).value_or(0));
      };
      D.sh = {.embd = dim("dflash.embedding_length"),
              .heads = dim("dflash.attention.head_count"),
              .kv_heads = dim("dflash.attention.head_count_kv"),
              .ff = dim("dflash.feed_forward_length")};
      spec.layers = dim("dflash.block_count");
      spec.block = dim("dflash.block_size");
      spec.conv_kernel = dim("dflash.conv_kernel_size");
      spec.conv_group = dim("dflash.conv_group_size");
      spec.rank = dim("dflash.selector_rank");
      spec.top_k = dim("dflash.selector_top_k");
      spec.window = dim("dflash.attention.sliding_window");
      // llama.cpp's convention: the target layers whose inputs follow the
      // checkpoint's target layers (incoai's completed layers 5..45,
      // RadixArk's 19..35, plus one)
      if (const auto* m = r.FindMetadata("dflash.target_layers")) {
        if (const auto* v = std::get_if<std::vector<std::uint64_t>>(&m->value))
          spec.target_layers.assign(v->begin(), v->end());
        else if (const auto* vi =
                     std::get_if<std::vector<std::int64_t>>(&m->value))
          spec.target_layers = *vi;
      }
      const std::string_view f =
          r.GetMetadataString("dflash.target_feature").value_or("");
      if (f == "hc_mixed")
        spec.feature = Feature::kMixedRead;
      else if (!f.empty() && f != "stream_mean")
        throw std::runtime_error("unsupported DFlash2 target feature " +
                                 std::string(f));
      D.theta = r.GetMetadataFloat32("dflash.rope.freq_base").value_or(1e4f);
      D.eps = r.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon")
                  .value_or(1e-6f);
      D.softcap =
          r.GetMetadataFloat32("dflash.final_logit_softcapping").value_or(0.f);
      D.causal = r.GetMetadataBool("dflash.attention.causal").value_or(false);
      if (const auto mask = r.GetMetadataUint32("tokenizer.ggml.mask_token_id"))
        spec.mask = static_cast<int>(*mask);
    }
    const d2::Shape& sh = D.sh;
    const int E = sh.embd;
    if (spec.layers != kLayers || !d2::KnownShape(sh) || spec.block != B ||
        spec.conv_kernel != 2 || spec.conv_group != 16 ||
        spec.rank != d2::kRank || spec.top_k != d2::kTopK ||
        spec.window != static_cast<int>(kWindow))
      throw std::runtime_error("unsupported DFlash2 hyperparameters");
    if (E != target.width)
      throw std::runtime_error("DFlash2 width " + std::to_string(E) +
                               " is not the target's hidden size " +
                               std::to_string(target.width));
    std::array<std::uint32_t, 5> layers{};
    {
      const auto& ids = spec.target_layers;
      bool ok = ids.size() == layers.size();
      for (std::size_t i = 0; ok && i < ids.size(); ++i) {
        ok = ids[i] >= 1 && ids[i] < target.layers &&
             (i == 0 || ids[i] > ids[i - 1]);
        layers[i] = ok ? static_cast<std::uint32_t>(ids[i]) : 0;
      }
      if (!ok)
        throw std::runtime_error("unsupported DFlash2 target layers");
    }
    const Feature feature = spec.feature;
    if (spec.mask < 0 || spec.mask >= target.vocab)
      throw std::runtime_error("DFlash2 mask token outside the vocabulary");
    D.mask_id = spec.mask;
    if (target.vocab % 16 != 0)
      throw std::runtime_error("target vocabulary not a multiple of 16");
    D.target = target;
    D.head_rows = target.vocab;
    std::size_t total = 0;
    // A checkpoint's BF16 matrices go to one device staging buffer and are
    // quantized from there once every copy has landed.
    struct Pending {
      std::size_t offset;
      void* dst;
      int type;
      std::size_t values;
    };
    std::vector<Pending> pending;
    char* staging = nullptr;
    std::size_t staged = 0;
    std::vector<core::GgufMappedRegion> regions;
    if (ckpt) {
      regions.push_back({.data = ckpt->file.data(),
                         .size = ckpt->file.size(),
                         .file_descriptor = ckpt->file.PlatformHandle(),
                         .source_path = ckpt->weights});
      // each tensor at a 256-byte boundary
      const std::size_t bytes =
          ckpt->bf16_bytes + 256 * (ckpt->tensors.size() + 1);
      Check(hipMalloc(reinterpret_cast<void**>(&staging), bytes), "staging");
    }
    struct StagingFree {
      char*& p;
      ~StagingFree() {
        if (p)
          (void)hipFree(p);
      }
    } staging_free{staging};
    auto copy = [&](const void* src, std::size_t bytes, void* dst) {
      std::string e;
      if (!D.upload)
        D.upload = ::gufo::hip::WeightUpload::Create(
            ckpt ? std::span<const core::GgufMappedRegion>(regions)
                 : D.reader->GetMappedRegions(),
            &e);
      if (!D.upload || !D.upload->CopyMapped(src, bytes, dst, &e))
        throw std::runtime_error("weight upload: " + e);
    };
    auto upload = [&](const GgufTensorInfo& t) -> const void* {
      void* p = D.Alloc<char>(t.size_bytes);
      copy(t.data, t.size_bytes, p);
      total += t.size_bytes;
      return p;
    };
    auto checkpoint_tensor = [&](std::string_view n, std::uint64_t e) {
      const Dflash2CheckpointTensor* t = ckpt->Find(n);
      if (t == nullptr || t->rows * t->cols != e)
        throw std::runtime_error("unexpected tensor " + std::string(n));
      return t;
    };
    auto f32 = [&](std::string_view n, std::uint64_t e) -> const float* {
      if (ckpt) {
        const Dflash2CheckpointTensor* t = checkpoint_tensor(n, e);
        if (t->type != 0)
          throw std::runtime_error("unexpected tensor " + std::string(n));
        std::vector<float> host(e);
        for (std::uint64_t i = 0; i < e; ++i) {
          const std::uint32_t bits = static_cast<std::uint32_t>(t->bf16[i])
                                     << 16;
          std::memcpy(&host[i], &bits, sizeof(float));
        }
        float* p = D.Alloc<float>(e);
        Check(
            hipMemcpy(p, host.data(), e * sizeof(float), hipMemcpyHostToDevice),
            "upload");
        total += e * sizeof(float);
        return p;
      }
      const GgufTensorInfo* t = D.reader->FindTensor(n);
      if (t == nullptr || t->type != GgmlType::kF32 || t->ElementCount() != e)
        throw std::runtime_error("unexpected tensor " + std::string(n));
      return static_cast<const float*>(upload(*t));
    };
    auto mat = [&](std::string_view n, std::uint64_t rows, std::uint64_t cols) {
      if (ckpt) {
        const Dflash2CheckpointTensor* t = checkpoint_tensor(n, rows * cols);
        if (t->type == 0 || t->cols != cols)
          throw std::runtime_error("unexpected tensor " + std::string(n));
        const std::size_t values = rows * cols;
        const std::size_t bytes = values / 256 * (t->type == 12 ? 144 : 210);
        void* p = D.Alloc<char>(bytes);
        staged = (staged + 255) / 256 * 256;
        copy(t->bf16, values * 2, staging + staged);
        pending.push_back({staged, p, t->type, values});
        staged += values * 2;
        total += bytes;
        return Mat{p, t->type};
      }
      const GgufTensorInfo* t = D.reader->FindTensor(n);
      if (t == nullptr)
        throw std::runtime_error("missing tensor " + std::string(n));
      if ((t->type != GgmlType::kQ4_K && t->type != GgmlType::kQ6_K) ||
          t->ElementCount() != rows * cols)
        throw std::runtime_error("unexpected tensor " + std::string(n) +
                                 " (the Q4_K_M recipe: Q4_K or Q6_K)");
      return Mat{upload(*t), static_cast<int>(t->type)};
    };
    const std::uint64_t V = static_cast<std::uint64_t>(target.vocab);
    D.fc = mat("fc.weight", E, sh.feat());
    D.enc_norm = f32("enc.output_norm.weight", E);
    D.out_norm = f32("output_norm.weight", E);
    D.sel_hidden = mat("selector_hidden.weight", d2::kRank, E);
    D.pcb = mat("selector_predecessor.weight", V, d2::kRank);
    D.scb = mat("selector_successor.weight", V, d2::kRank);
    for (int l = 0; l < kLayers; ++l) {
      const std::string b = "blk." + std::to_string(l) + ".";
      auto& Y = D.layer[l];
      Y.attn_norm = f32(b + "attn_norm.weight", E);
      Y.ffn_norm = f32(b + "ffn_norm.weight", E);
      Y.q_norm = f32(b + "attn_q_norm.weight", d2::kHead);
      Y.k_norm = f32(b + "attn_k_norm.weight", d2::kHead);
      Y.wq = mat(b + "attn_q.weight", sh.q(), E);
      Y.wk = mat(b + "attn_k.weight", sh.kv(), E);
      Y.wv = mat(b + "attn_v.weight", sh.kv(), E);
      Y.wo = mat(b + "attn_output.weight", E, sh.q());
      Y.wg = mat(b + "ffn_gate.weight", sh.ff, E);
      Y.wu = mat(b + "ffn_up.weight", sh.ff, E);
      Y.wd = mat(b + "ffn_down.weight", E, sh.ff);
      Y.aconv_base = f32(b + "attn_conv_base", 4ull * E);
      Y.fconv_base = f32(b + "ffn_conv_base", 4ull * E);
      Y.aconv = mat(b + "attn_conv_proj.weight", sh.conv_coef(), E);
      Y.fconv = mat(b + "ffn_conv_proj.weight", sh.conv_coef(), E);
    }
    if (D.upload) {
      std::string e;
      const bool ok = D.upload->Finish(&e);
      D.upload.reset();
      if (!ok)
        throw std::runtime_error("weight upload: " + e);
    }
    for (const Pending& q : pending) {
      if (q.type == 12)
        rocm::QuantizeBf16ToQ4K(staging + q.offset, q.dst, q.values, nullptr);
      else
        rocm::QuantizeBf16ToQ6K(staging + q.offset, q.dst, q.values, nullptr);
    }
    if (!pending.empty()) {
      Check(hipGetLastError(), "quantize");
      Check(hipDeviceSynchronize(), "quantize");
    }
    constexpr std::size_t R = static_cast<std::size_t>(S) * B;
    D.x = D.Alloc<float>(R * E);
    D.h = D.Alloc<float>(R * E);
    D.y = D.Alloc<float>(R * E);
    D.h16 = D.Alloc<_Float16>(R * E);
    D.hc16 = D.Alloc<_Float16>(R * E);
    D.a16 = D.Alloc<_Float16>(R * sh.ff);
    D.q = D.Alloc<float>(R * sh.q());
    D.o16 = D.Alloc<_Float16>(R * sh.q());
    D.succ_f = D.Alloc<float>(R * d2::kTopK * d2::kRank);
    D.pred_f = D.Alloc<float>(R * d2::kTopK * d2::kRank);
    D.panc_f = D.Alloc<float>(static_cast<std::size_t>(S) * d2::kRank);
    D.k = D.Alloc<float>(R * sh.kv());
    D.v = D.Alloc<float>(R * sh.kv());
    D.g = D.Alloc<float>(R * sh.ff);
    D.u = D.Alloc<float>(R * sh.ff);
    D.coef = D.Alloc<float>(R * sh.conv_coef());
    D.hid = D.Alloc<float>(R * d2::kRank);
    D.logits = D.Alloc<float>(R * static_cast<std::size_t>(D.head_rows));
    D.head2 =
        D.Alloc<char>(static_cast<std::size_t>(D.head_rows) * (E / 256) * 84);
    d2::Q8ToQ2K(nullptr, target.output, D.head_rows, E, D.head2);
    D.cand_v = D.Alloc<float>(R * d2::kShortlist);
    D.cand_x = D.Alloc<float>(R * d2::kShortlist);
    D.cand_i = D.Alloc<int>(R * d2::kShortlist);
    D.tab_x = D.Alloc<float>(R * d2::kTableRows);
    D.wsa = D.Alloc<float>(static_cast<std::size_t>(S) * AttnWs(sh));
    D.tk_ws =
        D.Alloc<float>(d2::TopKWorkspace(static_cast<int>(R), D.head_rows));
    D.tk_vals = D.Alloc<float>(R * d2::kTopK);
    D.tk_ids = D.Alloc<int>(R * d2::kTopK);
    D.mask = D.Alloc<float>(E);
    D.d_anchor = D.Alloc<int>(S);
    D.d_pos = D.Alloc<int>(S);
    D.d_tok = D.Alloc<int>(R);
    D.d_conf = D.Alloc<float>(R);
    D.d_mass = D.Alloc<unsigned>(R * d2::kTopK);
    // GEMV activation scratch: 64 rows of up to feat() inputs
    const std::size_t qrows = 64;
    D.qa = D.Alloc<char>(qrows * sh.feat());
    D.qs = D.Alloc<float>(qrows * (sh.feat() / 32));
    D.xs = D.Alloc<float>(qrows * (sh.feat() / 32));
    D.xs16 = D.Alloc<float>(qrows * (sh.feat() / 16));
    D.c16 = D.Alloc<_Float16>(static_cast<std::size_t>(kInjectRows) * E);
    D.c = D.Alloc<float>(static_cast<std::size_t>(kInjectRows) * E);
    D.kraw = D.Alloc<float>(static_cast<std::size_t>(kLayers) * kInjectRows *
                            sh.kv());
    D.vraw = D.Alloc<float>(static_cast<std::size_t>(kLayers) * kInjectRows *
                            sh.kv());
    Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_in), 2 * S * sizeof(int)),
          "pinned");
    D.h_out_bytes = R * (2 * sizeof(int) + d2::kTopK * 2 * sizeof(int));
    Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_out), D.h_out_bytes),
          "pinned");
    // The mask row: the target's embedding of the mask token.
    Check(hipMemcpy(D.d_anchor, &D.mask_id, sizeof(int), hipMemcpyHostToDevice),
          "mask");
    d2::EmbedRow(nullptr, sh, target.token_embd, D.d_anchor, D.mask);
    Check(hipDeviceSynchronize(), "mask");
    if (D.reader)
      for (const auto& region : D.reader->GetMappedRegions())
        ::gufo::platform::ReleaseMappedPages(region.data, region.size);
    else
      ::gufo::platform::ReleaseMappedPages(ckpt->file.data(),
                                           ckpt->file.size());
    std::unique_ptr<Dflash2> out(new Dflash2(std::move(ip)));
    out->weight_bytes_ = total;
    out->width_ = static_cast<std::size_t>(E);
    out->feature_ = feature;
    out->target_layers_ = layers;
    return out;
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("DFlash2 draft ") + path + ": " + e.what();
    return nullptr;
  }
}

std::size_t Dflash2::StateBytes() const noexcept {
  return static_cast<std::size_t>(kLayers) * 2 * kRingRows * impl_->sh.kv() *
             sizeof(_Float16) +
         (kRingRows + kWindow) * WindowRowBytes() +
         kTableRows * sizeof(std::int32_t);
}

bool Dflash2::HasSubset() const noexcept {
  return impl_->target.prefix > 0;
}

void Dflash2::SetTable(hipStream_t s, State& st, std::size_t at,
                       std::span<const std::int32_t> ids) {
  if (at + ids.size() > kTableRows)
    throw std::runtime_error("dflash2: table overflow");
  if (!ids.empty()) {
    std::copy(ids.begin(), ids.end(), st.host_table + at);
    Check(hipMemcpyAsync(st.table + at, st.host_table + at, ids.size() * 4,
                         hipMemcpyHostToDevice, s),
          "table");
  }
  st.table_count = at + ids.size();
}

bool Dflash2::NewState(State* st, std::string* error) const {
  void* p = nullptr;
  if (hipMalloc(&p, StateBytes()) != hipSuccess) {
    if (error)
      *error = "DFlash2 session state allocation failed";
    return false;
  }
  auto* base = static_cast<_Float16*>(p);
  const std::size_t ring = kRingRows * impl_->sh.kv();
  for (int l = 0; l < kLayers; ++l) {
    st->k[l] = base + (2 * l) * ring;
    st->v[l] = base + (2 * l + 1) * ring;
  }
  st->width = width_;
  st->ctx = base + 2 * kLayers * ring;
  st->restore = st->ctx + kRingRows * width_;
  st->table = reinterpret_cast<std::int32_t*>(st->restore + kWindow * width_);
  if (hipHostMalloc(reinterpret_cast<void**>(&st->host_table),
                    kTableRows * sizeof(std::int32_t)) != hipSuccess) {
    (void)hipFree(p);
    if (error)
      *error = "DFlash2 session table allocation failed";
    return false;
  }
  if (hipEventCreateWithFlags(&st->stored, hipEventDisableTiming) !=
      hipSuccess) {
    (void)hipHostFree(st->host_table);
    (void)hipFree(p);
    *st = {};
    if (error)
      *error = "DFlash2 session event creation failed";
    return false;
  }
  st->table_count = 0;
  st->memory = p;
  st->first = st->valid = st->pending = st->pending_end = 0;
  return true;
}

void Dflash2::FreeState(State& st) noexcept {
  if (st.memory)
    (void)hipFree(st.memory);
  if (st.host_table)
    (void)hipHostFree(st.host_table);
  if (st.stored)
    (void)hipEventDestroy(st.stored);
  st = {};
}

void Dflash2::Truncate(State& st, std::size_t pos) noexcept {
  if (pos >= st.valid)
    return;
  st.valid = pos;
  st.first = std::min(st.first, pos);
}

Dflash2::Window Dflash2::LiveWindow(const State& st) noexcept {
  Window w;
  const std::size_t lo =
      std::max(st.first, st.valid > kWindow ? st.valid - kWindow : 0);
  const std::size_t rows = st.valid - lo;
  w.header.rows = static_cast<std::uint32_t>(rows);
  w.header.end = st.valid;
  const std::size_t r0 = lo % kRingRows;
  const std::size_t head = std::min(rows, kRingRows - r0);
  w.data[0] = st.ctx + r0 * st.width;
  w.bytes[0] = head * st.width * sizeof(_Float16);
  w.data[1] = st.ctx;
  w.bytes[1] = (rows - head) * st.width * sizeof(_Float16);
  return w;
}

void Dflash2::AwaitStored(const State& st) {
  if (st.stored != nullptr)
    Check(hipEventSynchronize(st.stored), "context wait");
}

void Dflash2::StoreContext(hipStream_t s, State& st, const _Float16* c16,
                           std::size_t pos0, int n, bool quantized) {
  Impl& D = *impl_;
  const d2::Shape& sh = D.sh;
  const int E = sh.embd;
  Mat w[2 * kLayers];
  int mm[2 * kLayers];
  float* y[2 * kLayers];
  const std::size_t kv = static_cast<std::size_t>(kInjectRows) * sh.kv();
  for (int l = 0; l < kLayers; ++l) {
    w[2 * l] = D.layer[l].wk;
    w[2 * l + 1] = D.layer[l].wv;
    mm[2 * l] = mm[2 * l + 1] = sh.kv();
    y[2 * l] = D.kraw + l * kv;
    y[2 * l + 1] = D.vraw + l * kv;
  }
  for (int done = 0; done < n; done += kInjectRows) {
    const int m = std::min(n - done, kInjectRows);
    const _Float16* c = c16 + static_cast<std::size_t>(done) * E;
    const int p = static_cast<int>(pos0 + static_cast<std::size_t>(done));
    // every layer's K and V of the same rows, quantized once
    D.Gemv(s, 2 * kLayers, w, mm, E, c, y, m, quantized && n <= kInjectRows,
           true);
    d2::KvStore5Args ka{};
    for (int l = 0; l < kLayers; ++l) {
      ka.k[l] = D.kraw + l * kv;
      ka.v[l] = D.vraw + l * kv;
      ka.knorm[l] = D.layer[l].k_norm;
      ka.kc[l] = st.k[l];
      ka.vc[l] = st.v[l];
      ka.cap[l] = static_cast<int>(kRingRows);
    }
    ka.ld = sh.kv();
    ka.pos0 = p;
    ka.n = m;
    ka.theta = D.theta;
    ka.eps = D.eps;
    d2::KvStore5(s, sh, ka);
    d2::StoreRing(s, sh, c, st.ctx, static_cast<int>(kRingRows), p, m);
  }
  // Context rows are queued between passes, never inside a graph capture.
  if (n > 0)
    Check(hipEventRecord(st.stored, s), "context stored");
}

void Dflash2::Inject(hipStream_t s, State& st, const _Float16* feats,
                     std::size_t pos0, int n) {
  Impl& D = *impl_;
  const d2::Shape& sh = D.sh;
  const int E = sh.embd;
  if (n <= 0)
    return;
  // a gap (or a rewrite reaching back past the ring's slack): the context
  // before pos0 is missing
  if (pos0 > st.valid || pos0 < st.first ||
      st.valid - pos0 > kRingRows - kWindow)
    st.first = pos0;
  // The ring keeps the last kRingRows positions: earlier rows of a longer
  // injection would be overwritten before this call returns, so a long
  // prompt pass encodes only its tail and leaves the same ring.
  const int skip =
      n > static_cast<int>(kRingRows) ? n - static_cast<int>(kRingRows) : 0;
  for (int done = skip; done < n; done += kInjectRows) {
    const int m = std::min(n - done, kInjectRows);
    D.Gemv(s, D.fc, E, sh.feat(),
           feats + static_cast<std::size_t>(done) * sh.feat(), D.c, m, false,
           true);
    // the encoded rows, and their int8 copy for the K/V projections
    d2::RmsNorm(s, sh, D.c, D.enc_norm, nullptr, D.c16, m, D.eps, D.Kq());
    StoreContext(s, st, D.c16, pos0 + static_cast<std::size_t>(done), m, true);
  }
  st.valid = pos0 + static_cast<std::size_t>(n);
}

void Dflash2::Encode(hipStream_t s, const _Float16* feats, int n,
                     _Float16* out) {
  Impl& D = *impl_;
  const d2::Shape& sh = D.sh;
  const int E = sh.embd;
  for (int done = 0; done < n; done += kInjectRows) {
    const int m = std::min(n - done, kInjectRows);
    D.Gemv(s, D.fc, E, sh.feat(),
           feats + static_cast<std::size_t>(done) * sh.feat(), D.c, m, false,
           true);
    d2::RmsNorm(s, sh, D.c, D.enc_norm, nullptr,
                out + static_cast<std::size_t>(done) * E, m, D.eps);
  }
}

void Dflash2::Rebuild(hipStream_t s, State& st) {
  if (st.pending == 0)
    return;
  const std::size_t n = std::min(st.pending, kWindow);
  const std::size_t pos0 = st.pending_end - n;
  st.pending = 0;
  StoreContext(s, st, st.restore, pos0, static_cast<int>(n), false);
  st.first = pos0;
  st.valid = st.pending_end;
}

void Dflash2::Propose(hipStream_t s, std::span<Request> req) {
  Impl& D = *impl_;
  const d2::Shape& sh = D.sh;
  const int E = sh.embd;
  const int ns = static_cast<int>(req.size());
  if (ns < 1 || ns > kMaxSessions)
    throw std::runtime_error("dflash2: bad proposal batch");
  int nmax = 0;
  for (int g = 0; g < ns; ++g) {
    req[g].n = std::clamp(req[g].n, 0, kMaxDraft);
    nmax = std::max(nmax, req[g].n);
    D.h_in[g] = req[g].anchor;
    D.h_in[S + g] = static_cast<int>(req[g].pos);
  }
  if (nmax == 0)
    return;
  Check(hipMemcpyAsync(D.d_anchor, D.h_in, 4 * ns, hipMemcpyHostToDevice, s),
        "anchor");
  Check(hipMemcpyAsync(D.d_pos, D.h_in + S, 4 * ns, hipMemcpyHostToDevice, s),
        "pos");
  const auto row = [](int g) { return static_cast<std::size_t>(g) * B; };
  const int rows = B * ns;
  // Every matrix is a K-quant: each producer writes the int8 copy its
  // consumer reads, no F16 copies.
  d2::Embed(s, sh, D.target.token_embd, D.d_anchor, D.mask,
            D.layer[0].attn_norm, D.x, D.h, nullptr, ns, D.eps, D.Kq());
  for (int l = 0; l < kLayers; ++l) {
    const auto& Y = D.layer[l];
    // attention, wrapped in the attention convolution
    D.Gemv(s, Y.aconv, sh.conv_coef(), E, D.h16, D.coef, rows, true);
    d2::DynConv(s, sh, D.h, D.coef, Y.aconv_base, 0, nullptr, nullptr, rows,
                D.Kq());
    {
      const Mat w[3] = {Y.wq, Y.wk, Y.wv};
      const int m[3] = {sh.q(), sh.kv(), sh.kv()};
      float* y[3] = {D.q, D.k, D.v};
      D.Gemv(s, 3, w, m, E, D.a16, y, rows, true);
    }
    d2::QkNormRope(s, sh, D.q, D.k, Y.q_norm, Y.k_norm, D.d_pos, D.theta, D.eps,
                   ns);
    d2::AttnBatch ab{};
    ab.count = ns;
    for (int g = 0; g < ns; ++g) {
      const State& st = *req[g].st;
      d2::AttnArgs& aa = ab.a[g];
      aa.q = D.q + row(g) * sh.q();
      aa.k = D.k + row(g) * sh.kv();
      aa.v = D.v + row(g) * sh.kv();
      aa.kc = st.k[l];
      aa.vc = st.v[l];
      aa.cap = static_cast<int>(kRingRows);
      aa.pos = D.d_pos + g;
      // block row 0 sees keys within kWindow - 1 positions
      aa.window = static_cast<int>(kWindow) - 1;
      aa.first = static_cast<int>(st.first);
      aa.ws = D.wsa + static_cast<std::size_t>(g) * AttnWs(sh);
      aa.out16 = nullptr;
      aa.kq = D.Kq();  // the wo input's int8 copy (session g's rows)
      const int pos_i = static_cast<int>(req[g].pos);
      const int lo = std::max(aa.first, std::max(0, pos_i - aa.window));
      aa.nsplits = d2::AttnSplits(std::max(0, pos_i - lo) + B);
      aa.row0 = static_cast<int>(row(g));
      aa.causal = D.causal;
    }
    d2::Attn(s, sh, ab);
    D.Gemv(s, Y.wo, E, sh.q(), D.o16, D.y, rows, true);
    d2::ConvAddNorm(s, sh, D.y, D.coef, Y.aconv_base, D.x, Y.ffn_norm, D.h,
                    nullptr, rows, D.eps, D.Kq());
    // MLP, wrapped in the MLP convolution
    D.Gemv(s, Y.fconv, sh.conv_coef(), E, D.h16, D.coef, rows, true);
    d2::DynConv(s, sh, D.h, D.coef, Y.fconv_base, 0, nullptr, nullptr, rows,
                D.Kq());
    {
      const Mat w[2] = {Y.wg, Y.wu};
      const int m[2] = {sh.ff, sh.ff};
      float* y[2] = {D.g, D.u};
      D.Gemv(s, 2, w, m, E, D.a16, y, rows, true);
    }
    d2::Swiglu(s, sh, D.g, D.u, nullptr, rows * sh.ff, D.Kq());
    D.Gemv(s, Y.wd, E, sh.ff, D.a16, D.y, rows, true);
    // the last norm writes F16 rows for the head (compacted below)
    const bool last = l + 1 == kLayers;
    d2::ConvAddNorm(s, sh, D.y, D.coef, Y.fconv_base, D.x,
                    last ? D.out_norm : D.layer[l + 1].attn_norm, D.h,
                    last ? D.h16 : nullptr, rows, D.eps,
                    last ? d2::KqOut{} : D.Kq());
  }
  // The head and the selector read only the rows proposals come from:
  // proposal j of session g comes from block row j + 1 (compacted).
  int off[S] = {};
  int hrows = 0;
  for (int g = 0; g < ns; ++g) {
    off[g] = hrows;
    hrows += req[g].n;
  }
  const _Float16* hh = D.h16 + E;  // one session: rows 1..n of its block
  if (ns > 1) {
    for (int g = 0; g < ns; ++g)
      if (req[g].n > 0)
        Check(hipMemcpyAsync(D.hc16 + static_cast<std::size_t>(off[g]) * E,
                             D.h16 + (row(g) + 1) * E,
                             static_cast<std::size_t>(req[g].n) * E * 2,
                             hipMemcpyDeviceToDevice, s),
              "head rows");
    hh = D.hc16;
  }
  // a shortlist from the draft-only Q2_K head, its exact Q8_0 logits, the
  // best 16. The draft vocabulary shortlists the head's leading rows and
  // adds its table's rows, exactly scored.
  bool subset = D.target.prefix > 0;
  for (int g = 0; g < ns; ++g)
    subset = subset && (req[g].n == 0 || req[g].subset);
  {
    const void* w = D.head2;
    float* y = D.logits;
    const int m = subset ? D.target.prefix : D.head_rows;
    const int n = subset ? D.target.prefix : D.target.vocab;
    d2::GemvK(s, 10, 1, &w, &m, E, hh, &y, hrows, D.qa, D.qs, D.xs, D.xs16);
    d2::TopK(s, D.logits, m, n, hrows, D.tk_ws, D.cand_v, D.cand_i,
             d2::kShortlist);
    d2::Rescore(s, sh, D.target.output, hh, D.cand_i, hrows, D.cand_x);
    if (subset) {
      d2::TableBatch tb{};
      for (int g = 0; g < ns; ++g)
        if (req[g].n > 0)
          tb.seq[tb.count++] = {
              .ids = req[g].st->table,
              .count = static_cast<int>(req[g].st->table_count),
              .row0 = off[g],
              .rows = req[g].n};
      d2::RescoreTable(s, sh, D.target.output, hh, tb, D.tab_x);
      d2::Top16OfListTable(s, D.cand_x, D.cand_i, D.tab_x, tb, hrows, D.tk_vals,
                           D.tk_ids);
    } else {
      d2::Top16OfList(s, D.cand_x, D.cand_i, hrows, D.tk_vals, D.tk_ids);
    }
  }
  // the selector's GEMV reads the Q2_K head's int8 copy of the rows
  D.Gemv(s, D.sel_hidden, d2::kRank, E, hh, D.hid, hrows, true);
  d2::DequantRows256(s, D.scb.type, D.scb.w, D.tk_ids, hrows * d2::kTopK,
                     D.succ_f);
  d2::DequantRows256(s, D.pcb.type, D.pcb.w, D.tk_ids, hrows * d2::kTopK,
                     D.pred_f);
  d2::DequantRows256(s, D.pcb.type, D.pcb.w, D.d_anchor, ns, D.panc_f);
  d2::SelectBatch sb{};
  sb.count = 0;
  for (int g = 0; g < ns; ++g) {
    if (req[g].n == 0)
      continue;
    d2::SelectSeq& q = sb.seq[sb.count++];
    const std::size_t o = static_cast<std::size_t>(off[g]);
    q.vals = D.tk_vals + o * d2::kTopK;
    q.ids = D.tk_ids + o * d2::kTopK;
    q.hid = D.hid + o * d2::kRank;
    q.sf = D.succ_f + o * d2::kTopK * d2::kRank;
    q.pf = D.pred_f + o * d2::kTopK * d2::kRank;
    q.pa = D.panc_f + static_cast<std::size_t>(g) * d2::kRank;
    q.tokens = D.d_tok + o;
    q.conf = D.d_conf + o;
    q.mass = D.d_mass + o * d2::kTopK;
    q.n = req[g].n;
    q.temperature = req[g].sampled ? std::max(req[g].temperature, 1e-3f) : 0.f;
    q.top_p = req[g].top_p;
    q.min_p = req[g].min_p;
    std::memcpy(q.u, req[g].u.data(), sizeof q.u);
  }
  d2::Select(s, D.softcap, sb);
  // one transfer: tokens, confidences, candidate ids, masses (hrows rows)
  const std::size_t hr = static_cast<std::size_t>(hrows);
  int* out_tok = reinterpret_cast<int*>(D.h_out);
  float* out_conf = reinterpret_cast<float*>(out_tok + hr);
  int* out_ids = reinterpret_cast<int*>(out_conf + hr);
  unsigned* out_mass = reinterpret_cast<unsigned*>(out_ids + hr * d2::kTopK);
  bool any_candidates = false;
  for (int g = 0; g < ns; ++g)
    any_candidates = any_candidates ||
                     ((req[g].sampled || req[g].constrained) && req[g].n > 0);
  Check(hipMemcpyAsync(out_tok, D.d_tok, hr * 4, hipMemcpyDeviceToHost, s),
        "drafts");
  Check(hipMemcpyAsync(out_conf, D.d_conf, hr * 4, hipMemcpyDeviceToHost, s),
        "confidence");
  if (any_candidates) {
    Check(hipMemcpyAsync(out_ids, D.tk_ids, hr * d2::kTopK * 4,
                         hipMemcpyDeviceToHost, s),
          "candidates");
    Check(hipMemcpyAsync(out_mass, D.d_mass, hr * d2::kTopK * 4,
                         hipMemcpyDeviceToHost, s),
          "masses");
  }
  Check(hipStreamSynchronize(s), "propose sync");
  for (int g = 0; g < ns; ++g) {
    Request& rq = req[g];
    const std::size_t o = static_cast<std::size_t>(off[g]);
    for (int j = 0; j < rq.n; ++j) {
      rq.tokens[j] = out_tok[o + j];
      rq.confidence[j] = out_conf[o + j];
      rq.top[j] = rq.confidence[j];  // greedy draws the top candidate
      if (rq.sampled || rq.constrained) {
        std::memcpy(rq.ids[j].data(), out_ids + (o + j) * d2::kTopK,
                    d2::kTopK * 4);
        std::memcpy(rq.mass[j].data(), out_mass + (o + j) * d2::kTopK,
                    d2::kTopK * 4);
      }
      if (rq.sampled) {
        const std::uint32_t top =
            *std::max_element(rq.mass[j].begin(), rq.mass[j].end());
        rq.top[j] = static_cast<float>(top) / static_cast<float>(1U << 24);
      }
    }
  }
}

}  // namespace gufo::models::qwen4exp
