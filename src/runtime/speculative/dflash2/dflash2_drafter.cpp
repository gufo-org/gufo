#include "src/runtime/speculative/dflash2/dflash2_drafter.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/platform/os/prefault.hpp"
#include "src/runtime/hip/buffer_sink.hpp"
#include "src/runtime/hip/weight_upload.hpp"
#include "src/runtime/speculative/dflash2/dflash2_drafter_kernels.hpp"
#include "src/runtime/speculative/dflash2/dflash2_drafter_q8.hpp"

namespace gufo::speculative {
namespace {

namespace d2 = dflash2;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("dflash2: ") + what + ": " +
                             hipGetErrorString(e));
}

using core::GgmlType;
using core::GgufReader;
using core::GgufTensorInfo;

/// A weight matrix: Q8_0 (q8::Gemv8's int8 WMMA GEMV) or a K-quant of the
/// Q4_K_M recipe (Q4_K, Q6_K: d2::GemvK). Activations are F16, quantized to
/// int8 per 32 values by the GEMVs.
struct Mat {
  const void* w = nullptr;
  int type = 0;  // ggml type
};

/// The GGUF's hyperparameters that are not the shape.
struct Hyper {
  float theta = 1e4f, eps = 1e-6f, softcap = 0.f;
  int mask_id = 0;
  std::size_t window = 0;  // 0: every position
  std::vector<std::uint32_t> target_layers;
};

}  // namespace

class Dflash2Drafter::Impl {
public:
  virtual ~Impl() = default;
  std::size_t weight_bytes = 0;
  Hyper hp;
  virtual int Hidden() const = 0;
  virtual int Block() const = 0;
  virtual int MaxSessions() const = 0;
  virtual std::size_t FeatureFloats() const = 0;
  virtual int KvWidth() const = 0;
  virtual void Inject(hipStream_t s, std::span<const Rows> rows) = 0;
  virtual std::size_t PrefillScratchFloats(int rows) const = 0;
  virtual void SetPrefillScratch(float* p, int rows, PrefillGemm* gemm) = 0;
  virtual void InjectPrefill16(hipStream_t s, State& st, const _Float16* feats,
                               std::size_t pos0, int n) = 0;
  virtual void ProposeBatch(hipStream_t s, std::span<Request> req) = 0;
};

namespace {

template<class S>
class ShapeImpl final : public Dflash2Drafter::Impl {
public:
  using State = Dflash2Drafter::State;
  using Rows = Dflash2Drafter::Rows;
  using Request = Dflash2Drafter::Request;
  using PrefillGemm = Dflash2Drafter::PrefillGemm;
  static constexpr int kE = S::E, B = S::B;
  /// Sessions of one batch: 64 block rows (the GEMVs' row limit).
  static constexpr int kSessions = 64 / B;
  static constexpr std::size_t kFeatureFloats =
      static_cast<std::size_t>(S::Feat);
  static_assert(kSessions <= Dflash2Drafter::kMaxSessions &&
                kSessions <= d2::kMaxSelect);
  static_assert(B - 1 <= Dflash2Drafter::kMaxDraft);

  ~ShapeImpl() override;
  /// With `sink`, every buffer is only requested from it.
  void Load(std::unique_ptr<GgufReader> r, const Dflash2Drafter::Target& t,
            ::gufo::hip::CountingSink* sink);

  int Hidden() const override { return kE; }
  int Block() const override { return B; }
  int MaxSessions() const override { return kSessions; }
  std::size_t FeatureFloats() const override { return kFeatureFloats; }
  int KvWidth() const override { return S::KV; }
  void Inject(hipStream_t s, std::span<const Rows> rows) override;
  std::size_t PrefillScratchFloats(int rows) const override;
  void SetPrefillScratch(float* p, int rows, PrefillGemm* gemm) override;
  void InjectPrefill16(hipStream_t s, State& st, const _Float16* feats,
                       std::size_t pos0, int n) override;
  void ProposeBatch(hipStream_t s, std::span<Request> req) override;

private:
  std::unique_ptr<GgufReader> reader;
  Dflash2Drafter::Target target{};
  std::vector<void*> allocs;
  ::gufo::hip::CountingSink* counter = nullptr;
  std::unique_ptr<::gufo::hip::WeightUpload> upload;
  std::size_t total = 0;
  // The target head's rows the drafter scores: the text vocabulary rounded up
  // to 16. A draft-only Q2_K copy of them (head2, made at load) shortlists
  // d2::kShortlist rows per draft row; their exact logits come from the
  // target's Q8_0 rows.
  int head_rows = 0;
  void* head2 = nullptr;
  static constexpr int kShortlistRows = 32;  // head rows of the Q2_K path
  _Float16* hc16 = nullptr;  // the head's rows, compacted: [S * B][E]
  float *cand_v = nullptr, *cand_x = nullptr;
  int* cand_i = nullptr;

  struct Layer {
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm, *aconv_base,
        *fconv_base;
    Mat wq, wk, wv, wo, wg, wu, wd, aconv, fconv;
  };
  std::array<Layer, 5> layer{};
  Mat fc, sel_hidden, pcb, scb;
  const float *enc_norm = nullptr, *out_norm = nullptr;

  // block scratch: kSessions blocks of B rows
  float *x, *h, *q, *k, *v, *y, *g, *u, *coef, *hid, *logits, *wsa, *tk_ws,
      *tk_vals, *mask, *d_conf;
  int *tk_ids, *d_anchor, *d_pos, *d_tok;
  _Float16 *h16, *a16, *o16;
  float* xs;    // per-32 activation sums of the Q4_K GEMV
  float* xs16;  // per-16 activation sums of the Q2_K GEMV
  // the selector's codebook rows of every block row's candidates and of the
  // anchors, F32
  float *succ_f, *pred_f, *panc_f;
  void* qa = nullptr;
  float* qs = nullptr;
  void* qa8 = nullptr;  // the Q8_0 GEMVs' quantized input
  float* qs8 = nullptr;
  int* h_in = nullptr;
  float* h_out = nullptr;
  // injection scratch of the decode steps' GEMVs: kInjectRows rows (prefill
  // rows take the dense GEMMs and the pf_ scratch)
  static constexpr int kInjectRows = 64;
  _Float16 *f16, *c16;
  float *c, *kraw, *vraw;
  // prefill injection (SetPrefillScratch): up to pf_rows rows of the encoded
  // context (F32, F16), one layer's K and V (chunks of kPrefillChunk rows:
  // their GEMM operands and outputs stay in the 32 MB last-level cache;
  // 4096-row K/V projections took 3.5x as long as 2048 rows, and 1024-row
  // chunks measured fastest)
  static constexpr int kPrefillChunk = 1024;
  int pf_rows = 0;
  float *pf_c = nullptr, *pf_k = nullptr, *pf_v = nullptr;
  _Float16* pf_c16 = nullptr;
  PrefillGemm* pf_gemm = nullptr;

  template<class T>
  T* Alloc(std::size_t n) {
    if (counter != nullptr)
      return counter->Take<T>(n);
    void* p = nullptr;
    Check(hipMalloc(&p, n * sizeof(T)), "scratch");
    allocs.push_back(p);
    return static_cast<T*>(p);
  }
  const GgufTensorInfo& Need(std::string_view name, GgmlType type,
                             std::uint64_t elements) const {
    const GgufTensorInfo* t = reader->FindTensor(name);
    if (t == nullptr)
      throw std::runtime_error("missing tensor " + std::string(name));
    if (t->type != type || t->ElementCount() != elements)
      throw std::runtime_error("unexpected tensor " + std::string(name));
    return *t;
  }
  const void* Upload(const GgufTensorInfo& t) {
    void* p = Alloc<char>(t.size_bytes);
    total += t.size_bytes;
    if (counter != nullptr)
      return p;
    std::string error;
    if (!upload)
      upload =
          ::gufo::hip::WeightUpload::Create(reader->GetMappedRegions(), &error);
    if (!upload || !upload->CopyMapped(t.data, t.size_bytes, p, &error))
      throw std::runtime_error("weight upload: " + error);
    return p;
  }
  const float* F32(std::string_view n, std::uint64_t e) {
    return static_cast<const float*>(Upload(Need(n, GgmlType::kF32, e)));
  }
  /// Q8_0 or the Q4_K_M recipe's Q4_K / Q6_K (llama-quantize of the BF16
  /// GGUF).
  Mat W(std::string_view name, std::uint64_t rows, std::uint64_t cols) {
    const GgufTensorInfo* t = reader->FindTensor(name);
    if (t == nullptr)
      throw std::runtime_error("missing tensor " + std::string(name));
    if ((t->type != GgmlType::kQ8_0 && t->type != GgmlType::kQ4_K &&
         t->type != GgmlType::kQ6_K) ||
        t->ElementCount() != rows * cols)
      throw std::runtime_error("unexpected tensor " + std::string(name) +
                               " (Q8_0, Q4_K or Q6_K)");
    return {Upload(*t), static_cast<int>(t->type)};
  }

  /// y[i] = W[i] x for `n` (<= 12) matrices of one input (rows of `k` F16
  /// values): int8 WMMA launches per weight type (Q8_0: up to three matrices
  /// each; Q4_K, Q6_K: all), the input quantized once per format family.
  /// `ready`: the producer of x already wrote its K-quant int8 copy (Kq).
  void Gemv(hipStream_t s, int n, const Mat* w, const int* m, int k,
            const _Float16* x16, float* const* yy_out, int rows,
            bool ready = false) {
    bool kquant = ready, q8 = false;
    for (const GgmlType type :
         {GgmlType::kQ8_0, GgmlType::kQ4_K, GgmlType::kQ6_K}) {
      for (int i0 = 0; i0 < n;) {
        // Q8_0: three matrices per launch; K-quants: all of them
        const int cap = type == GgmlType::kQ8_0 ? 3 : d2::kMaxGemvMats;
        const void* p[d2::kMaxGemvMats] = {};
        int mm[d2::kMaxGemvMats] = {};
        float* yy[d2::kMaxGemvMats] = {};
        int cnt = 0;
        for (; i0 < n && cnt < cap; ++i0)
          if (w[i0].type == static_cast<int>(type)) {
            p[cnt] = w[i0].w;
            mm[cnt] = m[i0];
            yy[cnt++] = yy_out[i0];
          }
        if (cnt == 0)
          break;
        if (type == GgmlType::kQ8_0) {
          if (!q8)
            d2::q8::QuantQ8(s, x16, rows, k, qa8, qs8);
          q8 = true;
          d2::q8::Gemv8NQ(s, cnt, p, mm, k, yy, rows, qa8, qs8);
        } else {
          d2::GemvK(s, static_cast<int>(type), cnt, p, mm, k, x16, yy, rows, qa,
                    qs, xs, xs16, kquant);
          kquant = true;
        }
      }
    }
  }
  void Gemv(hipStream_t s, const Mat& w, int m, int k, const _Float16* x16,
            float* yy, int rows, bool ready = false) {
    Gemv(s, 1, &w, &m, k, x16, &yy, rows, ready);
  }
  /// Whether the matrices all take K-quant activations (their producer can
  /// write the int8 copy).
  static bool AllK(std::initializer_list<const Mat*> w) {
    for (const Mat* m : w)
      if (m->type == static_cast<int>(GgmlType::kQ8_0))
        return false;
    return true;
  }
  d2::KqOut Kq(bool on) const {
    if (!on)
      return {};
    return {.qa = qa, .qs = qs, .xs = xs};
  }
};

template<class S>
ShapeImpl<S>::~ShapeImpl() {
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

template<class S>
void ShapeImpl<S>::Load(std::unique_ptr<GgufReader> r_,
                        const Dflash2Drafter::Target& t,
                        ::gufo::hip::CountingSink* sink) {
  reader = std::move(r_);
  counter = sink;
  const GgufReader& r = *reader;
  target = t;
  head_rows = (t.vocab + 15) / 16 * 16;
  {
    const auto* emb = r.FindTensor("selector_predecessor.weight");
    if (emb == nullptr || emb->ElementCount() % d2::kRank != 0 ||
        emb->ElementCount() / d2::kRank < static_cast<std::uint64_t>(head_rows))
      throw std::runtime_error("unexpected DFlash2 selector codebooks");
  }
  const std::uint64_t V =
      r.FindTensor("selector_predecessor.weight")->ElementCount() / d2::kRank;
  fc = W("fc.weight", kE, S::Feat);
  enc_norm = F32("enc.output_norm.weight", kE);
  out_norm = F32("output_norm.weight", kE);
  sel_hidden = W("selector_hidden.weight", d2::kRank, kE);
  pcb = W("selector_predecessor.weight", V, d2::kRank);
  scb = W("selector_successor.weight", V, d2::kRank);
  for (int l = 0; l < 5; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    auto& Y = layer[l];
    Y.attn_norm = F32(b + "attn_norm.weight", kE);
    Y.ffn_norm = F32(b + "ffn_norm.weight", kE);
    Y.q_norm = F32(b + "attn_q_norm.weight", d2::kHead);
    Y.k_norm = F32(b + "attn_k_norm.weight", d2::kHead);
    Y.wq = W(b + "attn_q.weight", S::Q, kE);
    Y.wk = W(b + "attn_k.weight", S::KV, kE);
    Y.wv = W(b + "attn_v.weight", S::KV, kE);
    Y.wo = W(b + "attn_output.weight", kE, S::Q);
    Y.wg = W(b + "ffn_gate.weight", S::FF, kE);
    Y.wu = W(b + "ffn_up.weight", S::FF, kE);
    Y.wd = W(b + "ffn_down.weight", kE, S::FF);
    Y.aconv_base = F32(b + "attn_conv_base", 4ull * kE);
    Y.fconv_base = F32(b + "ffn_conv_base", 4ull * kE);
    Y.aconv = W(b + "attn_conv_proj.weight", S::ConvCoef, kE);
    Y.fconv = W(b + "ffn_conv_proj.weight", S::ConvCoef, kE);
  }
  if (upload) {
    std::string upload_error;
    const bool uploaded = upload->Finish(&upload_error);
    upload.reset();
    if (!uploaded)
      throw std::runtime_error("weight upload: " + upload_error);
  }
  weight_bytes = total;
  constexpr std::size_t R = static_cast<std::size_t>(kSessions) * B;
  // the widest GEMV input: the features, the FF and the attention output
  constexpr std::size_t kMaxK =
      static_cast<std::size_t>(std::max({S::Feat, S::FF, S::Q, S::E}));
  x = Alloc<float>(R * kE);
  h = Alloc<float>(R * kE);
  y = Alloc<float>(R * kE);
  h16 = Alloc<_Float16>(R * kE);
  hc16 = Alloc<_Float16>(R * kE);
  a16 = Alloc<_Float16>(R * S::FF);
  q = Alloc<float>(R * S::Q);
  o16 = Alloc<_Float16>(R * S::Q);
  succ_f = Alloc<float>(R * d2::kTopK * d2::kRank);
  pred_f = Alloc<float>(R * d2::kTopK * d2::kRank);
  panc_f = Alloc<float>(static_cast<std::size_t>(kSessions) * d2::kRank);
  k = Alloc<float>(R * S::KV);
  v = Alloc<float>(R * S::KV);
  g = Alloc<float>(R * S::FF);
  u = Alloc<float>(R * S::FF);
  coef = Alloc<float>(R * S::ConvCoef);
  hid = Alloc<float>(R * d2::kRank);
  logits = Alloc<float>(R * static_cast<std::size_t>(head_rows));
  head2 = Alloc<char>(static_cast<std::size_t>(head_rows) * (kE / 256) * 84);
  if (counter == nullptr)
    d2::Q8ToQ2K(nullptr, t.output, head_rows, kE, head2);
  cand_v = Alloc<float>(R * d2::kShortlist);
  cand_x = Alloc<float>(R * d2::kShortlist);
  cand_i = Alloc<int>(R * d2::kShortlist);
  wsa = Alloc<float>(static_cast<std::size_t>(S::H) * d2::kAttnSplits * B *
                     (d2::kHead + 2));
  tk_ws = Alloc<float>(d2::TopKWorkspace(static_cast<int>(R), head_rows));
  tk_vals = Alloc<float>(R * d2::kTopK);
  tk_ids = Alloc<int>(R * d2::kTopK);
  mask = Alloc<float>(kE);
  d_anchor = Alloc<int>(kSessions);
  d_pos = Alloc<int>(kSessions);
  d_tok = Alloc<int>(kSessions * B);
  d_conf = Alloc<float>(kSessions * B);
  // GEMV quantization scratch for 64 rows of up to kMaxK inputs
  qa = Alloc<char>(64 * kMaxK);
  qa8 = Alloc<char>(64 * kMaxK);
  qs8 = Alloc<float>(64 * (kMaxK / 32));
  qs = Alloc<float>(64 * (kMaxK / 32));
  xs = Alloc<float>(64 * (kMaxK / 32));
  xs16 = Alloc<float>(64 * (kMaxK / 16));
  f16 = Alloc<_Float16>(static_cast<std::size_t>(kInjectRows) * S::Feat);
  c16 = Alloc<_Float16>(static_cast<std::size_t>(kInjectRows) * kE);
  c = Alloc<float>(static_cast<std::size_t>(kInjectRows) * kE);
  kraw = Alloc<float>(static_cast<std::size_t>(5) * kInjectRows * S::KV);
  vraw = Alloc<float>(static_cast<std::size_t>(5) * kInjectRows * S::KV);
  if (counter != nullptr) {
    void* unused = nullptr;
    (void)counter->Pinned(&unused, 2 * kSessions * (1 + B) * sizeof(int),
                          "pinned");
    return;
  }
  Check(hipHostMalloc(reinterpret_cast<void**>(&h_in),
                      2 * kSessions * sizeof(int)),
        "pinned");
  Check(hipHostMalloc(reinterpret_cast<void**>(&h_out),
                      2 * kSessions * B * sizeof(float)),
        "pinned");
  // The mask row: the target's embedding of the mask token (block row 0 of
  // a one-session Embed; its other rows read `mask`, not yet written, and are
  // not kept).
  Check(hipMemcpy(d_anchor, &hp.mask_id, sizeof(int), hipMemcpyHostToDevice),
        "mask");
  Check(hipMemset(mask, 0, kE * sizeof(float)), "mask");
  d2::Embed<S>(nullptr, t.token_embd, t.token_embd_norm, d_anchor, mask,
               layer[0].attn_norm, x, h, h16, 1, hp.eps);
  Check(hipMemcpy(mask, x, kE * sizeof(float), hipMemcpyDeviceToDevice),
        "mask");
  Check(hipDeviceSynchronize(), "mask");
  for (const auto& region : reader->GetMappedRegions())
    ::gufo::platform::ReleaseMappedPages(region.data, region.size);
}

// Pinned rows need a full-attention drafter and room for the ring in every
// layer. Checked before any state changes.
void CheckSink(const Dflash2Drafter::State& st, std::size_t window) {
  if (st.sink == 0)
    return;
  bool fits = window == 0;
  for (int l = 0; l < Dflash2Drafter::kLayers; ++l)
    fits = fits && st.sink < st.cap[l];
  if (!fits)
    throw std::runtime_error(
        "dflash2: pinned rows need a full-attention drafter and a larger ring");
}

template<class S>
void ShapeImpl<S>::Inject(hipStream_t s, std::span<const Rows> rows) {
  Mat w[10];
  int mm[10];
  float* yv[10];
  const std::size_t kv = static_cast<std::size_t>(kInjectRows) * S::KV;
  for (int l = 0; l < 5; ++l) {
    w[2 * l] = layer[l].wk;
    w[2 * l + 1] = layer[l].wv;
    mm[2 * l] = mm[2 * l + 1] = S::KV;
    yv[2 * l] = kraw + l * kv;
    yv[2 * l + 1] = vraw + l * kv;
  }
  // the features and the encoded rows straight into the K-quant GEMVs' int8
  // inputs when every matrix takes them
  bool kq_kv = true;
  for (const Mat& m : w)
    kq_kv = kq_kv && AllK({&m});
  const bool kq_fc = AllK({&fc});
  const int chunk = kInjectRows;
  // One pass: the pieces (session rows) of up to `chunk` rows in all.
  struct Piece {
    State* st;
    const float* f;
    std::size_t pos0;
    int n;
  };
  auto pass = [&](std::span<const Piece> ps, int m) {
    int off = 0;
    for (const Piece& p : ps) {
      if (kq_fc)
        d2::QuantF32(s, p.f, p.n, S::Feat, Kq(true), off);
      else
        d2::q8::ToHalf(s, p.f, static_cast<std::size_t>(p.n) * kFeatureFloats,
                       f16 + static_cast<std::size_t>(off) * kFeatureFloats);
      off += p.n;
    }
    Gemv(s, fc, kE, S::Feat, f16, c, m, kq_fc);
    d2::RmsNorm<S>(s, c, enc_norm, nullptr, c16, m, hp.eps, Kq(kq_kv));
    // every layer's K and V of the same encoded rows, quantized once
    Gemv(s, 10, w, mm, kE, c16, yv, m, kq_kv);
    off = 0;
    for (const Piece& p : ps) {
      State& st = *p.st;
      d2::KvStore5Args ka{};
      for (int l = 0; l < 5; ++l) {
        ka.k[l] = kraw + l * kv + static_cast<std::size_t>(off) * S::KV;
        ka.v[l] = vraw + l * kv + static_cast<std::size_t>(off) * S::KV;
        ka.knorm[l] = layer[l].k_norm;
        ka.kc[l] = static_cast<_Float16*>(st.k[l]);
        ka.vc[l] = static_cast<_Float16*>(st.v[l]);
        ka.cap[l] = static_cast<int>(st.cap[l]);
      }
      ka.sink = static_cast<int>(st.sink);
      ka.ld = S::KV;
      ka.pos0 = static_cast<int>(p.pos0);
      ka.n = p.n;
      ka.theta = hp.theta;
      ka.eps = hp.eps;
      d2::KvStore5<S>(s, ka);
      off += p.n;
    }
  };
  Piece buf[kSessions];
  int nbuf = 0, mbuf = 0;
  auto flush = [&] {
    if (nbuf > 0)
      pass(std::span<const Piece>(buf, nbuf), mbuf);
    nbuf = mbuf = 0;
  };
  // reject a bad session before any session's context changes
  for (const Rows& r : rows)
    if (r.n > 0)
      CheckSink(*r.st, hp.window);
  for (const Rows& r : rows) {
    if (r.n <= 0)
      continue;
    State& st = *r.st;
    Dflash2Drafter::Admit(st, r.pos0, static_cast<std::size_t>(r.n));
    for (int done = 0; done < r.n;) {
      if (mbuf == chunk || nbuf == kSessions)
        flush();
      const int m = std::min(r.n - done, chunk - mbuf);
      buf[nbuf++] = {&st,
                     r.feats + static_cast<std::size_t>(done) * kFeatureFloats,
                     r.pos0 + static_cast<std::size_t>(done), m};
      mbuf += m;
      done += m;
    }
    st.valid = r.pos0 + static_cast<std::size_t>(r.n);
    // no Markov vector: keep its position with the context (checkpoints and
    // restores check it)
    st.f_pos = st.valid - 1;
  }
  flush();
}

template<class S>
std::size_t ShapeImpl<S>::PrefillScratchFloats(int rows) const {
  const std::size_t r = static_cast<std::size_t>(std::min(rows, kPrefillChunk));
  // c (F32), c16 (F16), one layer's K and V (F32)
  return r * kE + r * kE / 2 + 2 * r * S::KV;
}

template<class S>
void ShapeImpl<S>::SetPrefillScratch(float* p, int rows, PrefillGemm* gemm) {
  rows = std::min(rows, kPrefillChunk);
  const std::size_t r = static_cast<std::size_t>(rows);
  pf_rows = rows;
  pf_c = p;
  pf_c16 = reinterpret_cast<_Float16*>(p + r * kE);
  pf_k = p + r * kE + r * kE / 2;
  pf_v = pf_k + r * S::KV;
  pf_gemm = gemm;
}

template<class S>
void ShapeImpl<S>::InjectPrefill16(hipStream_t s, State& st,
                                   const _Float16* feats, std::size_t pos0,
                                   int n) {
  if (n <= 0)
    return;
  if (pf_rows < 1 || pf_gemm == nullptr)
    throw std::runtime_error("dflash2: no prefill injection scratch");
  CheckSink(st, hp.window);
  Dflash2Drafter::Admit(st, pos0, static_cast<std::size_t>(n));
  for (int done = 0; done < n; done += pf_rows) {
    const int m = std::min(n - done, pf_rows);
    pf_gemm->Begin(s, m);
    pf_gemm->Gemm(s, fc.type, fc.w, kE, S::Feat,
                  feats + static_cast<std::size_t>(done) * kFeatureFloats,
                  pf_c);
    d2::RmsNorm<S>(s, pf_c, enc_norm, nullptr, pf_c16, m, hp.eps);
    for (int l = 0; l < 5; ++l) {
      const auto& Y = layer[l];
      pf_gemm->Gemm(s, Y.wk.type, Y.wk.w, S::KV, kE, pf_c16, pf_k);
      pf_gemm->Gemm(s, Y.wv.type, Y.wv.w, S::KV, kE, pf_c16, pf_v);
      d2::KvStore5Args ka{};
      ka.k[0] = pf_k;
      ka.v[0] = pf_v;
      ka.knorm[0] = Y.k_norm;
      ka.kc[0] = static_cast<_Float16*>(st.k[l]);
      ka.vc[0] = static_cast<_Float16*>(st.v[l]);
      ka.cap[0] = static_cast<int>(st.cap[l]);
      ka.sink = static_cast<int>(st.sink);
      ka.ld = S::KV;
      ka.pos0 = static_cast<int>(pos0 + static_cast<std::size_t>(done));
      ka.n = m;
      ka.theta = hp.theta;
      ka.eps = hp.eps;
      ka.layers = 1;
      d2::KvStore5<S>(s, ka);
    }
  }
  st.valid = pos0 + static_cast<std::size_t>(n);
  st.f_pos = st.valid - 1;
}

template<class S>
void ShapeImpl<S>::ProposeBatch(hipStream_t s, std::span<Request> req) {
  const int ns = static_cast<int>(req.size());
  if (ns < 1 || ns > kSessions)
    throw std::runtime_error("dflash2: bad proposal batch");
  int nmax = 0;
  for (int gi = 0; gi < ns; ++gi) {
    req[gi].n = std::clamp(req[gi].n, 0, B - 1);
    req[gi].done = 0;
    nmax = std::max(nmax, req[gi].n);
    h_in[gi] = req[gi].anchor;
    h_in[kSessions + gi] = static_cast<int>(req[gi].pos);
  }
  if (nmax == 0)
    return;
  Check(hipMemcpyAsync(d_anchor, h_in, 4 * ns, hipMemcpyHostToDevice, s),
        "anchor");
  Check(
      hipMemcpyAsync(d_pos, h_in + kSessions, 4 * ns, hipMemcpyHostToDevice, s),
      "pos");
  const auto row = [](int gi) { return static_cast<std::size_t>(gi) * B; };
  const int rows = B * ns;
  // F16 copies only for consumers without the int8 copy (Q8_0 matrices)
  auto f16_of = [](bool kq, _Float16* p) { return kq ? nullptr : p; };
  const bool kq_ac0 = AllK({&layer[0].aconv});
  d2::Embed<S>(s, target.token_embd, target.token_embd_norm, d_anchor, mask,
               layer[0].attn_norm, x, h, f16_of(kq_ac0, h16), ns, hp.eps,
               Kq(kq_ac0));
  // Each producer writes the int8 copy its K-quant consumers read (Kq).
  for (int l = 0; l < 5; ++l) {
    const auto& Y = layer[l];
    const bool kq_ac = AllK({&Y.aconv});
    const bool kq_qkv = AllK({&Y.wq, &Y.wk, &Y.wv}), kq_o = AllK({&Y.wo}),
               kq_fc = AllK({&Y.fconv}), kq_gu = AllK({&Y.wg, &Y.wu}),
               kq_d = AllK({&Y.wd});
    // attention, wrapped in the attention convolution (the previous layer's
    // norm wrote this one's int8 input)
    Gemv(s, Y.aconv, S::ConvCoef, kE, h16, coef, rows, kq_ac);
    d2::DynConv<S>(s, h, coef, Y.aconv_base, 0, nullptr, f16_of(kq_qkv, a16),
                   rows, Kq(kq_qkv));
    {
      const Mat wm[3] = {Y.wq, Y.wk, Y.wv};
      const int m[3] = {S::Q, S::KV, S::KV};
      float* yv[3] = {q, k, v};
      Gemv(s, 3, wm, m, kE, a16, yv, rows, kq_qkv);
    }
    for (int gi = 0; gi < ns; ++gi) {
      const State& st = *req[gi].st;
      float* qg = q + row(gi) * S::Q;
      float* kg = k + row(gi) * S::KV;
      float* vg = v + row(gi) * S::KV;
      d2::QkNormRope<S>(s, qg, kg, Y.q_norm, Y.k_norm, d_pos + gi, hp.theta,
                        hp.eps);
      d2::AttnArgs aa{};
      aa.q = qg;
      aa.k = kg;
      aa.v = vg;
      aa.kc = static_cast<const _Float16*>(st.k[l]);
      aa.vc = static_cast<const _Float16*>(st.v[l]);
      aa.cap = static_cast<int>(st.cap[l]);
      aa.pos = d_pos + gi;
      // block row 0 sees keys within window - 1 positions (the checkpoint's
      // q - k < window); later rows reach as far. No window: every position.
      aa.window = hp.window > 0 ? static_cast<int>(hp.window) - 1 : 1 << 30;
      aa.first =
          static_cast<int>(Dflash2Drafter::RingFirst(st, l, req[gi].pos));
      aa.sink = static_cast<int>(st.sink);
      aa.pinned = static_cast<int>(st.sink_valid);
      aa.ws = wsa;
      aa.out16 = kq_o ? nullptr : o16 + row(gi) * S::Q;
      if (kq_o)  // the wo input's int8 copy (session gi's rows)
        aa.kq = Kq(true);
      const int pos_i = static_cast<int>(req[gi].pos);
      const int lo = std::max(aa.first, std::max(0, pos_i - aa.window));
      const int nkeys = std::min(aa.pinned, lo) + std::max(0, pos_i - lo) + B;
      aa.nsplits = d2::AttnSplits(nkeys);
      aa.row0 = static_cast<int>(row(gi));
      d2::Attn<S>(s, aa);
    }
    Gemv(s, Y.wo, kE, S::Q, o16, y, rows, kq_o);
    d2::ConvAddNorm<S>(s, y, coef, Y.aconv_base, x, Y.ffn_norm, h,
                       f16_of(kq_fc, h16), rows, hp.eps, Kq(kq_fc));
    // MLP, wrapped in the MLP convolution
    Gemv(s, Y.fconv, S::ConvCoef, kE, h16, coef, rows, kq_fc);
    d2::DynConv<S>(s, h, coef, Y.fconv_base, 0, nullptr, f16_of(kq_gu, a16),
                   rows, Kq(kq_gu));
    {
      const Mat wm[2] = {Y.wg, Y.wu};
      const int m[2] = {S::FF, S::FF};
      float* yv[2] = {g, u};
      Gemv(s, 2, wm, m, kE, a16, yv, rows, kq_gu);
    }
    d2::Swiglu<S>(s, g, u, f16_of(kq_d, a16), rows * S::FF, Kq(kq_d));
    Gemv(s, Y.wd, kE, S::FF, a16, y, rows, kq_d);
    // the next layer's attention convolution reads the norm's int8 copy (the
    // head compacts its rows and quantizes them itself)
    const bool kq_next = l < 4 && AllK({&layer[l + 1].aconv});
    d2::ConvAddNorm<S>(s, y, coef, Y.fconv_base, x,
                       l < 4 ? layer[l + 1].attn_norm : out_norm, h,
                       f16_of(kq_next, h16), rows, hp.eps, Kq(kq_next));
  }
  // The head and the selector read only the rows proposals come from:
  // proposal j of session g comes from block row j + 1, so session g needs
  // rows 1..n_g of its block (compacted, session after session; one session's
  // rows are already contiguous). Up to kShortlistRows rows: a shortlist from
  // the Q2_K copy, its exact Q8_0 logits, the best 16. More rows make the
  // 2-bit GEMV compute bound (64 rows: 4.2 ms against 2.7 for the Q8_0 head),
  // so they take the Q8_0 head's top 16 directly.
  int off[kSessions] = {};
  int hrows = 0;
  for (int gi = 0; gi < ns; ++gi) {
    off[gi] = hrows;
    hrows += req[gi].n;
  }
  const _Float16* hh = h16 + kE;  // one session: rows 1..n of its block
  if (ns > 1) {
    for (int gi = 0; gi < ns; ++gi)
      if (req[gi].n > 0)
        Check(hipMemcpyAsync(hc16 + static_cast<std::size_t>(off[gi]) * kE,
                             h16 + (row(gi) + 1) * kE,
                             static_cast<std::size_t>(req[gi].n) * kE * 2,
                             hipMemcpyDeviceToDevice, s),
              "head rows");
    hh = hc16;
  }
  if (hrows <= kShortlistRows) {
    const void* wh = head2;
    float* yl = logits;
    d2::GemvK(s, static_cast<int>(GgmlType::kQ2_K), 1, &wh, &head_rows, kE, hh,
              &yl, hrows, qa, qs, xs, xs16);
    d2::TopK(s, logits, head_rows, target.vocab, hrows, tk_ws, cand_v, cand_i,
             d2::kShortlist);
    d2::Rescore<S>(s, target.output, hh, cand_i, hrows, cand_x);
    d2::Top16OfList(s, cand_x, cand_i, hrows, tk_vals, tk_ids);
  } else {
    d2::q8::Gemv8(s, target.output, head_rows, kE, hh, logits, hrows, qa, qs);
    d2::TopK(s, logits, head_rows, target.vocab, hrows, tk_ws, tk_vals, tk_ids);
  }
  // the selector's K-quant GEMV reads the Q2_K head's int8 copy of the rows
  // (the Q8_0 head path quantizes them in its own format)
  Gemv(s, sel_hidden, d2::kRank, kE, hh, hid, hrows,
       hrows <= kShortlistRows && AllK({&sel_hidden}));
  // the codebook rows the walk reads, dequantized: every candidate's
  // successor and predecessor rows and the anchors' predecessor rows
  d2::q8::EmbedRows(s, scb.type, scb.w, d2::kRank, tk_ids, hrows * d2::kTopK,
                    succ_f, d2::kRank);
  d2::q8::EmbedRows(s, pcb.type, pcb.w, d2::kRank, tk_ids, hrows * d2::kTopK,
                    pred_f, d2::kRank);
  d2::q8::EmbedRows(s, pcb.type, pcb.w, d2::kRank, d_anchor, ns, panc_f,
                    d2::kRank);
  d2::SelectBatch sb{};
  sb.count = 0;
  for (int gi = 0; gi < ns; ++gi) {
    if (req[gi].n == 0)
      continue;
    d2::SelectSeq& sq = sb.seq[sb.count++];
    const std::size_t o = static_cast<std::size_t>(off[gi]);
    sq.vals = tk_vals + o * d2::kTopK;
    sq.ids = tk_ids + o * d2::kTopK;
    sq.hid = hid + o * d2::kRank;
    sq.sf = succ_f + o * d2::kTopK * d2::kRank;
    sq.pf = pred_f + o * d2::kTopK * d2::kRank;
    sq.pa = panc_f + static_cast<std::size_t>(gi) * d2::kRank;
    sq.tokens = d_tok + row(gi);
    sq.conf = d_conf + row(gi);
    sq.n = req[gi].n;
    if (req[gi].coupled != nullptr) {
      sq.temperature = req[gi].coupled->temperature;
      sq.min_p = req[gi].coupled->min_p;
      std::memcpy(sq.u, req[gi].coupled->u, sizeof(float) * (B - 1));
    }
  }
  d2::Select(s, hp.softcap, sb);
  for (int gi = 0; gi < ns; ++gi) {
    const std::size_t n = static_cast<std::size_t>(req[gi].n);
    Check(hipMemcpyAsync(h_out + 2 * row(gi), d_tok + row(gi), n * 4,
                         hipMemcpyDeviceToHost, s),
          "drafts");
    Check(hipMemcpyAsync(h_out + 2 * row(gi) + B, d_conf + row(gi), n * 4,
                         hipMemcpyDeviceToHost, s),
          "confidence");
  }
  Check(hipStreamSynchronize(s), "propose sync");
  for (int gi = 0; gi < ns; ++gi) {
    Request& rq = req[gi];
    const float* tok = h_out + 2 * row(gi);
    const float* conf = tok + B;
    int done = rq.n;
    if (rq.more != nullptr)
      for (int i = 1; i < rq.n; ++i)
        if (!(*rq.more)(i, conf)) {
          done = i;
          break;
        }
    std::memcpy(rq.out, tok, static_cast<std::size_t>(done) * 4);
    if (rq.confidence != nullptr)
      std::memcpy(rq.confidence, conf, static_cast<std::size_t>(done) * 4);
    rq.done = done;
  }
}

/// The GGUF's shape and hyperparameters; Open picks the ShapeImpl of the
/// shape.
struct Header {
  std::uint32_t embd = 0, heads = 0, kv_heads = 0, ff = 0, block = 0;
  Hyper hp;
};

std::vector<std::uint32_t> Uint32Array(const GgufReader& r,
                                       std::string_view key) {
  const auto* m = r.FindMetadata(key);
  std::vector<std::uint32_t> out;
  if (m == nullptr)
    return out;
  if (const auto* a = std::get_if<std::vector<std::uint64_t>>(&m->value))
    for (const auto x : *a)
      out.push_back(static_cast<std::uint32_t>(x));
  else if (const auto* b = std::get_if<std::vector<std::int64_t>>(&m->value))
    for (const auto x : *b) {
      if (x < 0)
        throw std::runtime_error("negative DFlash2 " + std::string(key));
      out.push_back(static_cast<std::uint32_t>(x));
    }
  else
    throw std::runtime_error("invalid DFlash2 " + std::string(key));
  return out;
}

Header ReadHeader(const GgufReader& r, const Dflash2Drafter::Target& target) {
  if (r.GetMetadataString("general.architecture").value_or("") != "dflash")
    throw std::runtime_error("not a DFlash2 GGUF");
  if (r.FindTensor("selector_hidden.weight") == nullptr)
    throw std::runtime_error(
        "a DFlash or DSpark drafter; this drafter needs DFlash2 (selector "
        "tensors)");
  auto u32 = [&](const char* key) { return r.GetMetadataUint32(key); };
  auto need = [&](const char* key) {
    const auto v = u32(key);
    if (!v)
      throw std::runtime_error(std::string("missing ") + key);
    return *v;
  };
  Header h;
  h.embd = need("dflash.embedding_length");
  h.heads = need("dflash.attention.head_count");
  h.kv_heads = need("dflash.attention.head_count_kv");
  h.ff = need("dflash.feed_forward_length");
  h.block = need("dflash.block_size");
  // the topology every shape shares
  auto optional_is = [&](const char* key, std::uint32_t want) {
    const auto v = u32(key);
    return !v || *v == want;
  };
  if (need("dflash.block_count") != 5u ||
      need("dflash.conv_kernel_size") != 2u ||
      need("dflash.conv_group_size") != 16u ||
      need("dflash.selector_rank") != 256u ||
      need("dflash.selector_top_k") != 16u ||
      !optional_is("dflash.attention.key_length", 128u) ||
      !optional_is("dflash.attention.value_length", 128u) ||
      !optional_is("dflash.rope.dimension_count", 128u))
    throw std::runtime_error("unsupported DFlash2 hyperparameters");
  if (const auto f = r.GetMetadataString("dflash.target_feature");
      f && !f->empty() && *f != "stream_mean")
    throw std::runtime_error("unsupported DFlash2 target feature " +
                             std::string(*f));
  if (r.GetMetadataBool("dflash.attention.causal").value_or(false))
    throw std::runtime_error("a causal DFlash2 drafter is not supported");
  if (r.FindMetadata("dflash.rope.dimension_sections") != nullptr)
    throw std::runtime_error("M-RoPE DFlash2 drafters are not supported");
  if (r.GetMetadataString("dflash.selector_softcap_mode")
          .value_or("after_correction") != "after_correction")
    throw std::runtime_error("unsupported DFlash2 selector softcap mode");
  if (const auto w = u32("dflash.attention.sliding_window"); w && *w > 0) {
    // one window for every layer
    // (the GGUF reader keeps a bool array as integers)
    if (const auto* m =
            r.FindMetadata("dflash.attention.sliding_window_pattern")) {
      const auto* p = std::get_if<std::vector<std::uint64_t>>(&m->value);
      if (p == nullptr || p->size() != 5 ||
          std::find(p->begin(), p->end(), 0u) != p->end())
        throw std::runtime_error(
            "unsupported DFlash2 sliding window pattern (every layer or "
            "none)");
    }
    h.hp.window = *w;
  }
  h.hp.target_layers = Uint32Array(r, "dflash.target_layers");
  if (h.hp.target_layers.empty())
    throw std::runtime_error("missing dflash.target_layers");
  h.hp.theta = r.GetMetadataFloat32("dflash.rope.freq_base").value_or(1e4f);
  h.hp.eps = r.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon")
                 .value_or(1e-6f);
  // llama.cpp: the selector's logits carry the target's softcap, if any
  h.hp.softcap = r.GetMetadataFloat32("dflash.final_logit_softcapping")
                     .value_or(target.softcap);
  const auto mask = u32("tokenizer.ggml.mask_token_id");
  if (!mask)
    throw std::runtime_error("missing tokenizer.ggml.mask_token_id");
  if (*mask >= static_cast<std::uint32_t>(target.vocab))
    throw std::runtime_error("DFlash2 mask token outside the vocabulary");
  h.hp.mask_id = static_cast<int>(*mask);
  return h;
}

template<class S>
bool Matches(const Header& h) {
  return h.embd == S::E && h.heads == S::H && h.kv_heads == S::KVH &&
         h.ff == S::FF && h.block == S::B && h.hp.target_layers.size() == S::NF;
}

template<class S>
std::unique_ptr<Dflash2Drafter::Impl> Make(std::unique_ptr<GgufReader> r,
                                           const Header& h,
                                           const Dflash2Drafter::Target& t,
                                           ::gufo::hip::CountingSink* counter) {
  auto impl = std::make_unique<ShapeImpl<S>>();
  impl->hp = h.hp;
  impl->Load(std::move(r), t, counter);
  return impl;
}

}  // namespace

Dflash2Drafter::Dflash2Drafter(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
Dflash2Drafter::~Dflash2Drafter() = default;

std::unique_ptr<Dflash2Drafter> Dflash2Drafter::Open(
    const std::string& path, const Target& target, std::string* error,
    ::gufo::hip::CountingSink* counter) {
  try {
    std::string err;
    auto reader = GgufReader::OpenFile(path, &err);
    if (!reader)
      throw std::runtime_error(err);
    const Header h = ReadHeader(*reader, target);
    std::unique_ptr<Impl> impl;
    if (Matches<d2::Shape2304x8>(h))
      impl = Make<d2::Shape2304x8>(std::move(reader), h, target, counter);
    else if (Matches<d2::Shape2048x16>(h))
      impl = Make<d2::Shape2048x16>(std::move(reader), h, target, counter);
    else
      throw std::runtime_error(
          "unsupported DFlash2 shape (hidden " + std::to_string(h.embd) +
          ", heads " + std::to_string(h.heads) + "/" +
          std::to_string(h.kv_heads) + ", FF " + std::to_string(h.ff) +
          ", block " + std::to_string(h.block) + ", " +
          std::to_string(h.hp.target_layers.size()) + " target layers)");
    return std::unique_ptr<Dflash2Drafter>(new Dflash2Drafter(std::move(impl)));
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("DFlash2 draft ") + path + ": " + e.what();
    return nullptr;
  }
}

std::size_t Dflash2Drafter::weight_bytes() const {
  return impl_->weight_bytes;
}
int Dflash2Drafter::hidden() const {
  return impl_->Hidden();
}
int Dflash2Drafter::block() const {
  return impl_->Block();
}
int Dflash2Drafter::max_sessions() const {
  return impl_->MaxSessions();
}
std::size_t Dflash2Drafter::feature_floats() const {
  return impl_->FeatureFloats();
}
const std::vector<std::uint32_t>& Dflash2Drafter::target_layers() const {
  return impl_->hp.target_layers;
}
int Dflash2Drafter::kv_width() const {
  return impl_->KvWidth();
}
std::size_t Dflash2Drafter::window() const {
  return impl_->hp.window;
}

void Dflash2Drafter::Inject(hipStream_t s, State& st, const float* feats,
                            std::size_t pos0, int n) {
  const Rows r{.st = &st, .feats = feats, .pos0 = pos0, .n = n};
  impl_->Inject(s, std::span<const Rows>(&r, 1));
}
void Dflash2Drafter::InjectRows(hipStream_t s, std::span<const Rows> rows) {
  impl_->Inject(s, rows);
}
std::size_t Dflash2Drafter::PrefillScratchFloats(int rows) const {
  return impl_->PrefillScratchFloats(rows);
}
void Dflash2Drafter::SetPrefillScratch(float* scratch, int rows,
                                       PrefillGemm* gemm) {
  impl_->SetPrefillScratch(scratch, rows, gemm);
}
void Dflash2Drafter::InjectPrefill16(hipStream_t s, State& st,
                                     const _Float16* feats, std::size_t pos0,
                                     int n) {
  impl_->InjectPrefill16(s, st, feats, pos0, n);
}
int Dflash2Drafter::Propose(hipStream_t s, State& st, std::int32_t anchor,
                            std::size_t pos, int n, std::int32_t* out,
                            float* confidence, const More& more,
                            const Coupled* coupled) {
  Request r{.st = &st,
            .anchor = anchor,
            .pos = pos,
            .n = n,
            .out = out,
            .confidence = confidence,
            .more = more ? &more : nullptr,
            .coupled = coupled};
  impl_->ProposeBatch(s, std::span<Request>(&r, 1));
  return r.done;
}
void Dflash2Drafter::ProposeBatch(hipStream_t s, std::span<Request> requests) {
  impl_->ProposeBatch(s, requests);
}

void Dflash2Drafter::Admit(State& st, std::size_t pos0, std::size_t n) {
  if (pos0 > st.valid || pos0 < st.first)
    st.first = pos0;  // a gap: the context before pos0 is missing
  st.sink_valid = std::min(st.sink_valid, pos0);
  if (st.sink_valid == pos0)
    st.sink_valid = std::min(st.sink, pos0 + n);
}
std::size_t Dflash2Drafter::RingFirst(const State& st, int layer,
                                      std::size_t pos) {
  const std::size_t ring = st.cap[layer] - st.sink;
  return std::max(st.first, pos > ring ? pos - ring : std::size_t{0});
}
}  // namespace gufo::speculative
