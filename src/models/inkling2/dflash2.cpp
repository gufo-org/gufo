#include "src/models/inkling2/dflash2.hpp"

#include <algorithm>
#include <cstring>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <initializer_list>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/models/inkling2/hip/dflash2.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/kernels.hpp"
#include "src/models/inkling2/hip/q8_ops.hpp"

namespace gufo::models::inkling2 {
namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 dflash2: ") + what + ": " +
                             hipGetErrorString(e));
}

using core::GgmlType;
using core::GgufReader;
using core::GgufTensorInfo;

namespace kk = hip;
namespace fs = fast;
using Mat = Drafter::D2::Mat;

constexpr int kE = d2::kEmbd;
constexpr int B = d2::kBlock;
constexpr int S = Drafter::kMaxSessions;

struct Loader {
  Drafter::D2& d;
  std::size_t total = 0;

  template<class T>
  T* Alloc(std::size_t n) {
    void* p = nullptr;
    Check(hipMalloc(&p, n * sizeof(T)), "scratch");
    d.allocs.push_back(p);
    return static_cast<T*>(p);
  }
  const GgufTensorInfo& Need(std::string_view name, GgmlType type,
                             std::uint64_t elements) const {
    const GgufTensorInfo* t = d.reader->FindTensor(name);
    if (t == nullptr)
      throw std::runtime_error("missing tensor " + std::string(name));
    if (t->type != type || t->ElementCount() != elements)
      throw std::runtime_error("unexpected tensor " + std::string(name));
    return *t;
  }
  const void* Upload(const GgufTensorInfo& t) {
    void* p = Alloc<char>(t.size_bytes);
    std::string error;
    if (!d.upload)
      d.upload = ::gufo::hip::WeightUpload::Create(d.reader->GetMappedRegions(),
                                                   &error);
    if (!d.upload || !d.upload->CopyMapped(t.data, t.size_bytes, p, &error))
      throw std::runtime_error("weight upload: " + error);
    total += t.size_bytes;
    return p;
  }
  const float* F32(std::string_view n, std::uint64_t e) {
    return static_cast<const float*>(Upload(Need(n, GgmlType::kF32, e)));
  }
  /// Q8_0 (convert_dflash2.py) or the Q4_K_M recipe's Q4_K / Q6_K
  /// (llama-quantize of the BF16 GGUF).
  Mat W(std::string_view name, std::uint64_t rows, std::uint64_t cols) {
    const GgufTensorInfo* t = d.reader->FindTensor(name);
    if (t == nullptr)
      throw std::runtime_error("missing tensor " + std::string(name));
    if ((t->type != GgmlType::kQ8_0 && t->type != GgmlType::kQ4_K &&
         t->type != GgmlType::kQ6_K) ||
        t->ElementCount() != rows * cols)
      throw std::runtime_error("unexpected tensor " + std::string(name) +
                               " (Q8_0, Q4_K or Q6_K)");
    return {Upload(*t), static_cast<int>(t->type)};
  }
};

/// y[i] = W[i] x for `n` (<= 12) matrices of one input (rows of `k` F16
/// values): int8 WMMA launches per weight type (Q8_0: up to three matrices
/// each; Q4_K, Q6_K: all), the input quantized once per format family.
/// `ready`: the producer of x already wrote its K-quant int8 copy (Kq).
void Gemv(hipStream_t s, Drafter::D2& D, int n, const Mat* w, const int* m,
          int k, const _Float16* x16, float* const* y, int rows,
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
      int c = 0;
      for (; i0 < n && c < cap; ++i0)
        if (w[i0].type == static_cast<int>(type)) {
          p[c] = w[i0].w;
          mm[c] = m[i0];
          yy[c++] = y[i0];
        }
      if (c == 0)
        break;
      if (type == GgmlType::kQ8_0) {
        if (!q8)
          q8::QuantQ8(s, x16, rows, k, D.qa8, D.qs8);
        q8 = true;
        q8::Gemv8NQ(s, c, p, mm, k, yy, rows, D.qa8, D.qs8);
      } else {
        d2::GemvK(s, static_cast<int>(type), c, p, mm, k, x16, yy, rows, D.qa,
                  D.qs, D.xs, D.xs16, kquant);
        kquant = true;
      }
    }
  }
}
void Gemv(hipStream_t s, Drafter::D2& D, const Mat& w, int m, int k,
          const _Float16* x16, float* y, int rows, bool ready = false) {
  Gemv(s, D, 1, &w, &m, k, x16, &y, rows, ready);
}

/// Whether the matrices all take K-quant activations (their producer can
/// write the int8 copy).
bool AllK(std::initializer_list<const Mat*> w) {
  for (const Mat* x : w)
    if (x->type == static_cast<int>(GgmlType::kQ8_0))
      return false;
  return true;
}
d2::KqOut Kq(Drafter::D2& D, bool on) {
  if (!on)
    return {};
  return {.qa = D.qa, .qs = D.qs, .xs = D.xs};
}

}  // namespace

Drafter::D2::~D2() {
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

bool Drafter::OpenDflash2(const std::string& path, const Target& target,
                          std::string* error) {
  try {
    auto dp = std::make_unique<D2>();
    D2& D = *dp;
    std::string err;
    D.reader = GgufReader::OpenFile(path, &err);
    if (!D.reader)
      throw std::runtime_error(err);
    const GgufReader& r = *D.reader;
    if (r.GetMetadataString("general.architecture").value_or("") != "dflash")
      throw std::runtime_error("not a DFlash2 GGUF");
    if (r.FindTensor("selector_hidden.weight") == nullptr &&
        r.GetMetadataUint32("dflash.block_count") == 3u)
      throw std::runtime_error(
          "a DSpark drafter; Inkling 2 Mini drafts with DFlash2 "
          "(Inkling-2-Mini-DFlash2-Q4_K_M.gguf) only");
    auto u32 = [&](const char* k) { return r.GetMetadataUint32(k); };
    if (u32("dflash.block_count") != 5u ||
        u32("dflash.embedding_length") != 2304u ||
        u32("dflash.feed_forward_length") != 6912u ||
        u32("dflash.attention.head_count") != 32u ||
        u32("dflash.attention.head_count_kv") != 8u ||
        u32("dflash.block_size") != 8u ||
        u32("dflash.conv_kernel_size") != 2u ||
        u32("dflash.conv_group_size") != 16u ||
        u32("dflash.selector_rank") != 256u ||
        u32("dflash.selector_top_k") != 16u ||
        u32("dflash.attention.sliding_window") != 2048u)
      throw std::runtime_error("unsupported DFlash2 hyperparameters");
    if (r.GetMetadataString("dflash.selector_softcap_mode")
            .value_or("after_correction") != "after_correction")
      throw std::runtime_error("unsupported DFlash2 selector softcap mode");
    {
      const auto* m = r.FindMetadata("dflash.target_layers");
      const auto* v =
          m ? std::get_if<std::vector<std::uint64_t>>(&m->value) : nullptr;
      const auto* vi =
          m ? std::get_if<std::vector<std::int64_t>>(&m->value) : nullptr;
      std::vector<std::int64_t> ids;
      if (v)
        ids.assign(v->begin(), v->end());
      else if (vi)
        ids = *vi;
      // the inputs of visits 5, 23 and 41 and the final norm (the features
      // the engine captures)
      if (ids != std::vector<std::int64_t>{5, 23, 41, 48})
        throw std::runtime_error("unsupported DFlash2 target layers");
    }
    D.theta = r.GetMetadataFloat32("dflash.rope.freq_base").value_or(1e4f);
    D.eps = r.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon")
                .value_or(1e-6f);
    D.softcap =
        r.GetMetadataFloat32("dflash.final_logit_softcapping").value_or(30.f);
    D.mask_id = static_cast<int>(
        r.GetMetadataUint32("tokenizer.ggml.mask_token_id").value_or(200056u));
    if (D.mask_id < 0 || D.mask_id >= target.vocab)
      throw std::runtime_error("DFlash2 mask token outside the vocabulary");
    D.target = target;
    D.head_rows = (target.vocab + 15) / 16 * 16;
    {
      const auto* emb = r.FindTensor("selector_predecessor.weight");
      if (emb == nullptr || emb->ElementCount() % 256 != 0 ||
          emb->ElementCount() / 256 < static_cast<std::uint64_t>(D.head_rows))
        throw std::runtime_error("unexpected DFlash2 selector codebooks");
    }
    Loader L{D};
    const std::uint64_t V =
        r.FindTensor("selector_predecessor.weight")->ElementCount() / 256;
    D.fc = L.W("fc.weight", 2304, 9216);
    D.enc_norm = L.F32("enc.output_norm.weight", kE);
    D.out_norm = L.F32("output_norm.weight", kE);
    D.sel_hidden = L.W("selector_hidden.weight", 256, 2304);
    D.pcb = L.W("selector_predecessor.weight", V, 256);
    D.scb = L.W("selector_successor.weight", V, 256);
    for (int l = 0; l < 5; ++l) {
      const std::string b = "blk." + std::to_string(l) + ".";
      auto& Y = D.layer[l];
      Y.attn_norm = L.F32(b + "attn_norm.weight", kE);
      Y.ffn_norm = L.F32(b + "ffn_norm.weight", kE);
      Y.q_norm = L.F32(b + "attn_q_norm.weight", 128);
      Y.k_norm = L.F32(b + "attn_k_norm.weight", 128);
      Y.wq = L.W(b + "attn_q.weight", 4096, 2304);
      Y.wk = L.W(b + "attn_k.weight", 1024, 2304);
      Y.wv = L.W(b + "attn_v.weight", 1024, 2304);
      Y.wo = L.W(b + "attn_output.weight", 2304, 4096);
      Y.wg = L.W(b + "ffn_gate.weight", 6912, 2304);
      Y.wu = L.W(b + "ffn_up.weight", 6912, 2304);
      Y.wd = L.W(b + "ffn_down.weight", 2304, 6912);
      Y.aconv_base = L.F32(b + "attn_conv_base", 4ull * kE);
      Y.fconv_base = L.F32(b + "ffn_conv_base", 4ull * kE);
      Y.aconv = L.W(b + "attn_conv_proj.weight", d2::kConvCoef, 2304);
      Y.fconv = L.W(b + "ffn_conv_proj.weight", d2::kConvCoef, 2304);
    }
    if (D.upload) {
      std::string upload_error;
      const bool uploaded = D.upload->Finish(&upload_error);
      D.upload.reset();
      if (!uploaded)
        throw std::runtime_error("weight upload: " + upload_error);
    }
    weight_bytes_ = L.total;
    constexpr std::size_t R = static_cast<std::size_t>(S) * B;
    D.x = L.Alloc<float>(R * kE);
    D.h = L.Alloc<float>(R * kE);
    D.y = L.Alloc<float>(R * kE);
    D.h16 = L.Alloc<_Float16>(R * kE);
    D.hc16 = L.Alloc<_Float16>(R * kE);
    D.a16 = L.Alloc<_Float16>(R * d2::kFf);
    D.q = L.Alloc<float>(R * d2::kQ);
    D.o16 = L.Alloc<_Float16>(R * d2::kQ);
    D.succ_f = L.Alloc<float>(R * d2::kTopK * d2::kRank);
    D.pred_f = L.Alloc<float>(R * d2::kTopK * d2::kRank);
    D.panc_f = L.Alloc<float>(static_cast<std::size_t>(S) * d2::kRank);
    D.k = L.Alloc<float>(R * d2::kKV);
    D.v = L.Alloc<float>(R * d2::kKV);
    D.g = L.Alloc<float>(R * d2::kFf);
    D.u = L.Alloc<float>(R * d2::kFf);
    D.coef = L.Alloc<float>(R * d2::kConvCoef);
    D.hid = L.Alloc<float>(R * d2::kRank);
    D.logits = L.Alloc<float>(R * static_cast<std::size_t>(D.head_rows));
    D.head2 = L.Alloc<char>(static_cast<std::size_t>(D.head_rows) *
                            (2304 / 256) * 84);
    d2::Q8ToQ2K(nullptr, target.output, D.head_rows, kE, D.head2);
    D.cand_v = L.Alloc<float>(R * d2::kShortlist);
    D.cand_x = L.Alloc<float>(R * d2::kShortlist);
    D.cand_i = L.Alloc<int>(R * d2::kShortlist);
    D.wsa = L.Alloc<float>(static_cast<std::size_t>(d2::kHeads) *
                           d2::kAttnSplits * B * (128 + 2));
    D.tk_ws =
        L.Alloc<float>(d2::TopKWorkspace(static_cast<int>(R), D.head_rows));
    D.tk_vals = L.Alloc<float>(R * d2::kTopK);
    D.tk_ids = L.Alloc<int>(R * d2::kTopK);
    D.mask = L.Alloc<float>(kE);
    D.d_anchor = L.Alloc<int>(S);
    D.d_pos = L.Alloc<int>(S);
    D.d_tok = L.Alloc<int>(S * B);
    D.d_conf = L.Alloc<float>(S * B);
    // Gemv8 quantization scratch for 64 rows of up to 9216 inputs
    D.qa = L.Alloc<char>(static_cast<std::size_t>(64) * 9216);
    D.qa8 = L.Alloc<char>(static_cast<std::size_t>(64) * 9216);
    D.qs8 = L.Alloc<float>(static_cast<std::size_t>(64) * (9216 / 32));
    D.qs = L.Alloc<float>(static_cast<std::size_t>(64) * (9216 / 32));
    D.xs = L.Alloc<float>(static_cast<std::size_t>(64) * (9216 / 32));
    D.xs16 = L.Alloc<float>(static_cast<std::size_t>(64) * (9216 / 16));
    D.f16 = L.Alloc<_Float16>(static_cast<std::size_t>(D2::kInjectRows) * 9216);
    D.c16 = L.Alloc<_Float16>(static_cast<std::size_t>(D2::kInjectRows) * kE);
    D.c = L.Alloc<float>(static_cast<std::size_t>(D2::kInjectRows) * kE);
    D.kraw =
        L.Alloc<float>(static_cast<std::size_t>(5) * D2::kInjectRows * 1024);
    D.vraw =
        L.Alloc<float>(static_cast<std::size_t>(5) * D2::kInjectRows * 1024);
    Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_in), 2 * S * sizeof(int)),
          "pinned");
    Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_out),
                        2 * S * B * sizeof(float)),
          "pinned");
    // The mask row: the target's normed embedding of the mask token.
    Check(hipMemcpy(D.d_anchor, &D.mask_id, sizeof(int), hipMemcpyHostToDevice),
          "mask");
    q8::Embed(nullptr, target.token_embd, target.token_embd_norm, D.d_anchor,
              D.y, D.layer[0].attn_norm, D.x, D.h, D.h16, D.eps);
    Check(hipMemcpy(D.mask, D.x, kE * sizeof(float), hipMemcpyDeviceToDevice),
          "mask");
    Check(hipDeviceSynchronize(), "mask");
    for (const auto& region : D.reader->GetMappedRegions())
      ::gufo::platform::ReleaseMappedPages(region.data, region.size);
    d2_ = std::move(dp);
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("DFlash2 draft ") + path + ": " + e.what();
    return false;
  }
  return true;
}

void Drafter::D2Inject(hipStream_t s, std::span<const Rows> rows) {
  D2& D = *d2_;
  Mat w[10];
  int mm[10];
  float* y[10];
  const std::size_t kv = static_cast<std::size_t>(D2::kInjectRows) * 1024;
  for (int l = 0; l < 5; ++l) {
    w[2 * l] = D.layer[l].wk;
    w[2 * l + 1] = D.layer[l].wv;
    mm[2 * l] = mm[2 * l + 1] = 1024;
    y[2 * l] = D.kraw + l * kv;
    y[2 * l + 1] = D.vraw + l * kv;
  }
  // the features and the encoded rows straight into the K-quant GEMVs' int8
  // inputs when every matrix takes them
  bool kq_kv = true;
  for (const Mat& x : w)
    kq_kv = kq_kv && AllK({&x});
  const bool kq_fc = AllK({&D.fc});
  const int chunk = D2::kInjectRows;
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
        d2::QuantF32(s, p.f, p.n, d2::kFeat, Kq(D, true), off);
      else
        q8::ToHalf(s, p.f, static_cast<std::size_t>(p.n) * kFeatureFloats,
                   D.f16 + static_cast<std::size_t>(off) * kFeatureFloats);
      off += p.n;
    }
    Gemv(s, D, D.fc, kE, d2::kFeat, D.f16, D.c, m, kq_fc);
    d2::RmsNorm(s, D.c, D.enc_norm, nullptr, D.c16, m, D.eps, Kq(D, kq_kv));
    // every layer's K and V of the same encoded rows, quantized once
    Gemv(s, D, 10, w, mm, kE, D.c16, y, m, kq_kv);
    off = 0;
    for (const Piece& p : ps) {
      State& st = *p.st;
      d2::KvStore5Args ka{};
      for (int l = 0; l < 5; ++l) {
        ka.k[l] = D.kraw + l * kv + static_cast<std::size_t>(off) * 1024;
        ka.v[l] = D.vraw + l * kv + static_cast<std::size_t>(off) * 1024;
        ka.knorm[l] = D.layer[l].k_norm;
        ka.kc[l] = static_cast<_Float16*>(st.k[l]);
        ka.vc[l] = static_cast<_Float16*>(st.v[l]);
        ka.cap[l] = static_cast<int>(st.cap[l]);
      }
      ka.ld = 1024;
      ka.pos0 = static_cast<int>(p.pos0);
      ka.n = p.n;
      ka.theta = D.theta;
      ka.eps = D.eps;
      d2::KvStore5(s, ka);
      off += p.n;
    }
  };
  Piece buf[kMaxSessions];
  int nbuf = 0, mbuf = 0;
  auto flush = [&] {
    if (nbuf > 0)
      pass(std::span<const Piece>(buf, nbuf), mbuf);
    nbuf = mbuf = 0;
  };
  for (const Rows& r : rows) {
    if (r.n <= 0)
      continue;
    State& st = *r.st;
    if (r.pos0 > st.valid || r.pos0 < st.first)
      st.first = r.pos0;  // a gap: the context before pos0 is missing
    for (int done = 0; done < r.n;) {
      if (mbuf == chunk || nbuf == kMaxSessions)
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

std::size_t Drafter::PrefillScratchFloats(int rows) {
  const std::size_t r =
      static_cast<std::size_t>(std::min(rows, D2::kPrefillChunk));
  // c (F32), c16 (F16), one layer's K and V (F32), two work-item lists
  return r * kE + r * kE / 2 + 2 * r * 1024 + 2 * (1 + 3 * (r / 64 + 1));
}

void Drafter::SetPrefillScratch(float* p, int rows) {
  D2& D = *d2_;
  rows = std::min(rows, D2::kPrefillChunk);
  const std::size_t r = static_cast<std::size_t>(rows);
  D.pf_rows = rows;
  D.pf_c = p;
  D.pf_c16 = reinterpret_cast<_Float16*>(p + r * kE);
  D.pf_k = p + r * kE + r * kE / 2;
  D.pf_v = D.pf_k + r * 1024;
  D.pf_items = reinterpret_cast<int*>(D.pf_v + r * 1024);
}

void Drafter::InjectPrefill16(hipStream_t s, State& st, const _Float16* feats,
                              std::size_t pos0, int n) {
  D2& D = *d2_;
  if (n <= 0)
    return;
  if (D.pf_rows < 1)
    throw std::runtime_error("inkling2 dflash2: no prefill injection scratch");
  if (pos0 > st.valid || pos0 < st.first)
    st.first = pos0;  // a gap: the context before pos0 is missing
  for (int done = 0; done < n; done += D.pf_rows) {
    const int m = std::min(n - done, D.pf_rows);
    // 128-row items (64 for a Q8_0 fc: GemmDense's 128-row kernel takes
    // K 2304 and 3072)
    const int slots = D.pf_rows / 64 + 1;
    const fs::GemmItems items = fs::DenseItemsOf(s, m, 128, D.pf_items, slots);
    const fs::GemmItems fc_items =
        D.fc.type == static_cast<int>(GgmlType::kQ8_0)
            ? fs::DenseItemsOf(s, m, 64, D.pf_items + 1 + 3 * slots, slots)
            : items;
    fs::GemmDenseK(s, D.fc.type, D.fc.w, kE, d2::kFeat,
                   feats + static_cast<std::size_t>(done) * kFeatureFloats,
                   D.pf_c, fc_items);
    d2::RmsNorm(s, D.pf_c, D.enc_norm, nullptr, D.pf_c16, m, D.eps);
    for (int l = 0; l < 5; ++l) {
      const auto& Y = D.layer[l];
      fs::GemmDenseK(s, Y.wk.type, Y.wk.w, 1024, kE, D.pf_c16, D.pf_k, items);
      fs::GemmDenseK(s, Y.wv.type, Y.wv.w, 1024, kE, D.pf_c16, D.pf_v, items);
      d2::KvStore5Args ka{};
      ka.k[0] = D.pf_k;
      ka.v[0] = D.pf_v;
      ka.knorm[0] = Y.k_norm;
      ka.kc[0] = static_cast<_Float16*>(st.k[l]);
      ka.vc[0] = static_cast<_Float16*>(st.v[l]);
      ka.cap[0] = static_cast<int>(st.cap[l]);
      ka.ld = 1024;
      ka.pos0 = static_cast<int>(pos0 + static_cast<std::size_t>(done));
      ka.n = m;
      ka.theta = D.theta;
      ka.eps = D.eps;
      ka.layers = 1;
      d2::KvStore5(s, ka);
    }
  }
  st.valid = pos0 + static_cast<std::size_t>(n);
  st.f_pos = st.valid - 1;
}

void Drafter::D2ProposeBatch(hipStream_t s, std::span<Request> req) {
  D2& D = *d2_;
  const int ns = static_cast<int>(req.size());
  if (ns < 1 || ns > kMaxSessions)
    throw std::runtime_error("inkling2 dflash2: bad proposal batch");
  int nmax = 0;
  for (int g = 0; g < ns; ++g) {
    req[g].n = std::clamp(req[g].n, 0, kMaxDraft);
    req[g].done = 0;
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
  // F16 copies only for consumers without the int8 copy (Q8_0 matrices)
  auto f16 = [](bool kq, _Float16* p) { return kq ? nullptr : p; };
  const bool kq_ac0 = AllK({&D.layer[0].aconv});
  d2::Embed(s, D.target.token_embd, D.target.token_embd_norm, D.d_anchor,
            D.mask, D.layer[0].attn_norm, D.x, D.h, f16(kq_ac0, D.h16), ns,
            D.eps, Kq(D, kq_ac0));
  // Each producer writes the int8 copy its K-quant consumers read (Kq).
  for (int l = 0; l < 5; ++l) {
    const auto& Y = D.layer[l];
    const bool kq_ac = AllK({&Y.aconv});
    const bool kq_qkv = AllK({&Y.wq, &Y.wk, &Y.wv}), kq_o = AllK({&Y.wo}),
               kq_fc = AllK({&Y.fconv}), kq_gu = AllK({&Y.wg, &Y.wu}),
               kq_d = AllK({&Y.wd});
    // attention, wrapped in the attention convolution (the previous layer's
    // norm wrote this one's int8 input)
    Gemv(s, D, Y.aconv, d2::kConvCoef, kE, D.h16, D.coef, rows, kq_ac);
    d2::DynConv(s, D.h, D.coef, Y.aconv_base, 0, nullptr, f16(kq_qkv, D.a16),
                rows, Kq(D, kq_qkv));
    {
      const Mat w[3] = {Y.wq, Y.wk, Y.wv};
      const int m[3] = {d2::kQ, d2::kKV, d2::kKV};
      float* y[3] = {D.q, D.k, D.v};
      Gemv(s, D, 3, w, m, kE, D.a16, y, rows, kq_qkv);
    }
    for (int g = 0; g < ns; ++g) {
      const State& st = *req[g].st;
      float* q = D.q + row(g) * d2::kQ;
      float* k = D.k + row(g) * d2::kKV;
      float* v = D.v + row(g) * d2::kKV;
      d2::QkNormRope(s, q, k, Y.q_norm, Y.k_norm, D.d_pos + g, D.theta, D.eps);
      d2::AttnArgs aa{};
      aa.q = q;
      aa.k = k;
      aa.v = v;
      aa.kc = static_cast<const _Float16*>(st.k[l]);
      aa.vc = static_cast<const _Float16*>(st.v[l]);
      aa.cap = static_cast<int>(st.cap[l]);
      aa.pos = D.d_pos + g;
      // block row 0 sees keys within 2047 positions (the checkpoint's
      // q - k < 2048); later rows reach as far
      aa.window = static_cast<int>(kWindow) - 1;
      aa.first = static_cast<int>(st.first);
      aa.ws = D.wsa;
      aa.out16 = kq_o ? nullptr : D.o16 + row(g) * d2::kQ;
      if (kq_o)  // the wo input's int8 copy (session g's rows)
        aa.kq = Kq(D, true);
      const int pos_i = static_cast<int>(req[g].pos);
      const int lo = std::max(aa.first, std::max(0, pos_i - aa.window));
      const int nkeys = std::max(0, pos_i - lo) + B;
      aa.nsplits = d2::AttnSplits(nkeys);
      aa.row0 = static_cast<int>(row(g));
      d2::Attn(s, aa);
    }
    Gemv(s, D, Y.wo, kE, d2::kQ, D.o16, D.y, rows, kq_o);
    d2::ConvAddNorm(s, D.y, D.coef, Y.aconv_base, D.x, Y.ffn_norm, D.h,
                    f16(kq_fc, D.h16), rows, D.eps, Kq(D, kq_fc));
    // MLP, wrapped in the MLP convolution
    Gemv(s, D, Y.fconv, d2::kConvCoef, kE, D.h16, D.coef, rows, kq_fc);
    d2::DynConv(s, D.h, D.coef, Y.fconv_base, 0, nullptr, f16(kq_gu, D.a16),
                rows, Kq(D, kq_gu));
    {
      const Mat w[2] = {Y.wg, Y.wu};
      const int m[2] = {d2::kFf, d2::kFf};
      float* y[2] = {D.g, D.u};
      Gemv(s, D, 2, w, m, kE, D.a16, y, rows, kq_gu);
    }
    d2::Swiglu(s, D.g, D.u, f16(kq_d, D.a16), rows * d2::kFf, Kq(D, kq_d));
    Gemv(s, D, Y.wd, kE, d2::kFf, D.a16, D.y, rows, kq_d);
    // the next layer's attention convolution reads the norm's int8 copy (the
    // head compacts its rows and quantizes them itself)
    const bool kq_next = l < 4 && AllK({&D.layer[l + 1].aconv});
    d2::ConvAddNorm(s, D.y, D.coef, Y.fconv_base, D.x,
                    l < 4 ? D.layer[l + 1].attn_norm : D.out_norm, D.h,
                    f16(kq_next, D.h16), rows, D.eps, Kq(D, kq_next));
  }
  // The head and the selector read only the rows proposals come from:
  // proposal j of session g comes from block row j + 1, so session g needs
  // rows 1..n_g of its block (compacted, session after session; one session's
  // rows are already contiguous). Up to kShortlistRows rows: a shortlist from
  // the Q2_K copy, its exact Q8_0 logits, the best 16. More rows make the
  // 2-bit GEMV compute bound (64 rows: 4.2 ms against 2.7 for the Q8_0 head),
  // so they take the Q8_0 head's top 16 directly.
  int off[S] = {};
  int hrows = 0;
  for (int g = 0; g < ns; ++g) {
    off[g] = hrows;
    hrows += req[g].n;
  }
  const _Float16* hh = D.h16 + kE;  // one session: rows 1..n of its block
  if (ns > 1) {
    for (int g = 0; g < ns; ++g)
      if (req[g].n > 0)
        Check(hipMemcpyAsync(D.hc16 + static_cast<std::size_t>(off[g]) * kE,
                             D.h16 + (row(g) + 1) * kE,
                             static_cast<std::size_t>(req[g].n) * kE * 2,
                             hipMemcpyDeviceToDevice, s),
              "head rows");
    hh = D.hc16;
  }
  if (hrows <= D2::kShortlistRows) {
    const void* w = D.head2;
    float* y = D.logits;
    d2::GemvK(s, static_cast<int>(GgmlType::kQ2_K), 1, &w, &D.head_rows, kE, hh,
              &y, hrows, D.qa, D.qs, D.xs, D.xs16);
    d2::TopK(s, D.logits, D.head_rows, D.target.vocab, hrows, D.tk_ws, D.cand_v,
             D.cand_i, d2::kShortlist);
    d2::Rescore(s, D.target.output, hh, D.cand_i, hrows, D.cand_x);
    d2::Top16OfList(s, D.cand_x, D.cand_i, hrows, D.tk_vals, D.tk_ids);
  } else {
    q8::Gemv8(s, D.target.output, D.head_rows, kE, hh, D.logits, hrows, D.qa,
              D.qs);
    d2::TopK(s, D.logits, D.head_rows, D.target.vocab, hrows, D.tk_ws,
             D.tk_vals, D.tk_ids);
  }
  // the selector's K-quant GEMV reads the Q2_K head's int8 copy of the rows
  // (the Q8_0 head path quantizes them in its own format)
  Gemv(s, D, D.sel_hidden, d2::kRank, kE, hh, D.hid, hrows,
       hrows <= D2::kShortlistRows && AllK({&D.sel_hidden}));
  // the codebook rows the walk reads, dequantized: every candidate's
  // successor and predecessor rows and the anchors' predecessor rows
  kk::EmbedRows(s, D.scb.type, D.scb.w, d2::kRank, D.tk_ids, hrows * d2::kTopK,
                D.succ_f, d2::kRank);
  kk::EmbedRows(s, D.pcb.type, D.pcb.w, d2::kRank, D.tk_ids, hrows * d2::kTopK,
                D.pred_f, d2::kRank);
  kk::EmbedRows(s, D.pcb.type, D.pcb.w, d2::kRank, D.d_anchor, ns, D.panc_f,
                d2::kRank);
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
    q.tokens = D.d_tok + row(g);
    q.conf = D.d_conf + row(g);
    q.n = req[g].n;
    if (req[g].coupled != nullptr) {
      q.temperature = req[g].coupled->temperature;
      q.min_p = req[g].coupled->min_p;
      std::memcpy(q.u, req[g].coupled->u, sizeof q.u);
    }
  }
  d2::Select(s, D.softcap, sb);
  for (int g = 0; g < ns; ++g) {
    const std::size_t n = static_cast<std::size_t>(req[g].n);
    Check(hipMemcpyAsync(D.h_out + 2 * row(g), D.d_tok + row(g), n * 4,
                         hipMemcpyDeviceToHost, s),
          "drafts");
    Check(hipMemcpyAsync(D.h_out + 2 * row(g) + B, D.d_conf + row(g), n * 4,
                         hipMemcpyDeviceToHost, s),
          "confidence");
  }
  Check(hipStreamSynchronize(s), "propose sync");
  for (int g = 0; g < ns; ++g) {
    Request& rq = req[g];
    const float* tok = D.h_out + 2 * row(g);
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

std::unique_ptr<Drafter> Drafter::Open(const std::string& path,
                                       const Target& target,
                                       std::string* error) {
  std::unique_ptr<Drafter> d(new Drafter());
  if (!d->OpenDflash2(path, target, error))
    return nullptr;
  return d;
}

Drafter::~Drafter() = default;

void Drafter::Inject(hipStream_t s, State& st, const float* feats,
                     std::size_t pos0, int n) {
  const Rows r{.st = &st, .feats = feats, .pos0 = pos0, .n = n};
  D2Inject(s, std::span<const Rows>(&r, 1));
}

void Drafter::InjectRows(hipStream_t s, std::span<const Rows> rows) {
  D2Inject(s, rows);
}

int Drafter::Propose(hipStream_t s, State& st, std::int32_t anchor,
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
  ProposeBatch(s, std::span<Request>(&r, 1));
  return r.done;
}

void Drafter::ProposeBatch(hipStream_t s, std::span<Request> req) {
  D2ProposeBatch(s, req);
}

}  // namespace gufo::models::inkling2
