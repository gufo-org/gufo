#include "src/models/qwen3_reranker/engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/experimental/device_error.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/safetensors.hpp>
#include <stdexcept>

#include "src/models/qwen3_reranker/hip/kernels.hpp"
#include "src/models/qwen3_reranker/q8.hpp"

namespace gufo::models::qwen3_reranker {
namespace {

// Round-to-nearest-even fp32 -> bf16 bits, for the load-time F32 norm
// conversion only (GEMM weights are never converted). Matches the device
// F2BfE rounding in hip/rr_gemm.hpp.
std::uint16_t F32ToBf16Bits(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffU) > 0x7f800000U)
    return static_cast<std::uint16_t>((u >> 16) | 0x40U);
  return static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}
// Row pitches (elements) of the bf16 GEMM operands: k + 64, which keeps
// consecutive rows off a 2 KB stride
// (docs/internal/models/qwen3-reranker-0.6b/FORWARD.md, "Layer order"). Weights
// are repacked with the pitch at load; activations are produced with it.
constexpr int kLdH = 1024 + 64;  // k = hidden (qkv, gate/up inputs)
constexpr int kLdQ =
    2048 + 64;  // k = heads * head_dim (O input, attention context)
constexpr int kLdI = 3072 + 64;  // k = intermediate (down input)

// A checked HIP failure throws gufo::hip::DeviceError, whose `lost` bit (from
// IsDeviceLoss) is what the runner below reports: a loss is kDeviceLost, so the
// host marks the service lost; every other HIP error is an ordinary kFailed.
#define QRR_HIP(expr)                                        \
  do {                                                       \
    const hipError_t e_ = (expr);                            \
    if (e_ != hipSuccess) {                                  \
      throw ::gufo::hip::DeviceError(                        \
          std::string(#expr) + ": " + hipGetErrorString(e_), \
          ::gufo::hip::IsDeviceLoss(e_));                    \
    }                                                        \
  } while (0)

template<typename T>
struct DevBuf {
  T* p{nullptr};
  std::size_t n{0};
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : p(o.p), n(o.n) {
    o.p = nullptr;
    o.n = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      Free();
      p = o.p;
      n = o.n;
      o.p = nullptr;
      o.n = 0;
    }
    return *this;
  }
  ~DevBuf() { Free(); }
  void Free() {
    if (p != nullptr)
      (void)hipFree(p);
    p = nullptr;
    n = 0;
  }
  void Alloc(std::size_t count) {
    if (count <= n)
      return;
    Free();
    QRR_HIP(hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)));
    n = count;
  }
};

}  // namespace

struct Engine::Impl {
  ModelConfig cfg;
  EngineOptions opts;
  hipStream_t stream{nullptr};

  struct LayerW {
    DevBuf<std::uint16_t> in_norm, post_norm, q_norm, k_norm, wqkv, wo, wgu,
        wdown;
    // Q8-packed GEMM weights (block_q8_0 rows, see q8.hpp), resident on
    // the device when the checkpoint is quantized. The bf16 buffers above
    // stay empty in that mode; nothing is ever expanded to bf16.
    DevBuf<std::uint8_t> q_wqkv, q_wo, q_wgu, q_wdown;
  };
  std::vector<LayerW> layers;
  DevBuf<std::uint16_t> embed, final_norm;
  DevBuf<std::uint8_t> q_embed;
  // Weight residency format. kBf16 is the official checkpoint (the legacy
  // path, unchanged). kQ8 keeps the seven linears per layer plus the token
  // embedding packed and decodes them in-kernel. The bf16 buffers above
  // stay empty in that mode; nothing is ever expanded to bf16.
  enum class WeightFormat { kBf16, kQ8 };
  WeightFormat wfmt_{WeightFormat::kBf16};
  // Startup log label, derived from the validated file types rather than a
  // literal: the GGUF load records the lowercase GGML type it actually
  // checked, so widening the accepted set cannot leave the line claiming
  // q8_0.
  std::string loaded_format_{"bf16"};
  bool embed_q8_{false};
  // Packed row widths in bytes for K = hidden / QWidth / intermediate.
  std::size_t rb_h_{0}, rb_qw_{0}, rb_i_{0};
  DevBuf<float> inv_freq;
  std::int32_t kYes{9693}, kNo{2152};

  // activations
  DevBuf<std::int32_t> d_ncnt, d_ids, d_pos, d_last, d_tilepos;
  DevBuf<float> resid, wide, obuf;
  // Attention plan tables: the full plan (every layer but a trimmed last one)
  // and the trimmed last layer's plan.
  DevBuf<std::uint32_t> d_tiles, d_tiles2;
  DevBuf<std::int32_t> d_qrs, d_qrs2, d_zeros, d_rso, d_rs, d_rso2, d_rs2;
  DevBuf<std::uint16_t> kf, vf,
      qf;  // key/value/query fragment-layout buffers (one layer)
  DevBuf<std::uint16_t> xn, xq, ctx, hbuf;
  DevBuf<float> d_lyes, d_lno, d_margin, d_hidden;

  std::map<std::string, double> profile;
  std::vector<float> hidden_rows;
  std::vector<std::pair<const char*, hipEvent_t>> marks;
  std::vector<hipEvent_t> event_pool;
  std::size_t device_bytes{0};

  hipEvent_t NewEvent() {
    hipEvent_t e;
    QRR_HIP(hipEventCreate(&e));
    event_pool.push_back(e);
    return e;
  }
  void Mark(const char* name) {
    if (!opts.profile)
      return;
    hipEvent_t e = NewEvent();
    QRR_HIP(hipEventRecord(e, stream));
    marks.emplace_back(name, e);
  }
  void FlushMarks() {
    if (!opts.profile || marks.empty()) {
      return;
    }
    QRR_HIP(hipEventSynchronize(marks.back().second));
    for (std::size_t i = 1; i < marks.size(); ++i) {
      float ms = 0;
      QRR_HIP(hipEventElapsedTime(&ms, marks[i - 1].second, marks[i].second));
      profile[marks[i].first] += ms;
    }
    marks.clear();
    for (auto e : event_pool)
      (void)hipEventDestroy(e);
    event_pool.clear();
  }

  ~Impl() {
    for (auto e : event_pool)
      (void)hipEventDestroy(e);
    if (stream)
      (void)hipStreamDestroy(stream);
  }

  std::size_t BoundaryOf(const std::vector<std::int32_t>& ids) const {
    const auto& mk = opts.boundary_marker;
    if (mk.empty() || ids.size() < mk.size())
      return 0;
    for (std::size_t i = 0; i + mk.size() <= ids.size(); ++i) {
      if (std::equal(mk.begin(), mk.end(),
                     ids.begin() + static_cast<std::ptrdiff_t>(i)))
        return i + mk.size();
    }
    return 0;
  }
  void LoadWeights(const std::string& dir);
  void LoadSafetensors(const std::string& path);
  void LoadGguf(const std::string& path);
  void Upload(DevBuf<std::uint16_t>& dst, std::size_t offset_elems,
              const char* src, std::size_t elems);
  // rows x cols matrix into dst at row `row0`, row pitch ld (elements).
  void UploadRows(DevBuf<std::uint16_t>& dst, std::size_t row0, std::size_t ld,
                  const char* src, std::size_t rows, std::size_t cols);
  // Packed Q8 rows into dst at row `row0`: `packed_width` bytes per source
  // row, `row_bytes` bytes per device row (equal here; kept separate so the
  // call mirrors UploadRows).
  void UploadRowsQ8(DevBuf<std::uint8_t>& dst, std::size_t row0,
                    std::size_t row_bytes, const char* src, std::size_t rows,
                    std::size_t packed_width);
  void Capacity(int tokens, int pairs, const k::AttnPlan& full,
                const k::AttnPlan& trim);
  Status Forward(const std::vector<const std::vector<std::int32_t>*>& batch,
                 const std::function<bool()>& cancelled, PairScore* out,
                 float* hidden, std::string* err, int shared);
};

void Engine::Impl::Upload(DevBuf<std::uint16_t>& dst, std::size_t offset_elems,
                          const char* src, std::size_t elems) {
  QRR_HIP(
      hipMemcpy(dst.p + offset_elems, src, elems * 2, hipMemcpyHostToDevice));
}

void Engine::Impl::UploadRows(DevBuf<std::uint16_t>& dst, std::size_t row0,
                              std::size_t ld, const char* src, std::size_t rows,
                              std::size_t cols) {
  QRR_HIP(hipMemcpy2D(dst.p + row0 * ld, ld * 2, src, cols * 2, cols * 2, rows,
                      hipMemcpyHostToDevice));
  QRR_HIP(hipDeviceSynchronize());  // the 2-D copy of pageable memory may
                                    // return before the host buffer is consumed
}

void Engine::Impl::UploadRowsQ8(DevBuf<std::uint8_t>& dst, std::size_t row0,
                                std::size_t row_bytes, const char* src,
                                std::size_t rows, std::size_t packed_width) {
  QRR_HIP(hipMemcpy2D(dst.p + row0 * row_bytes, row_bytes, src, packed_width,
                      packed_width, rows, hipMemcpyHostToDevice));
  QRR_HIP(hipDeviceSynchronize());  // the 2-D copy of pageable memory may
                                    // return before the host buffer is consumed
}

void Engine::Impl::LoadWeights(const std::string& dir) {
  // A directory holding both formats is a hard error: a stale repin or a
  // copied GGUF next to the checkpoint must not silently serve one side.
  // Name both files and state which to remove for each format, matching the
  // multiple-gguf ambiguity style.
  std::string mixed;
  if (MixedWeights(dir, &mixed)) {
    throw std::runtime_error(mixed);
  }
  const std::string st_path = dir + "/model.safetensors";
  if (std::filesystem::exists(st_path)) {
    LoadSafetensors(st_path);
    std::fprintf(stderr,
                 "qwen3-reranker-0.6b weights=%s path=%s device_bytes=%zu\n",
                 loaded_format_.c_str(), st_path.c_str(), device_bytes);
    return;
  }
  // No safetensors: the single .gguf file serves (any name, as the probe
  // accepts). Missing and multi-gguf cases keep the FindSingleGguf texts;
  // the missing case keeps the loader's historical wording naming both
  // expected files.
  std::string gguf_path;
  std::string gguf_err;
  if (!FindSingleGguf(dir, &gguf_path, &gguf_err)) {
    if (gguf_err.rfind("missing config.json", 0) == 0) {
      throw std::runtime_error("cannot open " + st_path + " (need " +
                               "model.safetensors or " + kQ8GgufFile + ")");
    }
    throw std::runtime_error(gguf_err);
  }
  LoadGguf(gguf_path);
  std::fprintf(stderr,
               "qwen3-reranker-0.6b weights=%s path=%s device_bytes=%zu\n",
               loaded_format_.c_str(), gguf_path.c_str(), device_bytes);
}

void Engine::Impl::LoadSafetensors(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  // The core reader checks the header (types, shapes, extents, tiling); the
  // tensor bytes are read from the file below.
  const std::uint64_t file_size = std::filesystem::file_size(path);
  std::array<std::byte, safetensors::kLengthBytes> prefix{};
  f.read(reinterpret_cast<char*>(prefix.data()),
         static_cast<std::streamsize>(prefix.size()));
  if (!f)
    throw std::runtime_error("cannot read " + path);
  const std::uint64_t hlen = safetensors::HeaderLength(prefix, file_size);
  std::vector<std::byte> header_bytes(static_cast<std::size_t>(hlen));
  f.read(reinterpret_cast<char*>(header_bytes.data()),
         static_cast<std::streamsize>(hlen));
  if (!f)
    throw std::runtime_error("cannot read the header of " + path);
  const safetensors::Header header =
      safetensors::ParseHeader(header_bytes, file_size);
  const std::uint64_t base = header.payload_offset;

  struct Info {
    std::uint64_t b{0}, e{0};
    std::vector<std::uint64_t> shape;
  };
  std::map<std::string, Info> tensors;
  for (const safetensors::Tensor& t : header.tensors) {
    if (t.dtype != safetensors::Dtype::kBF16)
      throw std::runtime_error("tensor " + t.name + " is not BF16");
    tensors[t.name] = Info{t.begin, t.end, t.shape};
  }
  // Every tensor above checked BF16, so the log label is the validated
  // format, not a literal that could drift from the check.
  loaded_format_ = "bf16";
  std::vector<char> staging;
  auto read = [&](const std::string& name,
                  const std::vector<std::uint64_t>& shape,
                  std::size_t* elems) -> const char* {
    auto it = tensors.find(name);
    if (it == tensors.end())
      throw std::runtime_error("missing tensor " + name);
    if (it->second.shape != shape)
      throw std::runtime_error("unexpected shape for " + name);
    const std::uint64_t n = it->second.e - it->second.b;
    staging.resize(n);
    f.seekg(static_cast<std::streamoff>(base + it->second.b));
    f.read(staging.data(), static_cast<std::streamsize>(n));
    if (!f)
      throw std::runtime_error("short read for " + name);
    *elems = n / 2;
    return staging.data();
  };
  auto put = [&](DevBuf<std::uint16_t>& dst, const std::string& name,
                 const std::vector<std::uint64_t>& shape) {
    std::size_t e = 0;
    const char* p = read(name, shape, &e);
    dst.Alloc(e);
    device_bytes += e * 2;
    Upload(dst, 0, p, e);
  };
  const std::uint64_t H = cfg.hidden, I = cfg.inter,
                      QW = static_cast<std::uint64_t>(cfg.heads) * cfg.head_dim,
                      KW = static_cast<std::uint64_t>(cfg.kv_heads) *
                           cfg.head_dim;
  put(embed, "model.embed_tokens.weight",
      {static_cast<std::uint64_t>(cfg.vocab), H});
  put(final_norm, "model.norm.weight", {H});
  layers.resize(static_cast<std::size_t>(cfg.layers));
  for (int l = 0; l < cfg.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    LayerW& w = layers[static_cast<std::size_t>(l)];
    put(w.in_norm, p + "input_layernorm.weight", {H});
    put(w.post_norm, p + "post_attention_layernorm.weight", {H});
    put(w.q_norm, p + "self_attn.q_norm.weight",
        {static_cast<std::uint64_t>(cfg.head_dim)});
    put(w.k_norm, p + "self_attn.k_norm.weight",
        {static_cast<std::uint64_t>(cfg.head_dim)});
    std::size_t e = 0;
    // Linear weights are repacked with row pitch k + 64 (same bytes per row,
    // padding never read).
    auto put_pitched = [&](DevBuf<std::uint16_t>& dst, const std::string& name,
                           std::uint64_t rows, std::uint64_t cols,
                           std::size_t ld) {
      const char* src = read(name, {rows, cols}, &e);
      dst.Alloc(rows * ld);
      QRR_HIP(hipMemset(dst.p, 0, rows * ld * 2));
      device_bytes += rows * ld * 2;
      UploadRows(dst, 0, ld, src, rows, cols);
    };
    put_pitched(w.wo, p + "self_attn.o_proj.weight", H, QW, kLdQ);
    put_pitched(w.wdown, p + "mlp.down_proj.weight", H, I, kLdI);
    // Fused projections: exact byte copies of the three (two) matrices,
    // stacked row-wise (row pitch k + 64).
    w.wqkv.Alloc((QW + 2 * KW) * kLdH);
    w.wgu.Alloc(2 * I * kLdH);
    QRR_HIP(hipMemset(w.wqkv.p, 0, (QW + 2 * KW) * kLdH * 2));
    QRR_HIP(hipMemset(w.wgu.p, 0, 2 * I * kLdH * 2));
    device_bytes += (QW + 2 * KW) * kLdH * 2 + 2 * I * kLdH * 2;
    const char* q = read(p + "self_attn.q_proj.weight", {QW, H}, &e);
    UploadRows(w.wqkv, 0, kLdH, q, QW, H);
    const char* kk = read(p + "self_attn.k_proj.weight", {KW, H}, &e);
    UploadRows(w.wqkv, QW, kLdH, kk, KW, H);
    const char* vv = read(p + "self_attn.v_proj.weight", {KW, H}, &e);
    UploadRows(w.wqkv, QW + KW, kLdH, vv, KW, H);
    const char* g = read(p + "mlp.gate_proj.weight", {I, H}, &e);
    UploadRows(w.wgu, 0, kLdH, g, I, H);
    const char* u = read(p + "mlp.up_proj.weight", {I, H}, &e);
    UploadRows(w.wgu, I, kLdH, u, I, H);
  }
  std::vector<float> inv(static_cast<std::size_t>(cfg.head_dim / 2));
  for (int i = 0; i < cfg.head_dim / 2; ++i) {
    inv[static_cast<std::size_t>(i)] = static_cast<float>(std::pow(
        cfg.rope_theta, -(2.0 * i) / static_cast<double>(cfg.head_dim)));
  }
  inv_freq.Alloc(inv.size());
  QRR_HIP(
      hipMemcpy(inv_freq.p, inv.data(), inv.size() * 4, hipMemcpyHostToDevice));
}

// Q8_0 GGUF weights (the pinned ggml-org artifact, see kQ8GgufFile): the
// same packed resident format as Q8 safetensors, read from the GGUF tensor
// index instead. GGUF names 2-D tensors [cols, rows] around row-major
// block_q8_0 rows, so the device bytes are the file bytes; the F32 norms
// are converted to BF16 at load (a load-time format step, not a weight
// expansion). `cls.output.weight` (the GGUF-only 2-row sentence-transformers
// head) is intentionally not served: the engine scores with the tied LM-head
// rows, as the official recipe does.
void Engine::Impl::LoadGguf(const std::string& path) {
  std::string read_err;
  auto reader = gufo::core::GgufReader::OpenFile(path, &read_err);
  if (reader == nullptr)
    throw std::runtime_error("cannot open " + path + ": " + read_err);
  const auto arch = reader->GetMetadataString("general.architecture");
  if (!arch || *arch != "qwen3")
    throw std::runtime_error(path + " is not a qwen3 GGUF");
  auto q8_bytes = [&](const std::string& name, std::uint64_t rows,
                      std::uint64_t cols) -> const std::uint8_t* {
    const gufo::core::GgufTensorInfo* t = reader->FindTensor(name);
    if (t == nullptr)
      throw std::runtime_error("missing tensor " + name);
    std::string why;
    if (!CheckGgufQ8Linear(*reader, name, rows, cols, &why))
      throw std::runtime_error(why);
    // The log label is the type the check just accepted, not a literal: a
    // wider accepted set flows through here without leaving the line stale.
    if (loaded_format_.empty())
      loaded_format_ = GgmlTypeLabel(t->type);
    return static_cast<const std::uint8_t*>(t->data);
  };
  auto put_norm_f32 = [&](DevBuf<std::uint16_t>& dst, const std::string& name,
                          std::uint64_t elems) {
    const gufo::core::GgufTensorInfo* t = reader->FindTensor(name);
    if (t == nullptr)
      throw std::runtime_error("missing tensor " + name);
    if (t->type != gufo::core::GgmlType::kF32 ||
        t->dimensions != std::vector<std::uint64_t>{elems} ||
        t->size_bytes != elems * 4)
      throw std::runtime_error("tensor " + name + " is not F32 [elems]");
    const float* src = static_cast<const float*>(t->data);
    std::vector<std::uint16_t> bf16(static_cast<std::size_t>(elems));
    for (std::uint64_t i = 0; i < elems; ++i)
      bf16[static_cast<std::size_t>(i)] = F32ToBf16Bits(src[i]);
    dst.Alloc(bf16.size());
    device_bytes += bf16.size() * 2;
    QRR_HIP(
        hipMemcpy(dst.p, bf16.data(), bf16.size() * 2, hipMemcpyHostToDevice));
  };
  auto put_q8_gguf = [&](DevBuf<std::uint8_t>& dst, const std::string& name,
                         std::uint64_t rows, std::uint64_t cols) {
    const std::uint8_t* p = q8_bytes(name, rows, cols);
    const std::size_t n = rows * q8::PackedRowBytes(cols);
    dst.Alloc(n);
    device_bytes += n;
    QRR_HIP(hipMemcpy(dst.p, p, n, hipMemcpyHostToDevice));
  };
  const std::uint64_t H = cfg.hidden, I = cfg.inter,
                      QW = static_cast<std::uint64_t>(cfg.heads) * cfg.head_dim,
                      KW = static_cast<std::uint64_t>(cfg.kv_heads) *
                           cfg.head_dim;
  wfmt_ = WeightFormat::kQ8;
  loaded_format_.clear();  // q8_bytes records the checked GGML type below
  rb_h_ = q8::PackedRowBytes(H);
  rb_qw_ = q8::PackedRowBytes(QW);
  rb_i_ = q8::PackedRowBytes(I);
  put_q8_gguf(q_embed, "token_embd.weight",
              static_cast<std::uint64_t>(cfg.vocab), H);
  embed_q8_ = true;
  put_norm_f32(final_norm, "output_norm.weight", H);
  layers.resize(static_cast<std::size_t>(cfg.layers));
  for (int l = 0; l < cfg.layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    LayerW& w = layers[static_cast<std::size_t>(l)];
    put_norm_f32(w.in_norm, p + "attn_norm.weight", H);
    put_norm_f32(w.post_norm, p + "ffn_norm.weight", H);
    put_norm_f32(w.q_norm, p + "attn_q_norm.weight",
                 static_cast<std::uint64_t>(cfg.head_dim));
    put_norm_f32(w.k_norm, p + "attn_k_norm.weight",
                 static_cast<std::uint64_t>(cfg.head_dim));
    put_q8_gguf(w.q_wo, p + "attn_output.weight", H, QW);
    put_q8_gguf(w.q_wdown, p + "ffn_down.weight", H, I);
    w.q_wqkv.Alloc((QW + 2 * KW) * rb_h_);
    w.q_wgu.Alloc(2 * I * rb_h_);
    device_bytes += (QW + 2 * KW) * rb_h_ + 2 * I * rb_h_;
    UploadRowsQ8(
        w.q_wqkv, 0, rb_h_,
        reinterpret_cast<const char*>(q8_bytes(p + "attn_q.weight", QW, H)), QW,
        rb_h_);
    UploadRowsQ8(
        w.q_wqkv, QW, rb_h_,
        reinterpret_cast<const char*>(q8_bytes(p + "attn_k.weight", KW, H)), KW,
        rb_h_);
    UploadRowsQ8(
        w.q_wqkv, QW + KW, rb_h_,
        reinterpret_cast<const char*>(q8_bytes(p + "attn_v.weight", KW, H)), KW,
        rb_h_);
    UploadRowsQ8(
        w.q_wgu, 0, rb_h_,
        reinterpret_cast<const char*>(q8_bytes(p + "ffn_gate.weight", I, H)), I,
        rb_h_);
    UploadRowsQ8(
        w.q_wgu, I, rb_h_,
        reinterpret_cast<const char*>(q8_bytes(p + "ffn_up.weight", I, H)), I,
        rb_h_);
  }
  std::vector<float> inv(static_cast<std::size_t>(cfg.head_dim / 2));
  for (int i = 0; i < cfg.head_dim / 2; ++i) {
    inv[static_cast<std::size_t>(i)] = static_cast<float>(std::pow(
        cfg.rope_theta, -(2.0 * i) / static_cast<double>(cfg.head_dim)));
  }
  inv_freq.Alloc(inv.size());
  QRR_HIP(
      hipMemcpy(inv_freq.p, inv.data(), inv.size() * 4, hipMemcpyHostToDevice));
}

void Engine::Impl::Capacity(int T, int P, const k::AttnPlan& full,
                            const k::AttnPlan& trim) {
  const std::size_t t = static_cast<std::size_t>(T),
                    p = static_cast<std::size_t>(P);
  auto grow = [&](auto& buf, std::size_t n) {
    const std::size_t before = buf.n;
    buf.Alloc(n);
    device_bytes += (buf.n - before) * sizeof(*buf.p);
  };
  const std::size_t nkt = std::max(full.nkt, trim.nkt),
                    ntiles = std::max(full.ntiles, trim.ntiles);
  grow(d_ncnt, t / 256 + 2);
  grow(d_ids, t);
  grow(d_pos, t);
  grow(d_last, p);
  grow(d_tilepos, p);
  grow(resid, t * k::kLdR);
  grow(wide, t * 2048);
  grow(obuf, t * 1024);
  grow(d_zeros, p + 1);
  grow(d_qrs2, trim.q_row_slot.size());
  grow(d_tiles, full.tiles.size());
  grow(d_tiles2, trim.tiles.size());
  grow(d_qrs, full.q_row_slot.size());
  grow(d_rso, full.row_slot_off.size());
  grow(d_rs, full.row_slots.size());
  grow(d_rso2, trim.row_slot_off.size());
  grow(d_rs2, trim.row_slots.size());
  grow(kf, nkt * 8 * 8 * 256);
  grow(vf, nkt * 8 * 8 * 256);
  grow(qf, ntiles * 16 * 8 * 256);
  grow(xn, t * kLdH);
  grow(xq, p * kLdH);
  grow(ctx, t * kLdQ);
  grow(hbuf, t * kLdI);
  grow(d_lyes, p);
  grow(d_lno, p);
  grow(d_margin, p);
  grow(d_hidden, p * 1024);
}

Status Engine::Impl::Forward(
    const std::vector<const std::vector<std::int32_t>*>& batch,
    const std::function<bool()>& cancelled, PairScore* out, float* hidden,
    std::string* err, int shared) {
  const int P = static_cast<int>(batch.size());
  // Packed layout: [shared prefix rows (once)] [pair 0 rest] [pair 1 rest] ...
  int T = shared;
  for (const auto* s : batch)
    T += static_cast<int>(s->size()) - shared;

  std::vector<std::int32_t> ids(static_cast<std::size_t>(T)),
      pos(static_cast<std::size_t>(T)), last(static_cast<std::size_t>(P));
  std::vector<int> pair_off(static_cast<std::size_t>(P)),
      pair_n(static_cast<std::size_t>(P));
  int off = 0;
  if (shared > 0) {
    const auto& s = *batch[0];
    for (int i = 0; i < shared; ++i) {
      ids[static_cast<std::size_t>(i)] = s[static_cast<std::size_t>(i)];
      pos[static_cast<std::size_t>(i)] = i;
    }
    off = shared;
  }
  for (int p = 0; p < P; ++p) {
    const auto& s = *batch[static_cast<std::size_t>(p)];
    const int n = static_cast<int>(s.size()) - shared;
    for (int i = 0; i < n; ++i) {
      const std::size_t row = static_cast<std::size_t>(off + i);
      ids[row] = s[static_cast<std::size_t>(shared + i)];
      pos[row] = shared + i;
    }
    pair_off[static_cast<std::size_t>(p)] = off;
    pair_n[static_cast<std::size_t>(p)] = n;
    last[static_cast<std::size_t>(p)] = off + n - 1;
    off += n;
  }
  // Attention plans (kernels.hpp). Full plan: every packed row is a query; a
  // shared prefix is its own sequence and its K/V rows also feed the head of
  // each pair slot range. Trim plan (last layer only): one query per pair (the
  // last token), keys = prefix rows + the pair own rows. Canonical tiling: a
  // pair with boundary B (prefix of B tokens) is two sequences, positions [0,
  // B) and [B, n), in the packed layout of the shared mode too (prefix rows
  // then are the pair's own rows instead of the shared ones), so the tile table
  // of a prefix row is the same with or without sharing.
  std::vector<int> bnd(static_cast<std::size_t>(P), 0);
  if (shared == 0) {
    for (int p = 0; p < P; ++p) {
      const std::size_t b = BoundaryOf(*batch[static_cast<std::size_t>(p)]);
      if (b > 0 &&
          static_cast<int>(b) <
              static_cast<int>(batch[static_cast<std::size_t>(p)]->size()))
        bnd[static_cast<std::size_t>(p)] = static_cast<int>(b);
    }
  }
  std::vector<k::SeqSpec> specs;
  if (shared > 0)
    specs.push_back({0, shared, 0, 0, 0, 0});
  for (int p = 0; p < P; ++p) {
    const std::size_t sp = static_cast<std::size_t>(p);
    const int b = bnd[sp];
    if (b > 0) {
      specs.push_back({pair_off[sp], b, 0, 0, pair_off[sp], 0});
      specs.push_back({pair_off[sp] + b, pair_n[sp] - b, b, b, pair_off[sp] + b,
                       pair_off[sp]});
    } else {
      specs.push_back(
          {pair_off[sp], pair_n[sp], shared, shared, pair_off[sp], 0});
    }
  }
  const k::AttnPlan full = k::BuildAttnPlan(specs, T);
  k::AttnPlan trim;
  std::vector<std::int32_t> tilepos(static_cast<std::size_t>(P));
  if (opts.last_layer_trim) {
    std::vector<k::SeqSpec> ts;
    for (int p = 0; p < P; ++p) {
      const std::size_t sp = static_cast<std::size_t>(p);
      if (bnd[sp] > 0)
        ts.push_back({p, 1, pair_n[sp] - 1, bnd[sp], pair_off[sp] + bnd[sp],
                      pair_off[sp]});
      else
        ts.push_back({p, 1, shared + pair_n[sp] - 1, shared, pair_off[sp], 0});
      tilepos[sp] = shared + pair_n[sp] - 1;
    }
    trim = k::BuildAttnPlan(ts, T);
  }
  Capacity(T, P, full, trim);
  auto up = [&](auto& dev, const auto& host) {
    if (!host.empty()) {
      QRR_HIP(hipMemcpyAsync(dev.p, host.data(), host.size() * sizeof(host[0]),
                             hipMemcpyHostToDevice, stream));
    }
  };
  up(d_tiles, full.tiles);
  up(d_qrs, full.q_row_slot);
  up(d_rso, full.row_slot_off);
  up(d_rs, full.row_slots);
  up(d_tiles2, trim.tiles);
  up(d_qrs2, trim.q_row_slot);
  QRR_HIP(hipMemsetAsync(d_zeros.p, 0, static_cast<std::size_t>(P + 1) * 4,
                         stream));
  QRR_HIP(hipMemsetAsync(d_ncnt.p, 0, static_cast<std::size_t>(T / 256 + 2) * 4,
                         stream));
  up(d_rso2, trim.row_slot_off);
  up(d_rs2, trim.row_slots);
  up(d_ids, ids);
  up(d_pos, pos);
  up(d_last, last);
  up(d_tilepos, tilepos);
  // Fragment buffers are zeroed once per batch: pad slots are never written and
  // V pad slots must be zero.
  const std::size_t kvn = static_cast<std::size_t>(full.nkt) * 8 * 8 * 256 * 2;
  QRR_HIP(hipMemsetAsync(kf.p, 0, kvn, stream));
  QRR_HIP(hipMemsetAsync(vf.p, 0, kvn, stream));
  QRR_HIP(hipMemsetAsync(
      qf.p, 0, static_cast<std::size_t>(full.ntiles) * 16 * 8 * 256 * 2,
      stream));

  Mark("start");
  if (embed_q8_)
    k::EmbedGatherQ8(resid.p, q_embed.p, rb_h_, d_ids.p, T, stream);
  else
    k::EmbedGather(resid.p, embed.p, d_ids.p, T, stream);
  Mark("embed");
  bool in_norm_done = false;  // the previous layer's down GEMM already wrote
                              // this layer's input norm
  const float* delta =
      nullptr;  // pending residual add: only the trimmed last layer (per pair)
  for (int l = 0; l < cfg.layers; ++l) {
    if (cancelled) {
      QRR_HIP(hipStreamSynchronize(stream));
      if (cancelled()) {
        FlushMarks();
        return Status::kCancelled;
      }
    }
    LayerW& w = layers[static_cast<std::size_t>(l)];
    const bool is_trim = opts.last_layer_trim && l == cfg.layers - 1;
    if (!in_norm_done)
      k::AddNorm(resid.p, nullptr, nullptr, w.in_norm.p, xn.p, kLdH, T, cfg.eps,
                 stream);
    in_norm_done = false;
    Mark("norm");
    if (!is_trim) {
      if (wfmt_ == WeightFormat::kQ8)
        k::GemmQkvPrepQ8(w.q_wqkv.p, xn.p, T, rb_h_, kLdH, d_pos.p, w.q_norm.p,
                         w.k_norm.p, inv_freq.p, cfg.eps, d_rso.p, d_rs.p, kf.p,
                         vf.p, full.nkt, qf.p, d_qrs.p, stream);
      else
        k::GemmQkvPrep(w.wqkv.p, xn.p, T, kLdH, kLdH, d_pos.p, w.q_norm.p,
                       w.k_norm.p, inv_freq.p, cfg.eps, d_rso.p, d_rs.p, kf.p,
                       vf.p, full.nkt, qf.p, d_qrs.p, stream);
      Mark("gemm_qkv");
      k::AttentionPacked(nullptr, qf.p, kf.p, vf.p, ctx.p, d_tiles.p,
                         full.ntiles, full.nkt, kLdQ, stream);
      Mark("attention");
      // resid += O projection, then the post-attention norm of the finished
      // rows into xn
      if (wfmt_ == WeightFormat::kQ8)
        k::GemmResidNormQ8(w.q_wo.p, ctx.p, resid.p, T, 1024, 2048, rb_qw_,
                           kLdQ, k::kLdR, d_ncnt.p, w.post_norm.p, xn.p, kLdH,
                           cfg.eps, stream);
      else
        k::GemmResidNorm(w.wo.p, ctx.p, resid.p, T, 1024, 2048, kLdQ, kLdQ,
                         k::kLdR, d_ncnt.p, w.post_norm.p, xn.p, kLdH, cfg.eps,
                         stream);
      Mark("gemm_o");
      if (wfmt_ == WeightFormat::kQ8)
        k::GemmGateUpSiluQ8(w.q_wgu.p, xn.p, hbuf.p, T, 3072, 1024, rb_h_, kLdH,
                            kLdI, stream);  // silu(gate) * up, bf16
      else
        k::GemmGateUpSilu(w.wgu.p, xn.p, hbuf.p, T, 3072, 1024, kLdH, kLdH,
                          kLdI, stream);  // silu(gate) * up, bf16
      Mark("gemm_gate_up");
      if (l + 1 < cfg.layers) {  // resid += down projection, then the next
                                 // layer's input norm into xn
        if (wfmt_ == WeightFormat::kQ8)
          k::GemmResidNormQ8(w.q_wdown.p, hbuf.p, resid.p, T, 1024, 3072, rb_i_,
                             kLdI, k::kLdR, d_ncnt.p,
                             layers[static_cast<std::size_t>(l) + 1].in_norm.p,
                             xn.p, kLdH, cfg.eps, stream);
        else
          k::GemmResidNorm(w.wdown.p, hbuf.p, resid.p, T, 1024, 3072, kLdI,
                           kLdI, k::kLdR, d_ncnt.p,
                           layers[static_cast<std::size_t>(l) + 1].in_norm.p,
                           xn.p, kLdH, cfg.eps, stream);
        in_norm_done = true;
      } else {
        if (wfmt_ == WeightFormat::kQ8)
          k::GemmResidQ8(w.q_wdown.p, hbuf.p, resid.p, T, 1024, 3072, rb_i_,
                         kLdI, k::kLdR,
                         stream);  // resid += down projection
        else
          k::GemmResid(w.wdown.p, hbuf.p, resid.p, T, 1024, 3072, kLdI, kLdI,
                       k::kLdR, stream);  // resid += down projection
      }
      Mark("gemm_down");
    } else {
      // Last layer: K and V for every token, everything else for each pair last
      // row only.
      if (wfmt_ == WeightFormat::kQ8)
        k::GemmQ8(w.q_wqkv.p + static_cast<std::size_t>(2048) * rb_h_, xn.p,
                  wide.p, T, 2048, 1024, rb_h_, kLdH, 2048, stream);
      else
        k::Gemm(w.wqkv.p + static_cast<std::size_t>(2048) * kLdH, xn.p, wide.p,
                T, 2048, 1024, kLdH, kLdH, 2048, stream);
      Mark("gemm_qkv");
      QRR_HIP(hipMemsetAsync(
          kf.p, 0, static_cast<std::size_t>(trim.nkt) * 8 * 8 * 256 * 2,
          stream));
      QRR_HIP(hipMemsetAsync(
          vf.p, 0, static_cast<std::size_t>(trim.nkt) * 8 * 8 * 256 * 2,
          stream));
      QRR_HIP(hipMemsetAsync(
          qf.p, 0, static_cast<std::size_t>(trim.ntiles) * 16 * 8 * 256 * 2,
          stream));
      k::KvPrepFrag(wide.p, 2048, d_pos.p, w.k_norm.p, inv_freq.p, d_rso2.p,
                    d_rs2.p, kf.p, vf.p, trim.nkt, T, cfg.eps, stream);
      Mark("qkv_prep");
      k::GatherRowsBf16(xn.p, d_last.p, xq.p, kLdH, kLdH, P, stream);
      // Q of the P last rows through the same fused epilogue as the other
      // layers (rows own no K/V slots here), so the Q bits are those of an
      // untrimmed layer.
      if (wfmt_ == WeightFormat::kQ8)
        k::GemmQkvPrepQ8(w.q_wqkv.p, xq.p, P, rb_h_, kLdH, d_tilepos.p,
                         w.q_norm.p, w.k_norm.p, inv_freq.p, cfg.eps, d_zeros.p,
                         d_rs2.p, kf.p, vf.p, trim.nkt, qf.p, d_qrs2.p, stream);
      else
        k::GemmQkvPrep(w.wqkv.p, xq.p, P, kLdH, kLdH, d_tilepos.p, w.q_norm.p,
                       w.k_norm.p, inv_freq.p, cfg.eps, d_zeros.p, d_rs2.p,
                       kf.p, vf.p, trim.nkt, qf.p, d_qrs2.p, stream);
      Mark("gemm_qkv");
      k::AttentionPacked(nullptr, qf.p, kf.p, vf.p, ctx.p, d_tiles2.p,
                         trim.ntiles, trim.nkt, kLdQ, stream);
      Mark("attention");
      if (wfmt_ == WeightFormat::kQ8)
        k::GemmQ8(w.q_wo.p, ctx.p, obuf.p, P, 1024, 2048, rb_qw_, kLdQ, 1024,
                  stream);
      else
        k::Gemm(w.wo.p, ctx.p, obuf.p, P, 1024, 2048, kLdQ, kLdQ, 1024, stream);
      Mark("gemm_o");
      k::AddNorm(resid.p, d_last.p, obuf.p, w.post_norm.p, xn.p, kLdH, P,
                 cfg.eps, stream);
      Mark("norm");
      if (wfmt_ == WeightFormat::kQ8)
        k::GemmGateUpSiluQ8(w.q_wgu.p, xn.p, hbuf.p, P, 3072, 1024, rb_h_, kLdH,
                            kLdI, stream);
      else
        k::GemmGateUpSilu(w.wgu.p, xn.p, hbuf.p, P, 3072, 1024, kLdH, kLdH,
                          kLdI, stream);
      Mark("gemm_gate_up");
      if (wfmt_ == WeightFormat::kQ8)
        k::GemmQ8(w.q_wdown.p, hbuf.p, obuf.p, P, 1024, 3072, rb_i_, kLdI, 1024,
                  stream);
      else
        k::Gemm(w.wdown.p, hbuf.p, obuf.p, P, 1024, 3072, kLdI, kLdI, 1024,
                stream);
      Mark("gemm_down");
      delta = obuf.p;  // indexed by pair
    }
    QRR_HIP(hipGetLastError());  // a failed kernel launch of this layer (the
                                 // kernels are launched asynchronously);
                                 // read and cleared, so the next request on
                                 // this thread does not inherit it
  }
  // Only the trimmed last layer leaves a pending per-pair residual delta for
  // the head; every other layer has already added its projections to resid.
  if (embed_q8_)
    k::HeadQ8(resid.p, d_last.p, delta, final_norm.p, q_embed.p, rb_h_, kYes,
              kNo, d_lyes.p, d_lno.p, d_margin.p,
              hidden != nullptr ? d_hidden.p : nullptr, P, cfg.eps, stream);
  else
    k::Head(resid.p, d_last.p, delta, final_norm.p,
            embed.p + static_cast<std::size_t>(kYes) * 1024,
            embed.p + static_cast<std::size_t>(kNo) * 1024, d_lyes.p, d_lno.p,
            d_margin.p, hidden != nullptr ? d_hidden.p : nullptr, P, cfg.eps,
            stream);
  Mark("head");
  std::vector<float> ly(static_cast<std::size_t>(P)),
      ln(static_cast<std::size_t>(P)), mg(static_cast<std::size_t>(P));
  QRR_HIP(hipMemcpyAsync(ly.data(), d_lyes.p, ly.size() * 4,
                         hipMemcpyDeviceToHost, stream));
  QRR_HIP(hipMemcpyAsync(ln.data(), d_lno.p, ln.size() * 4,
                         hipMemcpyDeviceToHost, stream));
  QRR_HIP(hipMemcpyAsync(mg.data(), d_margin.p, mg.size() * 4,
                         hipMemcpyDeviceToHost, stream));
  if (hidden != nullptr) {
    QRR_HIP(hipMemcpyAsync(hidden, d_hidden.p,
                           static_cast<std::size_t>(P) * 1024 * 4,
                           hipMemcpyDeviceToHost, stream));
  }
  QRR_HIP(hipStreamSynchronize(stream));
  QRR_HIP(hipGetLastError());  // after the micro-batch: any launch or execution
                               // error that surfaced during the run
  FlushMarks();
  (void)err;
  for (int p = 0; p < P; ++p) {
    out[p].l_yes = ly[static_cast<std::size_t>(p)];
    out[p].l_no = ln[static_cast<std::size_t>(p)];
    out[p].margin = mg[static_cast<std::size_t>(p)];
  }
  return Status::kOk;
}

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::Create(const std::string& model_dir,
                                       const EngineOptions& opts,
                                       std::string* err) {
  try {
    auto impl = std::make_unique<Impl>();
    impl->opts = opts;
    if (!ReadModelConfig(model_dir, &impl->cfg, err))
      return nullptr;
    std::string why;
    if (!SupportedShape(impl->cfg, &why)) {
      if (err)
        *err = why;
      return nullptr;
    }
    QRR_HIP(hipStreamCreate(&impl->stream));
    impl->LoadWeights(model_dir);
    QRR_HIP(hipStreamSynchronize(impl->stream));
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
  } catch (const std::exception& e) {
    if (err)
      *err = e.what();
    return nullptr;
  }
}

Status Engine::Score(const std::vector<std::vector<std::int32_t>>& seqs,
                     const std::function<bool()>& cancelled,
                     std::vector<PairScore>* out, std::string* err,
                     std::size_t shared_prefix) {
  Impl& m = *impl_;
  try {
    out->assign(seqs.size(), PairScore{});
    m.hidden_rows.clear();
    if (m.opts.dump_hidden)
      m.hidden_rows.resize(seqs.size() * 1024);
    for (std::size_t i = 0; i < seqs.size(); ++i) {
      if (seqs[i].empty()) {
        if (err)
          *err = "empty sequence at index " + std::to_string(i);
        return Status::kInvalid;
      }
      for (const std::int32_t id : seqs[i]) {
        if (id < 0 || id >= m.cfg.vocab) {
          if (err)
            *err = "token id out of range in sequence " + std::to_string(i);
          return Status::kInvalid;
        }
      }
    }
    if (shared_prefix > 0) {
      for (std::size_t q = 0; q < seqs.size(); ++q) {
        if (seqs[q].size() <= shared_prefix ||
            !std::equal(
                seqs[0].begin(),
                seqs[0].begin() + static_cast<std::ptrdiff_t>(shared_prefix),
                seqs[q].begin())) {
          if (err)
            *err = "sequence " + std::to_string(q) +
                   " does not start with the declared shared prefix";
          return Status::kInvalid;
        }
        if (m.BoundaryOf(seqs[q]) != shared_prefix) {
          if (err)
            *err = "sequence " + std::to_string(q) +
                   ": the shared prefix is not this pair's canonical boundary";
          return Status::kInvalid;
        }
      }
    }
    // Key slots a sequence of the attention plan owns: 32-aligned, holding
    // its prefix keys and its own (BuildAttnPlan).
    const auto aligned = [](std::size_t n) { return (n + 31) / 32 * 32; };
    // A pair's slots: with a shared prefix, one sequence over the prefix and
    // its own rows; without, its canonical boundary splits it in two, and the
    // second half also holds the keys before the boundary.
    const auto pair_slots = [&](const std::vector<std::int32_t>& s) {
      if (shared_prefix > 0)
        return aligned(s.size());
      const std::size_t b = m.BoundaryOf(s);
      return b > 0 && b < s.size() ? aligned(b) + aligned(s.size())
                                   : aligned(s.size());
    };
    std::size_t i = 0;
    while (i < seqs.size()) {
      std::vector<const std::vector<std::int32_t>*> batch;
      std::size_t j = i;
      std::size_t tokens = shared_prefix;
      std::size_t slots = aligned(shared_prefix);
      while (j < seqs.size() &&
             (batch.empty() ||
              (tokens + seqs[j].size() - shared_prefix <=
                   static_cast<std::size_t>(m.opts.max_batch_tokens) &&
               slots + pair_slots(seqs[j]) <=
                   static_cast<std::size_t>(m.opts.max_kv_slots)))) {
        batch.push_back(&seqs[j]);
        tokens += seqs[j].size() - shared_prefix;
        slots += pair_slots(seqs[j]);
        ++j;
      }
      const Status st = m.Forward(
          batch, cancelled, out->data() + i,
          m.opts.dump_hidden ? m.hidden_rows.data() + i * 1024 : nullptr, err,
          static_cast<int>(shared_prefix));
      if (st != Status::kOk)
        return st;
      i = j;
    }
    return Status::kOk;
  } catch (const gufo::hip::DeviceError& e) {
    if (err)
      *err = e.what();
    return e.lost ? Status::kDeviceLost : Status::kFailed;
  } catch (const std::exception& e) {
    if (err)
      *err = e.what();
    return Status::kFailed;
  }
}

std::size_t Engine::Boundary(const std::vector<std::int32_t>& ids) const {
  return impl_->BoundaryOf(ids);
}

const ModelConfig& Engine::config() const {
  return impl_->cfg;
}
const std::map<std::string, double>& Engine::Profile() const {
  return impl_->profile;
}
void Engine::ResetProfile() {
  impl_->profile.clear();
}
const std::vector<float>& Engine::HiddenRows() const {
  return impl_->hidden_rows;
}
std::size_t Engine::DeviceBytes() const {
  return impl_->device_bytes;
}

}  // namespace gufo::models::qwen3_reranker
