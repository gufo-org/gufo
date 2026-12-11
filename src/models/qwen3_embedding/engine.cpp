#include "src/models/qwen3_embedding/engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/safetensors.hpp>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "src/models/qwen3_embedding/hip/kernels.hpp"
#include "src/models/qwen3_embedding/q8.hpp"

namespace gufo::models::qwen3_embedding {
namespace {

// Row pitches (elements) of the bf16 GEMM operands: k + 64, which keeps
// consecutive rows off a 2 KB stride
// (docs/internal/models/qwen3-reranker-0.6b/FORWARD.md, "Layer order"). Weights
// are repacked with the pitch at load; activations are produced with it.
constexpr int kLdH = 1024 + 64;  // k = hidden (qkv, gate/up inputs)
constexpr int kLdQ =
    2048 + 64;  // k = heads * head_dim (O input, attention context)
constexpr int kLdI = 3072 + 64;  // k = intermediate (down input)

// HIP errors that leave the device or its context unusable (sticky faults,
// device gone). The runner reports them as kDeviceLost so the host marks the
// service lost; every other HIP error is an ordinary kFailed.
bool IsDeviceLoss(hipError_t e) {
  switch (e) {
    case hipErrorNoDevice:
    case hipErrorDeinitialized:
    case hipErrorECCNotCorrectable:
    case hipErrorIllegalAddress:
    case hipErrorLaunchFailure:
    case hipErrorLaunchTimeOut:
    case hipErrorAssert:
    case hipErrorContextIsDestroyed:
      return true;
    default:
      return false;
  }
}

struct DeviceError : std::runtime_error {
  DeviceError(const std::string& what, bool lost_device)
      : std::runtime_error(what), lost(lost_device) {}
  bool lost;
};

#define QEM_HIP(expr)                                                      \
  do {                                                                     \
    const hipError_t e_ = (expr);                                          \
    if (e_ != hipSuccess) {                                                \
      throw DeviceError(std::string(#expr) + ": " + hipGetErrorString(e_), \
                        IsDeviceLoss(e_));                                 \
    }                                                                      \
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
    QEM_HIP(hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)));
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
    // Q8-packed GEMM weights (block_q8_0 rows, see src/q8.hpp), resident on
    // the device when the checkpoint is quantized. The bf16 buffers above
    // stay empty in that mode; nothing is ever expanded to bf16.
    DevBuf<std::uint8_t> q_wqkv, q_wo, q_wgu, q_wdown;
  };
  std::vector<LayerW> layers;
  DevBuf<std::uint16_t> embed, final_norm;
  DevBuf<std::uint8_t> q_embed;
  // Weight residency format. kBf16 is the official checkpoint (the legacy
  // path, unchanged). kQ8 keeps the seven linears per layer packed and
  // decodes them in-kernel. The embedding table is flagged independently:
  // a Q8-linear checkpoint may still carry a bf16 embedding.
  enum class WeightFormat { kBf16, kQ8 };
  WeightFormat wfmt_{WeightFormat::kBf16};
  bool embed_q8_{false};
  // Packed row widths in bytes for K = hidden / QWidth / intermediate.
  std::size_t rb_h_{0}, rb_qw_{0}, rb_i_{0};
  DevBuf<float> inv_freq;
  // Head rows reused for the final-norm dump path: the Head kernel writes the
  // fp32 normed hidden row and two head dots; the embedding keeps the hidden
  // row and ignores the dots. Rows 9693/2152 exist in this vocabulary.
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
  std::vector<std::pair<const char*, hipEvent_t>> marks;
  std::vector<hipEvent_t> event_pool;
  std::size_t device_bytes{0};

  hipEvent_t NewEvent() {
    hipEvent_t e;
    QEM_HIP(hipEventCreate(&e));
    event_pool.push_back(e);
    return e;
  }
  void Mark(const char* name) {
    if (!opts.profile)
      return;
    hipEvent_t e = NewEvent();
    QEM_HIP(hipEventRecord(e, stream));
    marks.emplace_back(name, e);
  }
  void FlushMarks() {
    if (!opts.profile || marks.empty()) {
      return;
    }
    QEM_HIP(hipEventSynchronize(marks.back().second));
    for (std::size_t i = 1; i < marks.size(); ++i) {
      float ms = 0;
      QEM_HIP(hipEventElapsedTime(&ms, marks[i - 1].second, marks[i].second));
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

  void LoadWeights(const std::string& dir);
  void LoadSafetensorsBf16(const std::string& dir);
  // Returns the served label for the GGUF precision the loader decided:
  // "q8_0" when the seven linears are unanimously Q8_0, "f16" when they
  // are unanimously F16 (resident as BF16). Callers print the return value
  // so the load log reports the bytes, never a constant.
  std::string LoadGguf(const std::string& path);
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
  void Capacity(int tokens, int inputs, const k::AttnPlan& full,
                const k::AttnPlan& trim);
  Status Forward(const std::vector<const std::vector<std::int32_t>*>& batch,
                 const std::function<bool()>& cancelled, float* hidden,
                 std::string* err);
};

void Engine::Impl::Upload(DevBuf<std::uint16_t>& dst, std::size_t offset_elems,
                          const char* src, std::size_t elems) {
  QEM_HIP(
      hipMemcpy(dst.p + offset_elems, src, elems * 2, hipMemcpyHostToDevice));
}

void Engine::Impl::UploadRows(DevBuf<std::uint16_t>& dst, std::size_t row0,
                              std::size_t ld, const char* src, std::size_t rows,
                              std::size_t cols) {
  QEM_HIP(hipMemcpy2D(dst.p + row0 * ld, ld * 2, src, cols * 2, cols * 2, rows,
                      hipMemcpyHostToDevice));
  QEM_HIP(hipDeviceSynchronize());  // the 2-D copy of pageable memory may
                                    // return before the host buffer is consumed
}

void Engine::Impl::UploadRowsQ8(DevBuf<std::uint8_t>& dst, std::size_t row0,
                                std::size_t row_bytes, const char* src,
                                std::size_t rows, std::size_t packed_width) {
  QEM_HIP(hipMemcpy2D(dst.p + row0 * row_bytes, row_bytes, src, packed_width,
                      packed_width, rows, hipMemcpyHostToDevice));
  QEM_HIP(hipDeviceSynchronize());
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
    LoadSafetensorsBf16(dir);
    std::fprintf(stderr,
                 "qwen3-embedding-0.6b weights=bf16 path=%s device_bytes=%zu\n",
                 st_path.c_str(), device_bytes);
  } else {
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
    const std::string gguf_format = LoadGguf(gguf_path);
    std::fprintf(stderr,
                 "qwen3-embedding-0.6b weights=%s path=%s device_bytes=%zu\n",
                 gguf_format.c_str(), gguf_path.c_str(), device_bytes);
  }
  std::vector<float> inv(static_cast<std::size_t>(cfg.head_dim / 2));
  for (int i = 0; i < cfg.head_dim / 2; ++i) {
    inv[static_cast<std::size_t>(i)] = static_cast<float>(std::pow(
        cfg.rope_theta, -(2.0 * i) / static_cast<double>(cfg.head_dim)));
  }
  inv_freq.Alloc(inv.size());
  QEM_HIP(
      hipMemcpy(inv_freq.p, inv.data(), inv.size() * 4, hipMemcpyHostToDevice));
}

// The official BF16 checkpoint (model.safetensors): every weight dense BF16.
// Q8_0 weights never load from here; they arrive through the official .gguf
// artifact (LoadGguf). Anything else is rejected, never converted.
void Engine::Impl::LoadSafetensorsBf16(const std::string& dir) {
  const std::string path = dir + "/model.safetensors";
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
    safetensors::Dtype dtype{safetensors::Dtype::kBF16};
  };
  std::map<std::string, Info> tensors;
  for (const safetensors::Tensor& t : header.tensors)
    tensors[t.name] = Info{t.begin, t.end, t.shape, t.dtype};
  std::vector<char> staging;
  auto raw_bytes =
      [&](const std::string& name) -> std::pair<const char*, std::uint64_t> {
    auto it = tensors.find(name);
    if (it == tensors.end())
      throw std::runtime_error("missing tensor " + name);
    const std::uint64_t n = it->second.e - it->second.b;
    staging.resize(n);
    f.seekg(static_cast<std::streamoff>(base + it->second.b));
    f.read(staging.data(), static_cast<std::streamsize>(n));
    if (!f)
      throw std::runtime_error("short read for " + name);
    return {staging.data(), n};
  };
  auto read_bf16 = [&](const std::string& name,
                       const std::vector<std::uint64_t>& shape,
                       std::size_t* elems) -> const char* {
    auto it = tensors.find(name);
    if (it == tensors.end())
      throw std::runtime_error("missing tensor " + name);
    if (it->second.dtype != safetensors::Dtype::kBF16 ||
        it->second.shape != shape)
      throw std::runtime_error(
          "tensor " + name +
          " is not BF16 with the expected shape: Q8_0 weights load from "
          "the official .gguf artifact, not model.safetensors");
    const auto [p, n] = raw_bytes(name);
    *elems = n / 2;
    return p;
  };
  auto put = [&](DevBuf<std::uint16_t>& dst, const std::string& name,
                 const std::vector<std::uint64_t>& shape) {
    std::size_t e = 0;
    const char* p = read_bf16(name, shape, &e);
    dst.Alloc(e);
    device_bytes += e * 2;
    Upload(dst, 0, p, e);
  };
  const std::uint64_t H = cfg.hidden, I = cfg.inter,
                      QW = static_cast<std::uint64_t>(cfg.heads) * cfg.head_dim,
                      KW = static_cast<std::uint64_t>(cfg.kv_heads) *
                           cfg.head_dim;
  // Every linear is dense BF16 here (the official checkpoint). Anything else
  // loads from the official .gguf artifact, never from this file.
  wfmt_ = WeightFormat::kBf16;
  rb_h_ = q8::PackedRowBytes(H);
  rb_qw_ = q8::PackedRowBytes(QW);
  rb_i_ = q8::PackedRowBytes(I);
  // Qwen3-Embedding-0.6B stores bare tensor names (embed_tokens.weight,
  // layers.*, norm.weight); the reranker and LLM use the model.* prefix.
  // The forward was copied from the reranker, but the names must match the
  // embedding checkpoint or every load fails with "missing tensor
  // model.embed_tokens.weight".
  {
    const std::string name = "embed_tokens.weight";
    const std::uint64_t V = static_cast<std::uint64_t>(cfg.vocab);
    put(embed, name, {V, H});
    embed_q8_ = false;
  }
  put(final_norm, "norm.weight", {H});
  layers.resize(static_cast<std::size_t>(cfg.layers));
  for (int l = 0; l < cfg.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    LayerW& w = layers[static_cast<std::size_t>(l)];
    put(w.in_norm, p + "input_layernorm.weight", {H});
    put(w.post_norm, p + "post_attention_layernorm.weight", {H});
    put(w.q_norm, p + "self_attn.q_norm.weight",
        {static_cast<std::uint64_t>(cfg.head_dim)});
    put(w.k_norm, p + "self_attn.k_norm.weight",
        {static_cast<std::uint64_t>(cfg.head_dim)});
    {
      std::size_t e = 0;
      // Linear weights are repacked with row pitch k + 64 (same bytes per
      // row, padding never read).
      auto put_pitched = [&](DevBuf<std::uint16_t>& dst,
                             const std::string& name, std::uint64_t rows,
                             std::uint64_t cols, std::size_t ld) {
        const char* src = read_bf16(name, {rows, cols}, &e);
        dst.Alloc(rows * ld);
        QEM_HIP(hipMemset(dst.p, 0, rows * ld * 2));
        device_bytes += rows * ld * 2;
        UploadRows(dst, 0, ld, src, rows, cols);
      };
      put_pitched(w.wo, p + "self_attn.o_proj.weight", H, QW, kLdQ);
      put_pitched(w.wdown, p + "mlp.down_proj.weight", H, I, kLdI);
      // Fused projections: exact byte copies of the three (two) matrices,
      // stacked row-wise (row pitch k + 64).
      w.wqkv.Alloc((QW + 2 * KW) * kLdH);
      w.wgu.Alloc(2 * I * kLdH);
      QEM_HIP(hipMemset(w.wqkv.p, 0, (QW + 2 * KW) * kLdH * 2));
      QEM_HIP(hipMemset(w.wgu.p, 0, 2 * I * kLdH * 2));
      device_bytes += (QW + 2 * KW) * kLdH * 2 + 2 * I * kLdH * 2;
      const char* q = read_bf16(p + "self_attn.q_proj.weight", {QW, H}, &e);
      UploadRows(w.wqkv, 0, kLdH, q, QW, H);
      const char* kk = read_bf16(p + "self_attn.k_proj.weight", {KW, H}, &e);
      UploadRows(w.wqkv, QW, kLdH, kk, KW, H);
      const char* vv = read_bf16(p + "self_attn.v_proj.weight", {KW, H}, &e);
      UploadRows(w.wqkv, QW + KW, kLdH, vv, KW, H);
      const char* g = read_bf16(p + "mlp.gate_proj.weight", {I, H}, &e);
      UploadRows(w.wgu, 0, kLdH, g, I, H);
      const char* u = read_bf16(p + "mlp.up_proj.weight", {I, H}, &e);
      UploadRows(w.wgu, I, kLdH, u, I, H);
    }
  }
}

// The official GGUF artifact (Qwen/Qwen3-Embedding-0.6B-GGUF): linears are
// unanimously F16 or Q8_0, the embedding is F16 or Q8_0, norms are F32.
// GGUF stores 2-D weights as dims [K, N] with K fastest, which is the same
// row-major [N, K] byte layout the device uploads expect, so packed Q8_0
// rows and dense rows upload without transposing. F16 weights and F32 norms
// are converted to the device's BF16 on the host at load. A mixed or
// unknown precision set is a hard error, never a silent conversion. Returns
// the served label for the log: "q8_0" for unanimous Q8_0 linears, "f16"
// for unanimous F16 linears (resident as BF16).
std::string Engine::Impl::LoadGguf(const std::string& path) {
  std::string why;
  auto reader = gufo::core::GgufReader::OpenFile(path, &why);
  if (!reader)
    throw std::runtime_error("cannot read GGUF " + path + ": " + why);
  if (reader->GetMappedRegions().empty())
    throw std::runtime_error("GGUF " + path + " exposes no mapped payload");
  using gufo::core::GgmlType;
  using gufo::core::GgufTensorInfo;
  const std::uint64_t H = cfg.hidden, I = cfg.inter,
                      QW = static_cast<std::uint64_t>(cfg.heads) * cfg.head_dim,
                      KW = static_cast<std::uint64_t>(cfg.kv_heads) *
                           cfg.head_dim,
                      V = static_cast<std::uint64_t>(cfg.vocab);
  // Converted BF16 staging: Upload/UploadRows copy synchronously, so one
  // buffer serves every tensor in turn.
  std::vector<std::uint16_t> conv;
  auto find = [&](const std::string& name) -> const GgufTensorInfo* {
    const GgufTensorInfo* t = reader->FindTensor(name);
    if (t == nullptr)
      throw std::runtime_error("missing tensor " + name + " in " + path);
    if (!t->sized)
      throw std::runtime_error("tensor " + name +
                               " has unsupported GGUF storage in " + path);
    return t;
  };
  enum class Lin { kF16, kQ8 };
  // Validates one linear's type, shape and byte count; throws otherwise.
  auto lin_type = [&](const std::string& name, std::uint64_t k,
                      std::uint64_t n) -> Lin {
    const GgufTensorInfo* t = find(name);
    if (t->dimensions != std::vector<std::uint64_t>{k, n})
      throw std::runtime_error("unexpected shape for tensor " + name + " in " +
                               path);
    if (t->type == GgmlType::kQ8_0) {
      if (k % q8::kBlockElems != 0 ||
          t->size_bytes != n * q8::PackedRowBytes(k))
        throw std::runtime_error("byte count mismatch for tensor " + name +
                                 " in " + path);
      return Lin::kQ8;
    }
    if (t->type == GgmlType::kF16) {
      if (t->size_bytes != n * k * 2)
        throw std::runtime_error("byte count mismatch for tensor " + name +
                                 " in " + path);
      return Lin::kF16;
    }
    throw std::runtime_error("tensor " + name + " is GGUF " +
                             std::string(gufo::core::ToString(t->type)) +
                             " in " + path + " (want F16 or Q8_0)");
  };
  // (k, n) per role: GGUF dims are [K, N].
  const std::uint64_t ks[7] = {H, H, H, QW, H, H, I};
  const std::uint64_t ns[7] = {QW, KW, KW, H, I, I, H};
  const char* const gguf_roles[7] = {"attn_q",      "attn_k",   "attn_v",
                                     "attn_output", "ffn_gate", "ffn_up",
                                     "ffn_down"};
  // Probe every linear first, so a mixed or unknown file fails before any
  // upload. The seven linears are unanimous: all F16 or all Q8_0.
  std::vector<Lin> kinds;
  kinds.reserve(static_cast<std::size_t>(7 * cfg.layers));
  bool any_q8 = false, any_f16 = false;
  for (int l = 0; l < cfg.layers; ++l) {
    for (int r = 0; r < 7; ++r) {
      const std::string name =
          "blk." + std::to_string(l) + "." + gguf_roles[r] + ".weight";
      const Lin t = lin_type(name, ks[static_cast<std::size_t>(r)],
                             ns[static_cast<std::size_t>(r)]);
      kinds.push_back(t);
      any_q8 = any_q8 || t == Lin::kQ8;
      any_f16 = any_f16 || t == Lin::kF16;
    }
  }
  if (any_q8 && any_f16)
    throw std::runtime_error("mixed F16/Q8_0 linear weights in " + path +
                             ": a GGUF checkpoint is either all F16 or all "
                             "Q8_0");
  const bool q8_mode = any_q8;
  wfmt_ = q8_mode ? WeightFormat::kQ8 : WeightFormat::kBf16;
  rb_h_ = q8::PackedRowBytes(H);
  rb_qw_ = q8::PackedRowBytes(QW);
  rb_i_ = q8::PackedRowBytes(I);
  auto put_q8 = [&](DevBuf<std::uint8_t>& dst, const char* p, std::size_t n) {
    dst.Alloc(n);
    device_bytes += n;
    QEM_HIP(hipMemcpy(dst.p, p, n, hipMemcpyHostToDevice));
  };
  auto put_conv = [&](DevBuf<std::uint16_t>& dst, const char* p,
                      std::size_t elems) {
    dst.Alloc(elems);
    device_bytes += elems * 2;
    Upload(dst, 0, p, elems);
  };
  // F16 weights arrive GGUF-native [K, N]; convert to BF16 row-major [N, K]
  // (same offsets: dim0 fastest matches row-major).
  auto read_f16 = [&](const std::string& name, std::uint64_t k,
                      std::uint64_t n) -> const char* {
    const GgufTensorInfo* t = find(name);
    const auto* src = static_cast<const std::uint16_t*>(t->data);
    conv.resize(n * k);
    for (std::uint64_t i = 0; i < n * k; ++i)
      conv[static_cast<std::size_t>(i)] =
          q8::F32ToBf16Bits(q8::Fp16BitsToFp32(src[i]));
    return reinterpret_cast<const char*>(conv.data());
  };
  // Norms are F32 in the official artifacts; the device holds BF16.
  auto read_norm = [&](const std::string& name,
                       std::uint64_t d) -> const char* {
    const GgufTensorInfo* t = find(name);
    if (t->dimensions != std::vector<std::uint64_t>{d} ||
        t->type != GgmlType::kF32 || t->size_bytes != d * 4)
      throw std::runtime_error("tensor " + name + " is not F32 [d] in " + path);
    const auto* src = static_cast<const float*>(t->data);
    conv.resize(d);
    for (std::uint64_t i = 0; i < d; ++i)
      conv[static_cast<std::size_t>(i)] = q8::F32ToBf16Bits(src[i]);
    return reinterpret_cast<const char*>(conv.data());
  };
  {
    const GgufTensorInfo* t = find("token_embd.weight");
    if (t->dimensions != std::vector<std::uint64_t>{H, V})
      throw std::runtime_error(
          "unexpected shape for tensor token_embd.weight in " + path);
    if (t->type == GgmlType::kQ8_0) {
      if (t->size_bytes != V * q8::PackedRowBytes(H))
        throw std::runtime_error(
            "byte count mismatch for tensor token_embd.weight in " + path);
      put_q8(q_embed, static_cast<const char*>(t->data), t->size_bytes);
      embed_q8_ = true;
    } else if (t->type == GgmlType::kF16) {
      if (t->size_bytes != V * H * 2)
        throw std::runtime_error(
            "byte count mismatch for tensor token_embd.weight in " + path);
      put_conv(embed, read_f16("token_embd.weight", H, V), V * H);
      embed_q8_ = false;
    } else {
      throw std::runtime_error("tensor token_embd.weight is GGUF " +
                               std::string(gufo::core::ToString(t->type)) +
                               " in " + path + " (want F16 or Q8_0)");
    }
  }
  put_conv(final_norm, read_norm("output_norm.weight", H), H);
  layers.resize(static_cast<std::size_t>(cfg.layers));
  for (int l = 0; l < cfg.layers; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    LayerW& w = layers[static_cast<std::size_t>(l)];
    put_conv(w.in_norm, read_norm(b + "attn_norm.weight", H), H);
    put_conv(w.post_norm, read_norm(b + "ffn_norm.weight", H), H);
    put_conv(w.q_norm,
             read_norm(b + "attn_q_norm.weight",
                       static_cast<std::uint64_t>(cfg.head_dim)),
             static_cast<std::uint64_t>(cfg.head_dim));
    put_conv(w.k_norm,
             read_norm(b + "attn_k_norm.weight",
                       static_cast<std::uint64_t>(cfg.head_dim)),
             static_cast<std::uint64_t>(cfg.head_dim));
    const std::string qn = b + "attn_q.weight";
    const std::string kn = b + "attn_k.weight";
    const std::string vn = b + "attn_v.weight";
    const std::string on = b + "attn_output.weight";
    const std::string gn = b + "ffn_gate.weight";
    const std::string un = b + "ffn_up.weight";
    const std::string dn = b + "ffn_down.weight";
    if (!q8_mode) {
      // Same pitched/fused BF16 layout as the safetensors path: the GGUF
      // F16 bytes only differ in how they arrived.
      auto put_pitched = [&](DevBuf<std::uint16_t>& dst, const char* src,
                             std::uint64_t rows, std::uint64_t cols,
                             std::size_t ld) {
        dst.Alloc(rows * ld);
        QEM_HIP(hipMemset(dst.p, 0, rows * ld * 2));
        device_bytes += rows * ld * 2;
        UploadRows(dst, 0, ld, src, rows, cols);
      };
      put_pitched(w.wo, read_f16(on, QW, H), H, QW, kLdQ);
      put_pitched(w.wdown, read_f16(dn, I, H), H, I, kLdI);
      w.wqkv.Alloc((QW + 2 * KW) * kLdH);
      w.wgu.Alloc(2 * I * kLdH);
      QEM_HIP(hipMemset(w.wqkv.p, 0, (QW + 2 * KW) * kLdH * 2));
      QEM_HIP(hipMemset(w.wgu.p, 0, 2 * I * kLdH * 2));
      device_bytes += (QW + 2 * KW) * kLdH * 2 + 2 * I * kLdH * 2;
      UploadRows(w.wqkv, 0, kLdH, read_f16(qn, H, QW), QW, H);
      UploadRows(w.wqkv, QW, kLdH, read_f16(kn, H, KW), KW, H);
      UploadRows(w.wqkv, QW + KW, kLdH, read_f16(vn, H, KW), KW, H);
      UploadRows(w.wgu, 0, kLdH, read_f16(gn, H, I), I, H);
      UploadRows(w.wgu, I, kLdH, read_f16(un, H, I), I, H);
      continue;
    }
    // Q8-packed linears: the fused buffers hold packed block_q8_0 rows
    // (H-packed wide), uploaded as byte rows with no pitch or padding.
    const GgufTensorInfo* to = find(on);
    const GgufTensorInfo* td = find(dn);
    put_q8(w.q_wo, static_cast<const char*>(to->data), to->size_bytes);
    put_q8(w.q_wdown, static_cast<const char*>(td->data), td->size_bytes);
    w.q_wqkv.Alloc((QW + 2 * KW) * rb_h_);
    w.q_wgu.Alloc(2 * I * rb_h_);
    device_bytes += (QW + 2 * KW) * rb_h_ + 2 * I * rb_h_;
    const char* q = static_cast<const char*>(find(qn)->data);
    UploadRowsQ8(w.q_wqkv, 0, rb_h_, q, QW, rb_h_);
    const char* kk = static_cast<const char*>(find(kn)->data);
    UploadRowsQ8(w.q_wqkv, QW, rb_h_, kk, KW, rb_h_);
    const char* vv = static_cast<const char*>(find(vn)->data);
    UploadRowsQ8(w.q_wqkv, QW + KW, rb_h_, vv, KW, rb_h_);
    const char* g = static_cast<const char*>(find(gn)->data);
    UploadRowsQ8(w.q_wgu, 0, rb_h_, g, I, rb_h_);
    const char* u = static_cast<const char*>(find(un)->data);
    UploadRowsQ8(w.q_wgu, I, rb_h_, u, I, rb_h_);
  }
  return q8_mode ? "q8_0" : "f16";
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
    const std::function<bool()>& cancelled, float* hidden, std::string* err) {
  const int P = static_cast<int>(batch.size());
  // Packed layout: [input 0 rows] [input 1 rows] ... Each input owns its
  // sequence; positions run 0..n-1 per input. Nothing is padded.
  int T = 0;
  for (const auto* s : batch)
    T += static_cast<int>(s->size());

  std::vector<std::int32_t> ids(static_cast<std::size_t>(T)),
      pos(static_cast<std::size_t>(T)), last(static_cast<std::size_t>(P));
  std::vector<int> in_off(static_cast<std::size_t>(P)),
      in_n(static_cast<std::size_t>(P));
  int off = 0;
  for (int p = 0; p < P; ++p) {
    const auto& s = *batch[static_cast<std::size_t>(p)];
    const int n = static_cast<int>(s.size());
    for (int i = 0; i < n; ++i) {
      const std::size_t row = static_cast<std::size_t>(off + i);
      ids[row] = s[static_cast<std::size_t>(i)];
      pos[row] = i;
    }
    in_off[static_cast<std::size_t>(p)] = off;
    in_n[static_cast<std::size_t>(p)] = n;
    last[static_cast<std::size_t>(p)] = off + n - 1;
    off += n;
  }
  // Attention plans (kernels.hpp). Full plan: every packed row is a query of
  // its own sequence. Trim plan (last layer only): one query per input (the
  // last token), keys = the input's own rows.
  std::vector<k::SeqSpec> specs;
  specs.reserve(static_cast<std::size_t>(P));
  for (int p = 0; p < P; ++p) {
    specs.push_back({in_off[static_cast<std::size_t>(p)],
                     in_n[static_cast<std::size_t>(p)], 0, 0,
                     in_off[static_cast<std::size_t>(p)], 0});
  }
  const k::AttnPlan full = k::BuildAttnPlan(specs, T);
  k::AttnPlan trim;
  std::vector<std::int32_t> tilepos(static_cast<std::size_t>(P));
  if (opts.last_layer_trim) {
    std::vector<k::SeqSpec> ts;
    ts.reserve(static_cast<std::size_t>(P));
    for (int p = 0; p < P; ++p) {
      const std::size_t sp = static_cast<std::size_t>(p);
      ts.push_back({p, 1, in_n[sp] - 1, 0, in_off[sp], 0});
      tilepos[sp] = in_n[sp] - 1;
    }
    trim = k::BuildAttnPlan(ts, T);
  }
  Capacity(T, P, full, trim);
  auto up = [&](auto& dev, const auto& host) {
    if (!host.empty()) {
      QEM_HIP(hipMemcpyAsync(dev.p, host.data(), host.size() * sizeof(host[0]),
                             hipMemcpyHostToDevice, stream));
    }
  };
  up(d_tiles, full.tiles);
  up(d_qrs, full.q_row_slot);
  up(d_rso, full.row_slot_off);
  up(d_rs, full.row_slots);
  up(d_tiles2, trim.tiles);
  up(d_qrs2, trim.q_row_slot);
  QEM_HIP(hipMemsetAsync(d_zeros.p, 0, static_cast<std::size_t>(P + 1) * 4,
                         stream));
  QEM_HIP(hipMemsetAsync(d_ncnt.p, 0, static_cast<std::size_t>(T / 256 + 2) * 4,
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
  QEM_HIP(hipMemsetAsync(kf.p, 0, kvn, stream));
  QEM_HIP(hipMemsetAsync(vf.p, 0, kvn, stream));
  QEM_HIP(hipMemsetAsync(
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
      nullptr;  // pending residual add: only the trimmed last layer (per input)
  for (int l = 0; l < cfg.layers; ++l) {
    if (cancelled) {
      QEM_HIP(hipStreamSynchronize(stream));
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
                          kLdI,
                          stream);  // silu(gate) * up, bf16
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
      // Last layer: K and V for every token, everything else for each input's
      // last row only.
      if (wfmt_ == WeightFormat::kQ8)
        k::GemmQ8(w.q_wqkv.p + static_cast<std::size_t>(2048) * rb_h_, xn.p,
                  wide.p, T, 2048, 1024, rb_h_, kLdH, 2048, stream);
      else
        k::Gemm(w.wqkv.p + static_cast<std::size_t>(2048) * kLdH, xn.p, wide.p,
                T, 2048, 1024, kLdH, kLdH, 2048, stream);
      Mark("gemm_qkv");
      QEM_HIP(hipMemsetAsync(
          kf.p, 0, static_cast<std::size_t>(trim.nkt) * 8 * 8 * 256 * 2,
          stream));
      QEM_HIP(hipMemsetAsync(
          vf.p, 0, static_cast<std::size_t>(trim.nkt) * 8 * 8 * 256 * 2,
          stream));
      QEM_HIP(hipMemsetAsync(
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
      delta = obuf.p;  // indexed by input
    }
    QEM_HIP(hipGetLastError());  // a failed kernel launch of this layer (the
                                 // kernels are launched asynchronously);
                                 // read and cleared, so the next request on
                                 // this thread does not inherit it
  }
  // Only the trimmed last layer leaves a pending per-input residual delta for
  // the head; every other layer has already added its projections to resid.
  // The Head kernel writes the fp32 final-normed hidden row per input; the
  // two head dots are computed but ignored by the embedding path.
  if (embed_q8_)
    k::HeadQ8(resid.p, d_last.p, delta, final_norm.p, q_embed.p, rb_h_, kYes,
              kNo, d_lyes.p, d_lno.p, d_margin.p, d_hidden.p, P, cfg.eps,
              stream);
  else
    k::Head(resid.p, d_last.p, delta, final_norm.p,
            embed.p + static_cast<std::size_t>(kYes) * 1024,
            embed.p + static_cast<std::size_t>(kNo) * 1024, d_lyes.p, d_lno.p,
            d_margin.p, d_hidden.p, P, cfg.eps, stream);
  Mark("head");
  QEM_HIP(hipMemcpyAsync(hidden, d_hidden.p,
                         static_cast<std::size_t>(P) * 1024 * 4,
                         hipMemcpyDeviceToHost, stream));
  QEM_HIP(hipStreamSynchronize(stream));
  QEM_HIP(hipGetLastError());  // after the micro-batch: any launch or execution
                               // error that surfaced during the run
  FlushMarks();
  (void)err;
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
    QEM_HIP(hipStreamCreate(&impl->stream));
    impl->LoadWeights(model_dir);
    QEM_HIP(hipStreamSynchronize(impl->stream));
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
  } catch (const std::exception& e) {
    if (err)
      *err = e.what();
    return nullptr;
  }
}

Status Engine::Embed(const std::vector<std::vector<std::int32_t>>& seqs,
                     const std::function<bool()>& cancelled,
                     std::vector<std::vector<float>>* out, std::string* err) {
  Impl& m = *impl_;
  try {
    out->clear();
    out->reserve(seqs.size());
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
    // Key slots a sequence of the attention plan owns: 32-aligned.
    const auto aligned = [](std::size_t n) { return (n + 31) / 32 * 32; };
    const auto seq_slots = [&](const std::vector<std::int32_t>& s) {
      return aligned(s.size());
    };
    std::vector<float> hidden;
    std::size_t i = 0;
    while (i < seqs.size()) {
      std::vector<const std::vector<std::int32_t>*> batch;
      std::size_t j = i;
      std::size_t tokens = 0;
      std::size_t slots = 0;
      while (j < seqs.size() &&
             (batch.empty() ||
              (tokens + seqs[j].size() <=
                   static_cast<std::size_t>(m.opts.max_batch_tokens) &&
               slots + seq_slots(seqs[j]) <=
                   static_cast<std::size_t>(m.opts.max_kv_slots)))) {
        batch.push_back(&seqs[j]);
        tokens += seqs[j].size();
        slots += seq_slots(seqs[j]);
        ++j;
      }
      hidden.assign(batch.size() * 1024, 0.0F);
      const Status st = m.Forward(batch, cancelled, hidden.data(), err);
      if (st != Status::kOk)
        return st;
      // Last-token hidden state, L2-normalised (the checkpoint's Normalize
      // module; the service's Matryoshka path renormalises the prefix again).
      for (std::size_t b = 0; b < batch.size(); ++b) {
        const float* row = hidden.data() + b * 1024;
        double sum = 0.0;
        for (int d = 0; d < 1024; ++d) {
          const double v = static_cast<double>(row[d]);
          sum += v * v;
        }
        std::vector<float> vec(1024);
        if (sum > 0.0 && std::isfinite(sum)) {
          const double scale = 1.0 / std::sqrt(sum);
          for (int d = 0; d < 1024; ++d)
            vec[static_cast<std::size_t>(d)] =
                static_cast<float>(static_cast<double>(row[d]) * scale);
        } else {
          for (int d = 0; d < 1024; ++d)
            vec[static_cast<std::size_t>(d)] = row[d];
        }
        out->push_back(std::move(vec));
      }
      i = j;
    }
    return Status::kOk;
  } catch (const DeviceError& e) {
    if (err)
      *err = e.what();
    return e.lost ? Status::kDeviceLost : Status::kFailed;
  } catch (const std::exception& e) {
    if (err)
      *err = e.what();
    return Status::kFailed;
  }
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
std::size_t Engine::DeviceBytes() const {
  return impl_->device_bytes;
}

}  // namespace gufo::models::qwen3_embedding
