#include "src/models/qwen3_tts/npu/talker_npu.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "gufo/ext/experimental/npu.hpp"
#include "gufo/ext/families/qwen/npu/qwen3_decoder.hpp"
#include "gufo/ext/families/qwen/npu/qwen3_prefill.hpp"
#include "gufo/ext/memory_need.hpp"
#include "src/models/qwen3_tts/loader.hpp"
#include "src/models/qwen3_tts/npu/npu_common.hpp"
#include "src/models/qwen3_tts/npu/predictor_cpu.hpp"
#include "src/models/qwen3_tts/npu/speech_decoder_npu.hpp"
#include "src/models/qwen3_tts/prefix_cache.hpp"
#include "src/models/qwen3_tts/prompt.hpp"
#include "src/models/qwen3_tts/sampling.hpp"
#include "src/models/qwen3_tts/tensor.hpp"

namespace gufo::models::qwen3_tts::npu {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

// Runs `body`; false with its message in `error` when it throws.
template<typename Body>
bool Guard(std::string* error, Body&& body) {
  try {
    body();
    return true;
  } catch (const std::exception& e) {
    SetError(error, e.what());
    return false;
  }
}

double Ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

std::string AsciiLower(std::string_view value) {
  std::string result(value);
  std::ranges::transform(result, result.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return result;
}

std::uint32_t SelectMainCode(
    std::span<const float> logits,
    std::span<const std::uint8_t> generated_first_codes,
    std::size_t generation_step, std::uint32_t eos_token,
    const SamplingOptions& sampling, std::mt19937* random,
    std::vector<TokenScore>* scratch) {
  std::vector<TokenScore>& candidates = *scratch;
  candidates.clear();
  candidates.reserve(2049);
  for (std::uint32_t token = 0; token < logits.size(); ++token) {
    if ((token >= 2048 && token != eos_token) ||
        (generation_step < 2 && token == eos_token))
      continue;
    float score = logits[token];
    if (token < generated_first_codes.size() &&
        generated_first_codes[token] != 0)
      score = score < 0.0F ? score * sampling.repetition_penalty
                           : score / sampling.repetition_penalty;
    candidates.push_back({token, score});
  }
  return SampleCodec(candidates, sampling.top_k, sampling.top_p,
                     sampling.temperature, random);
}

// The NPU, and its program for the products of prompts.
struct Engine {
  gufo::npu::Device device;
  gufo::npu::BfpGemm bfp;
};

// A matrix for decode rows (on the CPU) and, when `bfp` >= 0, for many-row
// products on BfpGemm.
struct Linear {
  CpuQ8 decode;
  int bfp{-1};
};

// One stack of Qwen3 decoder layers (the talker or the code predictor) with
// its KV cache.
struct Stack {
  struct Layer {
    Linear qkv, o, gate_up, down;
    std::vector<float> input_norm, post_norm, q_norm, k_norm;
  };
  std::size_t hidden{}, inner{}, heads{}, kv_heads{}, head_dim{}, capacity{};
  float eps{}, theta{};
  std::vector<Layer> layers;
  std::vector<float> final_norm;
  std::vector<float> key_cache, value_cache;  // [layer][kv][capacity][dim]
  std::vector<float> cos_table, sin_table;    // [capacity][dim / 2], BF16

  // Scratch.
  std::vector<float> norm, qkv, attn, proj, gate_up, act;
  double gemm_ms{};
  std::size_t gemm_runs{};

  void Gemm(Engine& engine, const Linear& l, const float* x, std::size_t rows,
            float* y) {
    const auto t0 = std::chrono::steady_clock::now();
    if (rows <= 2 || l.bfp < 0)
      Gemv(l.decode, x, rows, y);
    else
      engine.bfp.Run(l.bfp, x, int(rows), y);
    gemm_ms += std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
                   .count();
    ++gemm_runs;
  }

  void Prepare() {
    key_cache.assign(layers.size() * kv_heads * capacity * head_dim, 0.0f);
    value_cache.assign(key_cache.size(), 0.0f);
    const std::size_t half = head_dim / 2;
    cos_table.resize(capacity * half);
    sin_table.resize(capacity * half);
    for (std::size_t p = 0; p < capacity; ++p)
      for (std::size_t d = 0; d < half; ++d) {
        const float frequency =
            1.0F / std::pow(theta, float(2 * d) / float(head_dim));
        const float angle = float(p) * frequency;
        cos_table[p * half + d] = Bf16(std::cos(angle));
        sin_table[p * half + d] = Bf16(std::sin(angle));
      }
  }

  // Normalizes and rotates one head in place, as NormalizeAndRotateHead.
  void NormRotate(float* x, const float* weight, std::size_t position) const {
    float sum = 0;
    for (std::size_t i = 0; i < head_dim; ++i) {
      x[i] = Bf16(x[i]);
      sum += x[i] * x[i];
    }
    const float inv = 1.0F / std::sqrt(sum / float(head_dim) + eps);
    for (std::size_t i = 0; i < head_dim; ++i)
      x[i] = Bf16(Bf16(x[i] * inv) * weight[i]);
    const std::size_t half = head_dim / 2;
    const float* c = cos_table.data() + position * half;
    const float* s = sin_table.data() + position * half;
    for (std::size_t d = 0; d < half; ++d) {
      const float a = x[d], b = x[d + half];
      const float a_cos = Bf16(a * c[d]), b_sin = Bf16(b * s[d]);
      const float b_cos = Bf16(b * c[d]), a_sin = Bf16(a * s[d]);
      x[d] = Bf16(a_cos - b_sin);
      x[d + half] = Bf16(b_cos + a_sin);
    }
  }

  // Runs `rows` rows at positions start.. through every layer. `x` holds the
  // BF16 residual stream [rows][hidden]; the state after the final norm is
  // left in `norm` (BF16).
  void Forward(Engine& gemm, float* x, std::size_t rows, std::size_t start) {
    if (start + rows > capacity)
      throw std::length_error("Qwen3-TTS NPU context capacity exceeded");
    const std::size_t qw = heads * head_dim, kw = kv_heads * head_dim;
    const std::size_t row_w = qw + 2 * kw;
    norm.resize(rows * hidden);
    qkv.resize(rows * row_w);
    attn.resize(rows * qw);
    proj.resize(rows * hidden);
    gate_up.resize(rows * 2 * inner);
    act.resize(rows * inner);
    ResidualNorm(x, nullptr, norm.data(), rows, hidden,
                 layers.front().input_norm.data(), eps);
    for (std::size_t l = 0; l < layers.size(); ++l) {
      const Layer& w = layers[l];
      Gemm(gemm, w.qkv, norm.data(), rows, qkv.data());
      float* kc = key_cache.data() + l * kv_heads * capacity * head_dim;
      float* vc = value_cache.data() + l * kv_heads * capacity * head_dim;
      // A single decode row is too little work for the thread pool.
      gufo::npu::host::ParallelFor(
          rows * (heads + kv_heads), rows == 1 ? rows * (heads + kv_heads) : 4,
          [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) {
              const std::size_t r = i / (heads + kv_heads),
                                h = i % (heads + kv_heads);
              float* row = qkv.data() + r * row_w;
              if (h < heads) {
                NormRotate(row + h * head_dim, w.q_norm.data(), start + r);
                continue;
              }
              const std::size_t kh = h - heads;
              float* k = row + qw + kh * head_dim;
              float* v = row + qw + kw + kh * head_dim;
              NormRotate(k, w.k_norm.data(), start + r);
              const std::size_t at = (kh * capacity + start + r) * head_dim;
              for (std::size_t d = 0; d < head_dim; ++d) {
                kc[at + d] = k[d];
                vc[at + d] = Bf16(v[d]);
              }
            }
          });
      Attend(kc, vc, rows, start);
      Gemm(gemm, w.o, attn.data(), rows, proj.data());
      ResidualNorm(x, proj.data(), norm.data(), rows, hidden,
                   w.post_norm.data(), eps);
      Gemm(gemm, w.gate_up, norm.data(), rows, gate_up.data());
      for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t i = 0; i < inner; ++i) {
          const float g = Bf16(gate_up[r * 2 * inner + i]);
          const float u = Bf16(gate_up[r * 2 * inner + inner + i]);
          const float a = Bf16(g / (1.0F + std::exp(-g)));
          act[r * inner + i] = Bf16(a * u);
        }
      Gemm(gemm, w.down, act.data(), rows, proj.data());
      ResidualNorm(x, proj.data(), norm.data(), rows, hidden,
                   l + 1 < layers.size() ? layers[l + 1].input_norm.data()
                                         : final_norm.data(),
                   eps);
    }
  }

  // Causal attention of the rows over the cache, as Bfloat16AttentionKernel.
  void Attend(const float* kc, const float* vc, std::size_t rows,
              std::size_t start) {
    const std::size_t group = heads / kv_heads;
    const float scale = 1.0F / std::sqrt(float(head_dim));
    const std::size_t qw = heads * head_dim,
                      row_w = qw + 2 * kv_heads * head_dim;
    const std::size_t work = rows * heads * (start + rows) * head_dim;
    gufo::npu::host::ParallelFor(
        rows * heads, work < (std::size_t(1) << 18) ? rows * heads : 1,
        [&](std::size_t b, std::size_t e) {
          std::vector<float> scores;
          std::vector<float> acc(head_dim);
          for (std::size_t i = b; i < e; ++i) {
            const std::size_t r = i / heads, h = i % heads, kh = h / group;
            const float* q = qkv.data() + r * row_w + h * head_dim;
            const std::size_t visible = start + r + 1;
            const float* keys = kc + kh * capacity * head_dim;
            const float* values = vc + kh * capacity * head_dim;
            scores.resize(visible);
            float top = -INFINITY;
            for (std::size_t p = 0; p < visible; ++p) {
              const float dot =
                  gufo::npu::host::Dot(q, keys + p * head_dim, head_dim);
              scores[p] = Bf16(Bf16(dot) * scale);
              top = std::max(top, scores[p]);
            }
            float total = 0;
            for (float& s : scores) {
              s = std::exp(s - top);
              total += s;
            }
            const float inverse = 1.0F / total;
            std::fill(acc.begin(), acc.end(), 0.0F);
            for (std::size_t p = 0; p < visible; ++p)
              gufo::npu::host::Axpy(Bf16(scores[p] * inverse),
                                    values + p * head_dim, acc.data(),
                                    head_dim);
            float* out = attn.data() + r * qw + h * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d)
              out[d] = Bf16(acc[d]);
          }
        });
  }
};

}  // namespace

struct TalkerNpuRuntime::Impl {
  static constexpr std::size_t kMaxCachedReferenceCodecs = 8;
  // Embeddings take 8 KiB a reference frame on 1.7B; cap the sum so a few
  // long references cannot pin unbounded host memory.
  static constexpr std::size_t kMaxCachedReferenceCodecBytes = 64UL << 20U;
  static constexpr std::size_t kMaxKvSnapshots = 4;
  static constexpr std::size_t kMaxSnapshotTokens = 256;
  static constexpr std::size_t kSnapshotShareThreshold = 12;
  // The fallback prefills with other products than it decodes with when more
  // than three rows remain.
  static constexpr std::size_t kMinSuffixRows = 4;
  // Longer prompts take the whole-prompt program, 45 ms up to 128 rows. A
  // decode pass is 28 to 31 ms for up to 16, and the first rows of a voice's
  // prompts are the same, so these take one.
  static constexpr std::size_t kMaxFusedRows = 24;
  // What a dispatch takes besides, in rows of a prompt's program: 256 of them
  // take 51 ms and 512 take 76 ms. A decode pass takes about that.
  static constexpr std::size_t kDispatchRows = 230;
  static constexpr std::size_t kMaxSlots = hip::TalkerBackend::kMaxBatchSlots;
  // The cache takes 115 KB a position. It holds half a minute of every slot,
  // 470 MB, so that requests find it ready, and grows with longer ones.
  static constexpr int kFirstCapacity = 512;

  struct ReferenceCodecCacheEntry {
    std::size_t frames{0};
    std::vector<std::uint32_t> codes;
    std::vector<float> embeddings;
  };

  struct KvPrefixSnapshot {
    std::vector<float> prompt_embeddings;
    std::size_t tokens{0};
    std::vector<std::uint16_t> key_bf16;
    std::vector<std::uint16_t> value_bf16;
  };

  LoadResult model;
  Engine engine;
  std::size_t maximum_tokens{};
  // One request at a time each. The cache entries of its last prompt stay in
  // place for the next.
  struct Slot {
    std::size_t tokens{};                  // in the cache
    std::size_t prompt_tokens{};           // of the last prompt, 0 for none
    std::vector<float> prompt;             // its embeddings
    std::vector<float> logits, projected;  // of its last row
  };
  std::array<Slot, kMaxSlots> slots;
  std::vector<std::unique_ptr<KvPrefixSnapshot>> kv_snapshots;
  std::vector<float> special_embeddings_cache;
  std::vector<float> codec_pad_embedding_cache;
  std::vector<float> reference_bos_embedding_cache;
  std::vector<ReferenceCodecCacheEntry> reference_codec_cache;
  Stack talker, predictor;
  // On the talker's output: the codec logits and the predictor's input.
  const std::uint16_t* codec_head{};
  const std::uint16_t* projection{};
  struct Bf16Matrix {
    const std::uint16_t* data{};
    std::size_t n{}, k{};
  };
  Bf16Matrix text_fc1, text_fc2;
  std::vector<float> text_fc1_bias, text_fc2_bias, projection_bias;
  std::vector<CpuQ8> predictor_heads;
  const std::uint16_t* text_embedding{};
  const std::uint16_t* codec_embedding{};
  std::vector<const std::uint16_t*> predictor_embeddings;
  // Projected predictor inputs: row c of table g is small_to_mtp_projection
  // of codec embedding c (g = 0: talker codec; g >= 1: predictor table g -
  // 1), BF16 as the GPU path rounds them. [table][code][predictor hidden].
  std::vector<float> projected;
  std::vector<std::uint8_t> generated_first_code_flags;
  std::vector<TokenScore> candidate_scratch;
  bool profile{std::getenv("GUFO_NPU_PROFILE") != nullptr};
  // With `profile`: milliseconds of the frames since the last report.
  double talker_ms{}, predictor_ms{}, beside_ms{};
  std::size_t frames{}, frame_rows{};
  // The talker on the fused NPU programs when its shape fits, one dispatch a
  // prompt and one a frame. Otherwise BfpGemm multiplies its prompts and the
  // CPU does the rest.
  gufo::npu::Qwen3Decoder fused;
  gufo::npu::Qwen3Prefill prefill;
  // The code predictor, whose small matrices are faster on a few CPU threads
  // than on the NPU; empty without AVX-512 VNNI (slower CPU fallback).
  std::unique_ptr<CpuPredictor> cpu_predictor;

  const Tensor& Find(const std::string& name) const {
    const Tensor* t = model.store->Find(name);
    if (t == nullptr || t->dtype != DType::kBF16)
      throw std::runtime_error("Qwen3-TTS NPU: missing BF16 tensor " + name);
    return *t;
  }
  std::vector<float> Vector(const std::string& name) const {
    return Bf16Vector(Find(name));
  }
  std::vector<const Tensor*> Parts(std::initializer_list<std::string> names) {
    std::vector<const Tensor*> parts;
    for (const std::string& name : names)
      parts.push_back(&Find(name));
    return parts;
  }
  // A layer matrix: decode rows on the CPU; with `bulk`, also on BfpGemm.
  Linear Load(std::initializer_list<std::string> names, bool bulk) {
    const auto parts = Parts(names);
    Linear l;
    l.decode = MakeCpuQ8(parts);
    if (bulk)
      l.bfp = UploadBfp(engine.bfp, parts);
    return l;
  }

  // The unfused talker prefills prompts on BfpGemm (`bulk`); the predictor's
  // small matrices stay on the CPU.
  void LoadStack(Stack* s, const std::string& prefix, std::size_t count,
                 bool bulk) {
    for (std::size_t l = 0; l < count; ++l) {
      const std::string p = prefix + std::to_string(l) + ".";
      Stack::Layer layer;
      layer.qkv =
          Load({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                p + "self_attn.v_proj.weight"},
               bulk);
      layer.o = Load({p + "self_attn.o_proj.weight"}, bulk);
      layer.gate_up =
          Load({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, bulk);
      layer.down = Load({p + "mlp.down_proj.weight"}, bulk);
      layer.input_norm = Vector(p + "input_layernorm.weight");
      layer.post_norm = Vector(p + "post_attention_layernorm.weight");
      layer.q_norm = Vector(p + "self_attn.q_norm.weight");
      layer.k_norm = Vector(p + "self_attn.k_norm.weight");
      s->layers.push_back(std::move(layer));
    }
    s->Prepare();
  }

  template<typename Config>
  void OpenFused(gufo::npu::Device& on, const Config& tc) {
    using Fused = gufo::npu::Qwen3Decoder;
    if (tc.num_hidden_layers != std::uint32_t(Fused::kLayers) ||
        tc.hidden_size != std::uint32_t(Fused::kHidden) ||
        tc.num_attention_heads != std::uint32_t(Fused::kHeads) ||
        tc.num_key_value_heads != std::uint32_t(Fused::kKvHeads) ||
        tc.head_dim != std::uint32_t(Fused::kHeadDim) ||
        tc.intermediate_size != std::uint32_t(Fused::kFfn))
      return;
    if (maximum_tokens > std::size_t(Fused::kMaxCapacity)) {
      if (!on.counting())
        std::fprintf(stderr,
                     "qwen3-tts npu: %zu tokens exceed the fused talker's %d "
                     "positions; decoding on the NPU and the CPU\n",
                     maximum_tokens, Fused::kMaxCapacity);
      return;
    }
    try {
      prefill =
          gufo::npu::Qwen3Prefill::Open(on, gufo::npu::FindDesign("qwen3pre"));
      fused = Fused::Open(
          on, gufo::npu::FindDesign("qwen3dec"),
          {.capacity = std::min(int(maximum_tokens), kFirstCapacity),
           .sequences = int(kMaxSlots)});
    } catch (const gufo::npu::Error& e) {
      if (!on.counting())
        std::fprintf(stderr, "qwen3-tts npu: fused talker unavailable (%s)\n",
                     e.what());
      fused = Fused();
      prefill = gufo::npu::Qwen3Prefill();
    }
  }

  // Everything the load takes on the NPU. The weights are packed into it after.
  template<typename Config>
  void OpenPrograms(gufo::npu::Device& on, const Config& tc) {
    OpenFused(on, tc);
    if (!fused)
      engine.bfp = gufo::npu::BfpGemm::Open(
          on, gufo::npu::FindDesign("bfpgemm"), std::size_t(1900) << 20);
  }

  template<typename Config>
  void LoadFused(const Config& tc) {
    auto bf = [&](const std::string& n) {
      return reinterpret_cast<const std::uint16_t*>(Find(n).data);
    };
    for (std::uint32_t l = 0; l < tc.num_hidden_layers; ++l) {
      const std::string p = "talker.model.layers." + std::to_string(l) + ".";
      const std::vector<float> n1 = Vector(p + "input_layernorm.weight"),
                               n2 = Vector(p +
                                           "post_attention_layernorm.weight"),
                               qn = Vector(p + "self_attn.q_norm.weight"),
                               kn = Vector(p + "self_attn.k_norm.weight");
      const std::uint16_t *q = bf(p + "self_attn.q_proj.weight"),
                          *k = bf(p + "self_attn.k_proj.weight"),
                          *v = bf(p + "self_attn.v_proj.weight"),
                          *o = bf(p + "self_attn.o_proj.weight"),
                          *gate = bf(p + "mlp.gate_proj.weight"),
                          *up = bf(p + "mlp.up_proj.weight"),
                          *down = bf(p + "mlp.down_proj.weight");
      fused.SetLayer(int(l), {q, k, v, o, gate, up, down, n1.data(), n2.data(),
                              qn.data(), kn.data()});
      prefill.SetLayer(int(l), {q, k, v, o, gate, up, down, n1.data(),
                                n2.data(), qn.data(), kn.data()});
    }
    fused.SetHead(nullptr, talker.final_norm.data());
    fused.SetRopeTheta(tc.rope_theta);
    prefill.SetRopeTheta(tc.rope_theta);
  }

  // The code predictor's layers and heads in cpu_predictor, when it fits.
  template<typename Config>
  void LoadCpuPredictor(const Config& pc, std::size_t code_groups) {
    using Cpu = CpuPredictor;
    if (!Cpu::Supported() || pc.hidden_size != std::uint32_t(Cpu::kHidden) ||
        pc.intermediate_size != std::uint32_t(Cpu::kInner) ||
        pc.num_attention_heads != std::uint32_t(Cpu::kHeads) ||
        pc.num_key_value_heads != std::uint32_t(Cpu::kKvHeads) ||
        pc.head_dim != std::uint32_t(Cpu::kHeadDim) ||
        pc.vocab_size % 16 != 0 || code_groups < 2 ||
        code_groups > std::size_t(Cpu::kCapacity))
      return;
    auto bf = [&](const std::string& n) {
      return reinterpret_cast<const std::uint16_t*>(Find(n).data);
    };
    std::unique_ptr<Cpu> out;
    try {
      out = std::make_unique<Cpu>(
          int(pc.num_hidden_layers), int(code_groups) - 1, int(pc.vocab_size),
          pc.rms_norm_eps, pc.rope_theta, Cpu::kThreads);
    } catch (const std::exception& e) {
      // Usually a thread that could not start.
      std::fprintf(stderr,
                   "qwen3-tts npu: fast code predictor unavailable (%s)\n",
                   e.what());
      return;
    }
    for (std::uint32_t l = 0; l < pc.num_hidden_layers; ++l) {
      const std::string p =
          "talker.code_predictor.model.layers." + std::to_string(l) + ".";
      const std::vector<float> n1 = Vector(p + "input_layernorm.weight"),
                               n2 = Vector(p +
                                           "post_attention_layernorm.weight"),
                               qn = Vector(p + "self_attn.q_norm.weight"),
                               kn = Vector(p + "self_attn.k_norm.weight");
      out->SetLayer(
          int(l),
          {bf(p + "self_attn.q_proj.weight"), bf(p + "self_attn.k_proj.weight"),
           bf(p + "self_attn.v_proj.weight"), bf(p + "self_attn.o_proj.weight"),
           bf(p + "mlp.gate_proj.weight"), bf(p + "mlp.up_proj.weight"),
           bf(p + "mlp.down_proj.weight"), n1.data(), n2.data(), qn.data(),
           kn.data()});
    }
    for (std::size_t h = 0; h + 1 < code_groups; ++h)
      out->SetHead(int(h), bf("talker.code_predictor.lm_head." +
                              std::to_string(h) + ".weight"));
    out->SetFinalNorm(Vector("talker.code_predictor.model.norm.weight").data());
    cpu_predictor = std::move(out);
  }

  void Load(const std::string& model_root) {
    model = LoadModelDirectory(model_root);
    if (!model.ok)
      throw std::runtime_error(model.error);
    const auto& tc = model.config.talker;
    const auto& pc = model.config.code_predictor;
    auto counting = gufo::npu::Device::Counting();
    OpenPrograms(counting, tc);
    const std::uint64_t at_ready = counting.counted_bytes();
    gufo::ext::AnnounceNeed({.npu_bytes = at_ready +
                                          SpeechDecoderNpuRuntime::NpuBytes() +
                                          gufo::npu::kDriverBytes,
                             .growth_bytes = CountCacheGrowth(counting),
                             .error_bytes = gufo::ext::kCountedNeedErrorBytes});
    engine.device = gufo::npu::Device::Open();
    engine.bfp = {};
    talker.hidden = tc.hidden_size;
    talker.inner = tc.intermediate_size;
    talker.heads = tc.num_attention_heads;
    talker.kv_heads = tc.num_key_value_heads;
    talker.head_dim = tc.head_dim;
    talker.capacity = maximum_tokens;
    talker.eps = tc.rms_norm_eps;
    talker.theta = tc.rope_theta;
    talker.final_norm = Vector("talker.model.norm.weight");
    OpenPrograms(engine.device, tc);
    if (fused) {
      LoadFused(tc);
    } else {
      LoadStack(&talker, "talker.model.layers.", tc.num_hidden_layers, true);
    }
    LoadCpuPredictor(pc, tc.num_code_groups);
    predictor.hidden = pc.hidden_size;
    predictor.inner = pc.intermediate_size;
    predictor.heads = pc.num_attention_heads;
    predictor.kv_heads = pc.num_key_value_heads;
    predictor.head_dim = pc.head_dim;
    predictor.capacity = tc.num_code_groups;
    predictor.eps = pc.rms_norm_eps;
    predictor.theta = pc.rope_theta;
    predictor.final_norm = Vector("talker.code_predictor.model.norm.weight");
    if (!cpu_predictor)
      LoadStack(&predictor, "talker.code_predictor.model.layers.",
                pc.num_hidden_layers, false);
    codec_head = reinterpret_cast<const std::uint16_t*>(
        Find("talker.codec_head.weight").data);
    projection = reinterpret_cast<const std::uint16_t*>(
        Find("talker.code_predictor.small_to_mtp_projection.weight").data);
    projection_bias =
        Vector("talker.code_predictor.small_to_mtp_projection.bias");
    const auto matrix = [&](const std::string& name) {
      const Tensor& t = Find(name);
      return Bf16Matrix{reinterpret_cast<const std::uint16_t*>(t.data),
                        t.shape.at(0), t.shape.at(1)};
    };
    text_fc1 = matrix("talker.text_projection.linear_fc1.weight");
    text_fc2 = matrix("talker.text_projection.linear_fc2.weight");
    text_fc1_bias = Vector("talker.text_projection.linear_fc1.bias");
    text_fc2_bias = Vector("talker.text_projection.linear_fc2.bias");
    if (!cpu_predictor)
      for (std::uint32_t g = 0; g + 1 < tc.num_code_groups; ++g)
        predictor_heads.push_back(
            MakeCpuQ8(Parts({"talker.code_predictor.lm_head." +
                             std::to_string(g) + ".weight"})));
    text_embedding = reinterpret_cast<const std::uint16_t*>(
        Find("talker.model.text_embedding.weight").data);
    codec_embedding = reinterpret_cast<const std::uint16_t*>(
        Find("talker.model.codec_embedding.weight").data);
    for (std::uint32_t g = 0; g + 1 < tc.num_code_groups; ++g)
      predictor_embeddings.push_back(reinterpret_cast<const std::uint16_t*>(
          Find("talker.code_predictor.model.codec_embedding." +
               std::to_string(g) + ".weight")
              .data));
    ProjectTables();
  }

  // Precomputes the projected predictor input of every code.
  void ProjectTables() {
    const std::size_t th = talker.hidden, ph = predictor.hidden,
                      codes = model.config.code_predictor.vocab_size;
    std::size_t pn = 0, pk = 0;
    const std::vector<float> projection_rows = ConcatRows(
        Parts({"talker.code_predictor.small_to_mtp_projection.weight"}), &pn,
        &pk);
    const CpuQ8 quantized = QuantizeQ8(projection_rows, pn, pk);
    const std::size_t tables = predictor_embeddings.size();  // 15: 0 + 14 used
    projected.resize(tables * codes * ph);
    std::vector<float> rows(codes * th);
    for (std::size_t t = 0; t < tables; ++t) {
      const std::uint16_t* table =
          t == 0 ? codec_embedding : predictor_embeddings[t - 1];
      gufo::npu::host::Bf16ToFloat(table, rows.data(), codes * th);
      float* out = projected.data() + t * codes * ph;
      gufo::npu::host::ParallelFor(codes, 8, [&](std::size_t b, std::size_t e) {
        for (std::size_t c = b; c < e; ++c)
          quantized.Rows(rows.data() + c * th, out + c * ph, 0, ph);
      });
      for (std::size_t c = 0; c < codes; ++c)
        for (std::size_t i = 0; i < ph; ++i)
          out[c * ph + i] = Bf16(out[c * ph + i] + projection_bias[i]);
    }
  }

  // y [rows][w.n] = x [rows][w.k] times w's rows, on the CPU.
  static void Product(const Bf16Matrix& w, const float* x, std::size_t rows,
                      float* y) {
    gufo::npu::host::ParallelFor(w.n, 64, [&](std::size_t b, std::size_t e) {
      for (std::size_t r = 0; r < rows; ++r)
        gufo::npu::host::DotRowsBf16(x + r * w.k, w.data + b * w.k, e - b, w.k,
                                     y + r * w.n + b);
    });
  }

  std::vector<float> ProjectText(std::span<const std::uint32_t> ids) {
    const auto& tc = model.config.talker;
    if (ids.empty())
      return {};
    for (std::uint32_t id : ids)
      if (id >= tc.text_vocab_size)
        throw std::out_of_range("Qwen3-TTS text token is out of range");
    const std::size_t rows = ids.size(), th = tc.text_hidden_size,
                      h = tc.hidden_size;
    std::vector<float> x(rows * th), y(rows * th), out(rows * h);
    for (std::size_t r = 0; r < rows; ++r)
      gufo::npu::host::Bf16ToFloat(text_embedding + std::size_t(ids[r]) * th,
                                   x.data() + r * th, th);
    Product(text_fc1, x.data(), rows, y.data());
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t i = 0; i < th; ++i) {
        const float biased = Bf16(y[r * th + i] + text_fc1_bias[i]);
        x[r * th + i] = Bf16(biased / (1.0F + std::exp(-biased)));
      }
    Product(text_fc2, x.data(), rows, out.data());
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t i = 0; i < h; ++i)
        out[r * h + i] = Bf16(out[r * h + i] + text_fc2_bias[i]);
    return out;
  }

  std::vector<float> LookupCodec(std::span<const std::uint32_t> ids) const {
    const auto& tc = model.config.talker;
    std::vector<float> out(ids.size() * tc.hidden_size);
    for (std::size_t r = 0; r < ids.size(); ++r) {
      if (ids[r] >= tc.vocab_size)
        throw std::out_of_range("Qwen3-TTS codec token is out of range");
      gufo::npu::host::Bf16ToFloat(
          codec_embedding + std::size_t(ids[r]) * tc.hidden_size,
          out.data() + r * tc.hidden_size, tc.hidden_size);
    }
    return out;
  }

  // Sum of a frame's 16 codec embeddings, plus text when given, as
  // BatchedCodecEmbeddingSumKernel.
  void FrameEmbedding(std::span<const std::uint32_t> codes, const float* text,
                      float* out) const {
    const std::size_t h = model.config.talker.hidden_size;
    for (std::size_t d = 0; d < h; ++d) {
      float sum = 0;
      for (std::size_t g = 0; g < codes.size(); ++g) {
        const std::uint16_t* table =
            g == 0 ? codec_embedding : predictor_embeddings[g - 1];
        sum +=
            gufo::npu::host::Bf16ToFloat(table[std::size_t(codes[g]) * h + d]);
      }
      if (text != nullptr) {
        sum = Bf16(sum);
        sum += text[d];
      }
      out[d] = Bf16(sum);
    }
  }

  std::vector<float> ReferenceCodecEmbeddings(
      std::span<const std::uint32_t> codes, std::size_t frames) const {
    const auto& tc = model.config.talker;
    std::vector<float> out(frames * tc.hidden_size);
    for (std::size_t f = 0; f < frames; ++f)
      FrameEmbedding(codes.subspan(f * tc.num_code_groups, tc.num_code_groups),
                     nullptr, out.data() + f * tc.hidden_size);
    return out;
  }

  void EnsureStaticPromptEmbeddings() {
    if (!special_embeddings_cache.empty())
      return;
    const auto& config = model.config;
    const auto& tc = config.talker;
    const std::array<std::uint32_t, 3> special_ids{config.tts_bos_token_id,
                                                   config.tts_eos_token_id,
                                                   config.tts_pad_token_id};
    // Fill all three or none: the guard above tests only the first.
    std::vector<float> special = ProjectText(special_ids);
    const std::array<std::uint32_t, 1> codec_pad{tc.codec_pad_id};
    std::vector<float> pad = LookupCodec(codec_pad);
    const std::array<std::uint32_t, 1> reference_bos{tc.codec_bos_id};
    std::vector<float> bos = LookupCodec(reference_bos);
    codec_pad_embedding_cache = std::move(pad);
    reference_bos_embedding_cache = std::move(bos);
    special_embeddings_cache = std::move(special);
  }

  const std::vector<float>& GetOrBuildReferenceCodecEmbeddings(
      std::span<const std::uint32_t> codes, std::size_t frames) {
    if (ReferenceCodecCacheEntry* hit =
            MruFind(reference_codec_cache, [&](const auto& entry) {
              return entry.frames == frames &&
                     std::ranges::equal(entry.codes, codes);
            })) {
      return hit->embeddings;
    }
    const auto& config = model.config;
    const auto& tc = config.talker;
    for (std::size_t f = 0; f < frames; ++f) {
      const auto frame_codes =
          codes.subspan(f * tc.num_code_groups, tc.num_code_groups);
      for (std::size_t g = 0; g < frame_codes.size(); ++g) {
        const std::uint32_t vocabulary =
            g == 0 ? tc.vocab_size : config.code_predictor.vocab_size;
        if (frame_codes[g] >= vocabulary)
          throw std::out_of_range(
              "Qwen3-TTS reference codec token is out of range");
      }
    }
    ReferenceCodecCacheEntry entry;
    entry.frames = frames;
    entry.codes.assign(codes.begin(), codes.end());
    entry.embeddings = ReferenceCodecEmbeddings(codes, frames);
    return MruInsert(reference_codec_cache, std::move(entry),
                     kMaxCachedReferenceCodecs, kMaxCachedReferenceCodecBytes,
                     [](const ReferenceCodecCacheEntry& cached) {
                       return (cached.codes.size() * sizeof(std::uint32_t)) +
                              (cached.embeddings.size() * sizeof(float));
                     })
        .embeddings;
  }

  void RestoreKvSnapshot(const KvPrefixSnapshot& snap, std::size_t slot,
                         std::size_t copy_tokens) {
    if (fused) {
      fused.Restore(int(slot), int(copy_tokens), snap.key_bf16.data(),
                    snap.value_bf16.data(), int(snap.tokens));
      return;
    }
    const std::size_t heads = talker.layers.size() * talker.kv_heads;
    UnpackKvPrefixBf16(snap.key_bf16.data(), talker.key_cache.data(), heads,
                       talker.capacity, snap.tokens, copy_tokens,
                       talker.head_dim);
    UnpackKvPrefixBf16(snap.value_bf16.data(), talker.value_cache.data(), heads,
                       talker.capacity, snap.tokens, copy_tokens,
                       talker.head_dim);
  }

  void SaveKvSnapshot(std::size_t from,
                      std::span<const float> prompt_embeddings,
                      std::size_t valid_tokens) {
    const std::size_t snap_tokens = std::min(valid_tokens, kMaxSnapshotTokens);
    if (snap_tokens == 0)
      return;
    const std::size_t layers = model.config.talker.num_hidden_layers,
                      kvh = talker.kv_heads, cap = talker.capacity,
                      hd = talker.head_dim;
    auto slot = kv_snapshots.end();
    std::size_t best_shared = kSnapshotShareThreshold - 1;
    for (auto it = kv_snapshots.begin(); it != kv_snapshots.end(); ++it) {
      const std::size_t shared = CommonPrefixRows(
          prompt_embeddings, snap_tokens, (*it)->prompt_embeddings,
          (*it)->tokens, talker.hidden);
      if (shared > best_shared) {
        best_shared = shared;
        slot = it;
      }
    }
    if (slot != kv_snapshots.end() &&
        ((best_shared == snap_tokens && (*slot)->tokens == snap_tokens) ||
         (best_shared >= kSnapshotShareThreshold &&
          (*slot)->tokens >= best_shared &&
          best_shared < std::min(snap_tokens, (*slot)->tokens)))) {
      if (slot != kv_snapshots.begin())
        std::rotate(kv_snapshots.begin(), slot, slot + 1);
      return;
    }
    std::unique_ptr<KvPrefixSnapshot> target;
    if (slot != kv_snapshots.end()) {
      target = std::move(*slot);
      kv_snapshots.erase(slot);
    } else if (kv_snapshots.size() >= kMaxKvSnapshots) {
      target = std::move(kv_snapshots.back());
      kv_snapshots.pop_back();
    } else {
      target = std::make_unique<KvPrefixSnapshot>();
    }
    target->prompt_embeddings.assign(
        prompt_embeddings.begin(),
        prompt_embeddings.begin() +
            static_cast<std::ptrdiff_t>(snap_tokens * talker.hidden));
    target->tokens = snap_tokens;
    const std::size_t total_elems = layers * kvh * snap_tokens * hd;
    target->key_bf16.resize(total_elems);
    target->value_bf16.resize(total_elems);
    if (fused) {
      fused.Save(int(from), int(snap_tokens), target->key_bf16.data(),
                 target->value_bf16.data());
    } else {
      PackKvPrefixBf16(talker.key_cache.data(), target->key_bf16.data(),
                       layers * kvh, cap, snap_tokens, hd);
      PackKvPrefixBf16(talker.value_cache.data(), target->value_bf16.data(),
                       layers * kvh, cap, snap_tokens, hd);
    }
    kv_snapshots.insert(kv_snapshots.begin(), std::move(target));
  }

  // Makes room for `tokens` positions in slots up to `last`, keeping what the
  // slots hold.
  void Reserve(std::size_t last, std::size_t tokens) {
    if (tokens > maximum_tokens)
      throw std::length_error("Qwen3-TTS NPU context capacity exceeded");
    if (!fused)
      return;
    int sequences = fused.sequences(), capacity = fused.capacity();
    if (capacity < int(tokens)) {
      while (capacity < int(tokens))
        capacity = std::min(2 * capacity, int(maximum_tokens));
      // A larger cache is for the slots in use.
      sequences = 1;
      for (std::size_t i = 0; i < kMaxSlots; ++i)
        if (slots[i].tokens != 0)
          last = std::max(last, i);
    }
    while (sequences <= int(last))
      sequences *= 2;
    if (sequences != fused.sequences() || capacity != fused.capacity())
      ResizeCache(sequences, capacity);
  }
  // What the cache takes beyond its first size when it grows to its largest:
  // the last step holds the one of half that size too.
  std::uint64_t CountCacheGrowth(const gufo::npu::Device& counting) {
    if (!fused)
      return 0;
    const auto bytes = [&](std::size_t sequences, std::size_t capacity) {
      const std::uint64_t before = counting.counted_bytes();
      ResizeCache(int(sequences), int(capacity));
      return counting.counted_bytes() - before;
    };
    const std::size_t first = std::size_t(fused.capacity());
    if (first >= maximum_tokens)
      return 0;
    return bytes(kMaxSlots / 2, maximum_tokens) +
           bytes(kMaxSlots, maximum_tokens) - bytes(kMaxSlots, first);
  }
  void ResizeCache(int sequences, int capacity) {
    std::array<int, kMaxSlots> kept{};
    for (std::size_t i = 0; i < std::size_t(sequences); ++i)
      kept[i] = int(slots[i].tokens);
    fused.Resize(sequences, capacity, kept);
  }

  // Runs more rows of one slot; returns the last one's state.
  std::vector<float> RunTalker(std::size_t slot, const float* x,
                               std::size_t rows) {
    const std::size_t h = talker.hidden;
    std::size_t& tokens = slots[slot].tokens;
    std::vector<float> last(h);
    if (fused) {
      using Fused = gufo::npu::Qwen3Decoder;
      for (std::size_t r = 0, n = 0; r < rows; r += n) {
        n = std::min(rows - r, std::size_t(Fused::kRows));
        const Fused::Rows part{
            .sequence = int(slot), .pos = int(tokens), .count = int(n)};
        fused.Start(x + r * h, {&part, 1}, {});
        fused.Wait();
        tokens += n;
        if (r + n == rows)
          fused.Hidden(int(n) - 1, last.data());
      }
    } else {
      std::vector<float> state(x, x + rows * h);
      talker.Forward(engine, state.data(), rows, tokens);
      tokens += rows;
      last.assign(talker.norm.end() - std::ptrdiff_t(h), talker.norm.end());
    }
    return last;
  }
  // The codec logits and predictor inputs of hidden states [rows][hidden],
  // which the fused programs give before the final norm.
  void ReadTalker(std::vector<float>* states,
                  std::span<hip::TalkerPrefillOutput* const> outputs) {
    const std::size_t h = talker.hidden, rows = outputs.size(),
                      vocab = model.config.talker.vocab_size,
                      ph = predictor.hidden, width = vocab + ph;
    float* x = states->data();
    if (fused)
      gufo::npu::host::RmsNormRows(x, x, rows, h, talker.final_norm.data(),
                                   talker.eps);
    std::vector<float> out(rows * width);
    gufo::npu::host::ParallelFor(width, 256, [&](std::size_t b, std::size_t e) {
      for (const auto& [w, at, n] :
           {std::tuple(codec_head, std::size_t(0), vocab),
            std::tuple(projection, vocab, ph)}) {
        const std::size_t lo = std::max(b, at), hi = std::min(e, at + n);
        for (std::size_t r = 0; lo < hi && r < rows; ++r)
          gufo::npu::host::DotRowsBf16(x + r * h, w + (lo - at) * h, hi - lo, h,
                                       out.data() + r * width + lo);
      }
    });
    for (std::size_t r = 0; r < rows; ++r) {
      const float* y = out.data() + r * width;
      std::vector<float>&logits = outputs[r]->logits,
      &projected0 = outputs[r]->last_hidden;
      logits.resize(vocab);
      for (std::size_t i = 0; i < vocab; ++i)
        logits[i] = Bf16(y[i]);
      projected0.resize(ph);
      for (std::size_t i = 0; i < ph; ++i)
        projected0[i] = Bf16(y[vocab + i] + projection_bias[i]);
    }
  }

  // A row's cache entries depend on the program behind them, so only prompts
  // that take decode passes reuse those of others: the result is that of a
  // request on its own.
  [[nodiscard]] bool RunsWhole(std::size_t tokens) const {
    return fused && tokens > kMaxFusedRows;
  }

  // Whether the request's slot still has its prompt; the outputs are then
  // those of the last time.
  bool HoldsPrompt(const hip::TalkerPrefillRequest& request) {
    Slot& slot = slots[request.slot];
    if (slot.prompt_tokens != request.tokens ||
        !std::ranges::equal(slot.prompt, request.input_embeddings))
      return false;
    slot.tokens = request.tokens;
    request.output->logits = slot.logits;
    request.output->last_hidden = slot.projected;
    return true;
  }
  // Keeps a prompt that has run for the next request.
  void HoldPrompt(const hip::TalkerPrefillRequest& request) {
    Slot& slot = slots[request.slot];
    slot.prompt.assign(request.input_embeddings.begin(),
                       request.input_embeddings.end());
    slot.logits = request.output->logits;
    slot.projected = request.output->last_hidden;
    slot.prompt_tokens = request.tokens;
  }

  // Runs prompts together on their own program, from their first rows on.
  void PrefillWhole(std::span<hip::TalkerPrefillRequest* const> requests) {
    const std::size_t h = talker.hidden, most = std::size_t(prefill.max_rows());
    std::vector<gufo::npu::Qwen3Prefill::Sequence> sequences;
    for (const auto* request : requests) {
      slots[request->slot].prompt_tokens = 0;  // until it is in
      sequences.push_back({request->input_embeddings.data(),
                           int(std::min(request->tokens, most))});
    }
    prefill.Run(sequences);
    std::vector<float> states(requests.size() * h);
    std::vector<hip::TalkerPrefillOutput*> outputs;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const hip::TalkerPrefillRequest& request = *requests[i];
      const std::size_t n = std::size_t(sequences[i].rows);
      fused.WriteKv(int(request.slot), 0, int(n),
                    [&](int layer, int head, std::uint16_t* entries) {
                      prefill.Kv(i, layer, head, int(n), entries);
                    });
      slots[request.slot].tokens = n;
      if (n == request.tokens)
        prefill.Hidden(i, int(n) - 1, states.data() + i * h);
      else  // it is alone
        states =
            RunTalker(request.slot, sequences[i].x + n * h, request.tokens - n);
      outputs.push_back(request.output);
    }
    ReadTalker(&states, outputs);
    for (const auto* request : requests)
      HoldPrompt(*request);
  }

  // Runs a prompt after the rows that it shares with an earlier one.
  void PrefillRest(const hip::TalkerPrefillRequest& request) {
    const std::size_t h = talker.hidden, tokens = request.tokens;
    const std::span<const float> prompt = request.input_embeddings;
    Slot& slot = slots[request.slot];
    const auto shared = [&](std::span<const float> other, std::size_t rows) {
      return CommonPrefixRows(prompt, tokens, other, rows, h);
    };
    std::size_t matched = RunsWhole(slot.prompt_tokens)
                              ? 0
                              : shared(slot.prompt, slot.prompt_tokens);
    const KvPrefixSnapshot* best = nullptr;
    for (const auto& snapshot : kv_snapshots) {
      const std::size_t rows =
          shared(snapshot->prompt_embeddings, snapshot->tokens);
      if (rows > matched) {
        matched = rows;
        best = snapshot.get();
      }
    }
    slot.prompt_tokens = 0;  // until it is in
    slot.tokens =
        ReusablePrefixRows(matched, tokens, fused ? 1 : kMinSuffixRows);
    if (best != nullptr && slot.tokens > 0)
      RestoreKvSnapshot(*best, request.slot, slot.tokens);
    std::vector<float> last = RunTalker(
        request.slot, prompt.data() + slot.tokens * h, tokens - slot.tokens);
    hip::TalkerPrefillOutput* const outputs[] = {request.output};
    ReadTalker(&last, outputs);
    HoldPrompt(request);
    // An optimization: a failed store leaves the prompt uncached instead of
    // failing the request.
    try {
      SaveKvSnapshot(request.slot, slot.prompt, tokens);
    } catch (const std::exception&) {
    }
  }

  // Selects a code from one sequence's predictor logits.
  std::uint32_t SelectCode(const float* logits, const SamplingOptions& sampling,
                           std::mt19937* rng) {
    candidate_scratch.clear();
    for (std::uint32_t t = 0; t < model.config.code_predictor.vocab_size; ++t)
      candidate_scratch.push_back({t, Bf16(logits[t])});
    return sampling.predictor_sample
               ? SampleCodec(candidate_scratch, sampling.predictor_top_k,
                             sampling.predictor_top_p,
                             sampling.predictor_temperature, rng)
               : SampleCodec(candidate_scratch, 0, 1.0F, 1.0F, nullptr);
  }

  // Expands each first code into its frame's 16 codes: the projected talker
  // hidden and the first code's embedding together, then one code at a time;
  // head g gives code g + 1.
  void PredictFrames(std::span<const std::span<const float>> projected0,
                     std::span<const SamplingOptions> samplings,
                     std::span<std::mt19937* const> rngs,
                     std::vector<std::vector<std::uint32_t>>* frames_out) {
    const std::size_t ph = predictor.hidden, batch = projected0.size(),
                      codes = model.config.code_predictor.vocab_size,
                      steps = model.config.talker.num_code_groups - 1;
    std::vector<float> x(2 * batch * ph), logits(batch * codes);
    for (std::size_t b = 0; b < batch; ++b) {
      std::ranges::copy(projected0[b], x.begin() + std::ptrdiff_t(2 * b * ph));
      std::copy_n(projected.data() + std::size_t((*frames_out)[b][0]) * ph, ph,
                  x.begin() + std::ptrdiff_t((2 * b + 1) * ph));
    }
    const auto expand = [&] {
      for (std::size_t g = 0; g < steps; ++g) {
        const std::size_t rows = g == 0 ? 2 : 1, position = g == 0 ? 0 : g + 1;
        if (cpu_predictor) {
          cpu_predictor->Run(x.data(), int(batch), int(rows), int(position),
                             int(g), logits.data());
        } else {
          predictor.Forward(engine, x.data(), rows, position);
          Gemv(predictor_heads[g], predictor.norm.data() + (rows - 1) * ph, 1,
               logits.data());
        }
        for (std::size_t b = 0; b < batch; ++b) {
          const std::uint32_t code =
              SelectCode(logits.data() + b * codes, samplings[b], rngs[b]);
          (*frames_out)[b].push_back(code);
          if (g + 1 < steps)
            std::copy_n(projected.data() + ((g + 1) * codes + code) * ph, ph,
                        x.begin() + std::ptrdiff_t(b * ph));
        }
      }
    };
    if (cpu_predictor)
      cpu_predictor->Frame(int(batch), expand);
    else
      expand();
  }
};

TalkerNpuRuntime::TalkerNpuRuntime(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
TalkerNpuRuntime::~TalkerNpuRuntime() = default;

std::unique_ptr<TalkerNpuRuntime> TalkerNpuRuntime::Create(
    const std::string& model_root, std::size_t maximum_tokens,
    std::string* error) {
  if (maximum_tokens == 0) {
    SetError(error, "Qwen3-TTS NPU talker capacity must be positive");
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->maximum_tokens = maximum_tokens;
  try {
    impl->Load(model_root);
  } catch (const std::exception& e) {
    SetError(error, std::string("Qwen3-TTS NPU talker: ") + e.what());
    return nullptr;
  }
  return std::unique_ptr<TalkerNpuRuntime>(
      new TalkerNpuRuntime(std::move(impl)));
}

bool TalkerNpuRuntime::BuildCustomVoicePrompt(
    std::span<const std::uint32_t> input_ids,
    std::span<const std::uint32_t> instruction_ids, std::string_view speaker,
    std::string_view language, hip::CustomVoicePromptOutput* output,
    std::string* error, bool dual_track, bool end_of_text) {
  return BuildConditionedPrompt(input_ids, instruction_ids, speaker, language,
                                true, dual_track, end_of_text, output, error);
}

bool TalkerNpuRuntime::BuildVoiceDesignPrompt(
    std::span<const std::uint32_t> input_ids,
    std::span<const std::uint32_t> instruction_ids, std::string_view language,
    hip::TalkerPromptOutput* output, std::string* error, bool dual_track,
    bool end_of_text) {
  return BuildConditionedPrompt(input_ids, instruction_ids, {}, language, false,
                                dual_track, end_of_text, output, error);
}

// As TalkerHipRuntime::BuildConditionedPrompt.
bool TalkerNpuRuntime::BuildConditionedPrompt(
    std::span<const std::uint32_t> input_ids,
    std::span<const std::uint32_t> instruction_ids, std::string_view speaker,
    std::string_view language, bool include_speaker, bool dual_track,
    bool end_of_text, hip::TalkerPromptOutput* output, std::string* error) {
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS prompt output must not be null");
    return false;
  }
  *output = {};
  const auto& config = impl_->model.config;
  const auto& talker = config.talker;
  if (input_ids.size() < 8) {
    SetError(error, "Qwen3-TTS assistant prompt is too short");
    return false;
  }
  try {
    std::string normalized_language = AsciiLower(language);
    if (normalized_language.empty())
      normalized_language = "auto";
    std::optional<std::uint32_t> speaker_token;
    if (include_speaker) {
      const std::string normalized_speaker = AsciiLower(speaker);
      const auto speaker_id = talker.spk_id.find(normalized_speaker);
      if (speaker_id == talker.spk_id.end())
        throw std::invalid_argument("unsupported Qwen3-TTS speaker: " +
                                    std::string(speaker));
      speaker_token = speaker_id->second;
      if (normalized_language == "chinese" || normalized_language == "auto") {
        const auto dialect = talker.spk_dialect.find(normalized_speaker);
        if (dialect != talker.spk_dialect.end() && dialect->second.has_value())
          normalized_language = *dialect->second;
      }
    }
    std::vector<std::uint32_t> codec_ids;
    if (normalized_language == "auto") {
      codec_ids = {talker.codec_nothink_id, talker.codec_think_bos_id,
                   talker.codec_think_eos_id};
    } else {
      const auto language_id =
          talker.codec_language_id.find(normalized_language);
      if (language_id == talker.codec_language_id.end())
        throw std::invalid_argument("unsupported Qwen3-TTS language: " +
                                    std::string(language));
      codec_ids = {talker.codec_think_id, talker.codec_think_bos_id,
                   language_id->second, talker.codec_think_eos_id};
    }
    if (speaker_token.has_value())
      codec_ids.push_back(*speaker_token);
    codec_ids.push_back(talker.codec_pad_id);
    codec_ids.push_back(talker.codec_bos_id);
    impl_->EnsureStaticPromptEmbeddings();
    const std::vector<float>& special = impl_->special_embeddings_cache;
    const std::size_t hidden = talker.hidden_size;
    const std::span<const float> tts_bos(special.data(), hidden);
    const std::span<const float> tts_eos(special.data() + hidden, hidden);
    const std::span<const float> tts_pad(special.data() + 2 * hidden, hidden);
    std::vector<float> instruction;
    if (!instruction_ids.empty())
      instruction = impl_->ProjectText(instruction_ids);
    const std::vector<float> role = impl_->ProjectText(input_ids.first(3));
    const std::vector<float> codec = impl_->LookupCodec(codec_ids);
    const auto text_ids = input_ids.subspan(3, input_ids.size() - 8);
    const std::vector<float> text = impl_->ProjectText(text_ids);
    const std::vector<float>& codec_pad_embedding =
        impl_->codec_pad_embedding_cache;
    const NonIclPromptInput prompt_input{
        .hidden_size = hidden,
        .instruction = instruction,
        .role = role,
        .codec = codec,
        .text = text,
        .tts_bos = tts_bos,
        .tts_eos = tts_eos,
        .tts_pad = tts_pad,
        .codec_pad = codec_pad_embedding,
    };
    if (!(dual_track ? BuildNonIclDualTrackPrompt(prompt_input, end_of_text,
                                                  output, error)
                     : BuildNonIclPrompt(prompt_input, output, error)))
      return false;
    if (output->tokens == 0 || output->tokens > impl_->maximum_tokens)
      throw std::length_error("Qwen3-TTS prompt exceeds runtime capacity");
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    *output = {};
    return false;
  }
}

// As TalkerHipRuntime::BuildVoiceClonePrompt.
bool TalkerNpuRuntime::BuildVoiceClonePrompt(
    const hip::VoiceClonePromptInput& input, hip::TalkerPromptOutput* output,
    std::string* error) {
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS prompt output must not be null");
    return false;
  }
  *output = {};
  const auto& config = impl_->model.config;
  const auto& talker = config.talker;
  if (input.input_ids.size() < 8) {
    SetError(error, "Qwen3-TTS assistant prompt is too short");
    return false;
  }
  if (input.speaker_embedding.size() != talker.hidden_size) {
    SetError(error, "Qwen3-TTS speaker embedding shape is invalid");
    return false;
  }
  if (input.icl_mode &&
      (input.reference_ids.size() < 5 || input.reference_frames == 0 ||
       input.reference_codes.size() !=
           input.reference_frames * talker.num_code_groups)) {
    SetError(error, "Qwen3-TTS reference prompt is invalid");
    return false;
  }
  try {
    std::string normalized_language = AsciiLower(input.language);
    if (normalized_language.empty())
      normalized_language = "auto";
    std::vector<std::uint32_t> codec_ids;
    if (normalized_language == "auto") {
      codec_ids = {talker.codec_nothink_id, talker.codec_think_bos_id,
                   talker.codec_think_eos_id};
    } else {
      const auto language_id =
          talker.codec_language_id.find(normalized_language);
      if (language_id == talker.codec_language_id.end())
        throw std::invalid_argument("unsupported Qwen3-TTS language: " +
                                    std::string(input.language));
      codec_ids = {talker.codec_think_id, talker.codec_think_bos_id,
                   language_id->second, talker.codec_think_eos_id};
    }
    impl_->EnsureStaticPromptEmbeddings();
    const std::vector<float>& special = impl_->special_embeddings_cache;
    const std::size_t hidden = talker.hidden_size;
    const std::span<const float> tts_bos(special.data(), hidden);
    const std::span<const float> tts_eos(special.data() + hidden, hidden);
    const std::span<const float> tts_pad(special.data() + 2 * hidden, hidden);
    const std::vector<float> role =
        impl_->ProjectText(input.input_ids.first(3));
    std::vector<float> codec = impl_->LookupCodec(codec_ids);
    codec.insert(codec.end(), input.speaker_embedding.begin(),
                 input.speaker_embedding.end());
    const std::array<std::uint32_t, 2> codec_suffix{talker.codec_pad_id,
                                                    talker.codec_bos_id};
    const std::vector<float> suffix = impl_->LookupCodec(codec_suffix);
    codec.insert(codec.end(), suffix.begin(), suffix.end());
    const auto target_ids =
        input.input_ids.subspan(3, input.input_ids.size() - 8);
    if (!input.icl_mode) {
      const std::vector<float> text = impl_->ProjectText(target_ids);
      const std::vector<float>& codec_pad_embedding =
          impl_->codec_pad_embedding_cache;
      const NonIclPromptInput prompt_input{
          .hidden_size = hidden,
          .instruction = {},
          .role = role,
          .codec = codec,
          .text = text,
          .tts_bos = tts_bos,
          .tts_eos = tts_eos,
          .tts_pad = tts_pad,
          .codec_pad = codec_pad_embedding,
      };
      if (!(input.dual_track
                ? BuildNonIclDualTrackPrompt(prompt_input, input.end_of_text,
                                             output, error)
                : BuildNonIclPrompt(prompt_input, output, error)))
        return false;
    } else {
      const auto reference_text_ids =
          input.reference_ids.subspan(3, input.reference_ids.size() - 5);
      std::vector<std::uint32_t> combined_ids(reference_text_ids.begin(),
                                              reference_text_ids.end());
      combined_ids.insert(combined_ids.end(), target_ids.begin(),
                          target_ids.end());
      const std::vector<float> combined_text = impl_->ProjectText(combined_ids);
      std::vector<float> reference_codec = impl_->reference_bos_embedding_cache;
      const std::vector<float>& frames =
          impl_->GetOrBuildReferenceCodecEmbeddings(input.reference_codes,
                                                    input.reference_frames);
      reference_codec.insert(reference_codec.end(), frames.begin(),
                             frames.end());
      const IclPromptInput prompt_input{
          .hidden_size = hidden,
          .role = role,
          .codec = codec,
          .combined_text = combined_text,
          .reference_codec = reference_codec,
          .tts_bos = tts_bos,
          .tts_eos = tts_eos,
          .tts_pad = tts_pad,
      };
      if (!BuildIclPrompt(prompt_input, output, error))
        return false;
    }
    if (output->tokens == 0 || output->tokens > impl_->maximum_tokens)
      throw std::length_error("Qwen3-TTS prompt exceeds runtime capacity");
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    *output = {};
    return false;
  }
}

bool TalkerNpuRuntime::ProjectTextTokens(
    std::span<const std::uint32_t> token_ids, std::vector<float>* embeddings,
    std::string* error) {
  return Guard(error, [&] { *embeddings = impl_->ProjectText(token_ids); });
}

std::size_t TalkerNpuRuntime::MaxSlots() const noexcept {
  // The predictor's fallback has one cache, and so has the talker's.
  return impl_->fused && impl_->cpu_predictor ? kMaxBatchSlots : 1;
}
void TalkerNpuRuntime::Expect() {
  impl_->engine.device.Wake();
}
std::size_t TalkerNpuRuntime::TalkerVocabSize() const noexcept {
  return impl_->model.config.talker.vocab_size;
}
std::size_t TalkerNpuRuntime::TalkerHiddenSize() const noexcept {
  return impl_->model.config.talker.hidden_size;
}
std::size_t TalkerNpuRuntime::TalkerCodeGroups() const noexcept {
  return impl_->model.config.talker.num_code_groups;
}
std::uint32_t TalkerNpuRuntime::TalkerEosTokenId() const noexcept {
  return impl_->model.config.talker.codec_eos_token_id;
}

std::size_t TalkerNpuRuntime::PrefillSlots(
    std::span<hip::TalkerPrefillRequest> requests,
    const std::function<bool(std::size_t)>& may_run) {
  Impl& m = *impl_;
  std::size_t last = 0, longest = 0, rows = 0;
  for (const hip::TalkerPrefillRequest& request : requests) {
    last = std::max(last, request.slot);
    longest = std::max(longest, request.tokens);
  }
  // Runs `body` for requests, which fail together; false when they must wait.
  const auto run = [&](std::span<hip::TalkerPrefillRequest* const> some,
                       std::size_t cost, const auto& body) {
    if (may_run && !may_run(cost))
      return false;
    std::string error;
    const bool ok = Guard(&error, [&] {
      m.Reserve(last, longest);  // at once for all of them
      body();
    });
    for (auto* request : some) {
      request->ok = ok;
      request->error = error;
      request->prefilled = ok ? request->tokens : 0;
    }
    rows += cost;
    return true;
  };
  std::vector<hip::TalkerPrefillRequest*> whole;
  std::vector<int> lengths;
  for (hip::TalkerPrefillRequest& request : requests) {
    if (request.tokens == 0 || request.slot >= MaxSlots() ||
        request.input_embeddings.size() != request.tokens * m.talker.hidden) {
      request.error = "Qwen3-TTS generation prompt is invalid";
    } else if (m.HoldsPrompt(request)) {
      request.prefilled = request.tokens;
      request.ok = true;
    } else if (m.RunsWhole(request.tokens)) {
      whole.push_back(&request);
      lengths.push_back(
          int(std::min(request.tokens, std::size_t(m.prefill.max_rows()))));
    } else {
      hip::TalkerPrefillRequest* const one[] = {&request};
      // Most often one decode pass, after the rows of the voice.
      if (!run(one, m.fused ? Impl::kDispatchRows : request.tokens,
               [&] { m.PrefillRest(request); }))
        return rows;
    }
  }
  for (std::size_t i = 0, n = 0; i < whole.size(); i += n) {
    n = gufo::npu::Qwen3Prefill::Together(std::span(lengths).subspan(i));
    const auto some = std::span(whole).subspan(i, n);
    const std::size_t cost =
        Impl::kDispatchRows +
        std::size_t(m.prefill.RunRows(std::span(lengths).subspan(i, n)));
    if (!run(some, cost, [&] { m.PrefillWhole(some); }))
      break;
  }
  return rows;
}

void TalkerNpuRuntime::ReleaseExtraSlots() {
  Impl& m = *impl_;
  for (std::size_t i = 1; i < m.slots.size(); ++i)
    m.slots[i] = {};
  if (!m.fused)
    return;
  // The first slot keeps its prompt for the next request.
  m.slots[0].tokens = m.slots[0].prompt_tokens;
  const int capacity = std::min(int(m.maximum_tokens), Impl::kFirstCapacity),
            sequences = int(Impl::kMaxSlots);
  if (m.fused.sequences() == sequences && m.fused.capacity() == capacity)
    return;
  if (int(m.slots[0].tokens) > capacity)
    m.slots[0] = {};
  std::string error;
  // The larger cache serves as well.
  (void)Guard(&error, [&] { m.ResizeCache(sequences, capacity); });
}

std::uint32_t TalkerNpuRuntime::SelectMainToken(
    std::span<const float> logits,
    std::span<const std::uint8_t> generated_first_codes, std::size_t step,
    const SamplingOptions& sampling, std::mt19937* rng) {
  return SelectMainCode(logits, generated_first_codes, step, TalkerEosTokenId(),
                        sampling, sampling.sample ? rng : nullptr,
                        &impl_->candidate_scratch);
}

bool TalkerNpuRuntime::PredictCodeFramesBatch(
    std::span<const std::size_t> slots,
    std::span<const std::span<const float>> talker_hiddens,
    std::span<const std::uint32_t> first_codes,
    std::span<const SamplingOptions> samplings,
    std::span<std::mt19937* const> rngs,
    std::vector<std::vector<std::uint32_t>>* frames_out, std::string* error) {
  return Guard(error, [&] {
    const auto t0 = std::chrono::steady_clock::now();
    if (slots.empty() || slots.size() > MaxSlots() ||
        talker_hiddens.size() != slots.size() ||
        first_codes.size() != slots.size() ||
        samplings.size() != slots.size() || rngs.size() != slots.size())
      throw std::invalid_argument(
          "Qwen3-TTS batched predictor arguments are invalid");
    frames_out->clear();
    for (const std::uint32_t code : first_codes) {
      if (code >= impl_->model.config.code_predictor.vocab_size)
        throw std::out_of_range("Qwen3-TTS codec token is out of range");
      frames_out->push_back({code});
    }
    impl_->PredictFrames(talker_hiddens, samplings, rngs, frames_out);
    impl_->predictor_ms += Ms(t0);
  });
}

bool TalkerNpuRuntime::DecodeCodeFramesBatch(
    std::span<const std::size_t> slots,
    std::span<const std::span<const std::uint32_t>> frames,
    std::span<const std::span<const float>> text_embeddings,
    std::vector<hip::TalkerPrefillOutput>* outputs, std::string* error,
    const std::function<void()>& meanwhile) {
  return Guard(error, [&] {
    Impl& m = *impl_;
    using Fused = gufo::npu::Qwen3Decoder;
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t h = m.talker.hidden, batch = slots.size();
    if (batch == 0 || batch > MaxSlots() || frames.size() != batch ||
        text_embeddings.size() != batch)
      throw std::invalid_argument(
          "Qwen3-TTS batched decode arguments are invalid");
    // A pass takes its rows by increasing slot.
    std::vector<std::size_t> order(batch);
    std::iota(order.begin(), order.end(), std::size_t(0));
    std::ranges::sort(order, {}, [&](std::size_t b) { return slots[b]; });
    std::vector<float> x(batch * h);
    std::array<Fused::Rows, kMaxBatchSlots> parts;
    std::size_t longest = 0;
    for (std::size_t i = 0; i < batch; ++i) {
      const std::size_t b = order[i];
      m.FrameEmbedding(frames[b], text_embeddings[b].data(), x.data() + i * h);
      parts[i] = {.sequence = int(slots[b]),
                  .pos = int(m.slots[slots[b]].tokens)};
      longest = std::max(longest, m.slots[slots[b]].tokens);
    }
    m.Reserve(slots[order.back()], longest + 1);
    double beside = 0;
    if (m.fused) {
      const int together = m.fused.together();
      // Most often one pass.
      for (std::size_t begin = 0, end = 0; begin < batch; begin = end) {
        while (end < batch && parts[end].sequence / together ==
                                  parts[begin].sequence / together)
          ++end;
        m.fused.Start(x.data() + begin * h, {&parts[begin], end - begin}, {});
        if (meanwhile && begin == 0) {
          const auto t1 = std::chrono::steady_clock::now();
          meanwhile();
          beside = Ms(t1);
        }
        m.fused.Wait();
        for (std::size_t i = begin; i < end; ++i) {
          ++m.slots[slots[order[i]]].tokens;
          m.fused.Hidden(int(i - begin), x.data() + i * h);
        }
      }
    } else {
      if (meanwhile)
        meanwhile();
      x = m.RunTalker(slots[0], x.data(), 1);
    }
    outputs->resize(batch);
    std::array<hip::TalkerPrefillOutput*, kMaxBatchSlots> out{};
    for (std::size_t i = 0; i < batch; ++i)
      out[i] = &(*outputs)[order[i]];
    m.ReadTalker(&x, {out.data(), batch});
    m.talker_ms += Ms(t0);
    m.beside_ms += beside;
    m.frame_rows += batch;
    if (m.profile && ++m.frames == 32) {
      std::fprintf(stderr,
                   "qwen3_tts npu: per frame %.1f requests, predictor %.1f ms, "
                   "talker %.1f ms, beside it %.1f ms\n",
                   double(m.frame_rows) / 32, m.predictor_ms / 32,
                   m.talker_ms / 32, m.beside_ms / 32);
      m.predictor_ms = m.talker_ms = m.beside_ms = 0;
      m.frames = m.frame_rows = 0;
    }
  });
}

}  // namespace gufo::models::qwen3_tts::npu
