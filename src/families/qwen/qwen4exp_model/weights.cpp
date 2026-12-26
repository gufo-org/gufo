#include "src/families/qwen/qwen4exp_model/weights.hpp"

#include <algorithm>
#include <initializer_list>
#include <string>
#include <utility>

#include "src/families/qwen/config/hadamard_metadata.hpp"

namespace gufo::models::qwen4exp {
namespace {

using core::GgmlType;

struct Format {
  std::uint32_t block;
  std::uint32_t bytes;
};

/// Storage geometry of the formats this runtime decodes. Unknown types get a
/// zero block, which every validation below rejects.
[[nodiscard]] Format FormatOf(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::kF32:
      return {1, 4};
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return {1, 2};
    case GgmlType::kQ8_0:
      return {32, 34};
    case GgmlType::kQ5_0:
      return {32, 22};
    case GgmlType::kQ5_1:
      return {32, 24};
    case GgmlType::kIQ4_NL:
      return {32, 18};
    case GgmlType::kQ4_K:
      return {256, 144};
    case GgmlType::kQ5_K:
      return {256, 176};
    case GgmlType::kQ6_K:
      return {256, 210};
    case GgmlType::kIQ2_XXS:
      return {256, 66};
    case GgmlType::kIQ2_XS:
      return {256, 74};
    case GgmlType::kIQ2_S:
      return {256, 82};
    case GgmlType::kIQ3_XXS:
      return {256, 98};
    case GgmlType::kIQ3_S:
      return {256, 110};
    case GgmlType::kIQ4_XS:
      return {256, 136};
    default:
      return {0, 0};
  }
}

struct Binder {
  const core::GgufReader& reader;
  std::string* error;
  bool ok{true};
  /// True while binding an MTP draft block, so a rejected tensor format can
  /// point at the --mtp-model sidecar fix instead of dead-ending.
  bool mtp_block{false};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  /// Binds `name` with the exact shape and one of the accepted formats.
  TensorRef Get(const std::string& name, std::uint64_t cols, std::uint64_t rows,
                std::uint64_t experts, std::initializer_list<GgmlType> types,
                bool required = true) {
    TensorRef t;
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      if (required) {
        Fail("missing tensor " + name);
      }
      return t;
    }
    const auto& d = info->dimensions;
    const std::uint64_t got_cols = d.size() > 0 ? d[0] : 1;
    const std::uint64_t got_rows = d.size() > 1 ? d[1] : 1;
    const std::uint64_t got_experts = d.size() > 2 ? d[2] : 1;
    if (got_cols != cols || got_rows != rows || got_experts != experts ||
        d.size() > 3) {
      Fail("tensor " + name + " has shape [" + std::to_string(got_cols) + ", " +
           std::to_string(got_rows) + ", " + std::to_string(got_experts) +
           "], expected [" + std::to_string(cols) + ", " +
           std::to_string(rows) + ", " + std::to_string(experts) + "]");
      return t;
    }
    bool type_ok = false;
    for (auto type : types) {
      type_ok = type_ok || info->type == type;
    }
    const Format format = FormatOf(info->type);
    if (!type_ok || format.block == 0 || cols % format.block != 0) {
      std::string message = "tensor " + name + " has unsupported format " +
                            std::string(core::ToString(info->type));
      if (mtp_block) {
        message +=
            " for the MTP draft block: gufo cannot run MTP drafts in "
            "this quantization. Pass --mtp-model with the model's "
            "Q8_0 MTP sidecar.";
      }
      Fail(message);
      return t;
    }
    t.data = info->data;
    t.type = info->type;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.name = info->name;
    // Locate the shard so disk readers can address the payload directly, and
    // so a payload running past its shard is caught here rather than as a
    // fault later.
    const auto regions = reader.GetMappedRegions();
    const auto address = reinterpret_cast<std::uintptr_t>(info->data);
    bool inside = false;
    for (std::uint32_t i = 0; i < regions.size(); ++i) {
      const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
      if (address >= base && address < base + regions[i].size) {
        t.shard = i;
        t.file_offset = address - base;
        inside = t.SizeBytes() <= regions[i].size - t.file_offset;
        break;
      }
    }
    if (!inside) {
      Fail("tensor " + name + " is truncated");
      return TensorRef{};
    }
    return t;
  }

  /// Rows [row0, row0 + n) of a bound two-dimensional tensor. Rows of every
  /// format here are independent blocks, so any row boundary is a valid view.
  static TensorRef Slice(const TensorRef& whole, std::uint64_t row0,
                         std::uint64_t n) {
    TensorRef t = whole;
    if (whole.empty()) {
      return t;
    }
    const std::uint64_t offset = whole.RowBytes() * row0;
    t.data = static_cast<const std::uint8_t*>(whole.data) + offset;
    t.file_offset = whole.file_offset + offset;
    t.rows = n;
    return t;
  }

  HcMixer Mixer(const std::string& prefix, const Config& c, bool with_inject) {
    HcMixer m;
    const std::uint64_t hc_dim = c.HcDim();
    // Q5_K / Q6_K (the model file's own MTP block) are re-encoded as Q8_0 at
    // upload, as is a BF16 down projection (UD-Q8_K_XL's MTP block). Q4_K
    // trunk mixers (Unsloth's UD-IQ2_XXS) are re-encoded too; a Q4_K draft
    // block is not run (#1933: the Q8_0 MTP sidecar is the supported draft).
    const std::initializer_list<GgmlType> trunk_mixer_types = {
        GgmlType::kQ8_0, GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K,
        GgmlType::kBF16, GgmlType::kF16,  GgmlType::kF32};
    const std::initializer_list<GgmlType> mtp_mixer_types = {
        GgmlType::kQ8_0, GgmlType::kQ5_K, GgmlType::kQ6_K,
        GgmlType::kBF16, GgmlType::kF16,  GgmlType::kF32};
    const auto mixer_types = mtp_block ? mtp_mixer_types : trunk_mixer_types;
    m.norm = Get(prefix + "_norm.weight", hc_dim, 1, 1, {GgmlType::kF32});
    // Newer converters write [down | inject] as one weight, since both read
    // the same normalized streams.
    if (with_inject &&
        reader.FindTensor(prefix + "_down_inject.weight") != nullptr) {
      // The inject slice is widened to F32 at upload, which has no Q4_K
      // path; the low-bit files store this weight in Q8_0.
      const TensorRef fused =
          Get(prefix + "_down_inject.weight", hc_dim,
              std::uint64_t{c.hc_low_rank} + c.hc_count, 1, mtp_mixer_types);
      m.down = Slice(fused, 0, c.hc_low_rank);
      m.inject = Slice(fused, c.hc_low_rank, c.hc_count);
    } else {
      m.down =
          Get(prefix + "_down.weight", hc_dim, c.hc_low_rank, 1, mixer_types);
      if (with_inject) {
        m.inject = Get(prefix + "_inject.weight", hc_dim, c.hc_count, 1,
                       {GgmlType::kF32, GgmlType::kQ8_0, GgmlType::kQ5_K,
                        GgmlType::kBF16});
      }
    }
    m.up = Get(prefix + "_up.weight", c.hc_low_rank, hc_dim, 1, mixer_types);
    return m;
  }

  LayerWeights Layer(const Config& c, std::uint32_t il, bool linear, bool ple,
                     bool nextn) {
    LayerWeights l;
    l.linear = linear;
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::uint64_t hidden = c.hidden_size;
    const std::uint64_t hc_dim = c.HcDim();
    // Q4_K trunk tensors (UD-IQ2_XXS) are re-encoded as Q8_0 at upload, as
    // Q5_K / Q6_K; not in the MTP draft block (#1933, see Mixer).
    const std::initializer_list<GgmlType> trunk_dense = {
        GgmlType::kQ8_0, GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K,
        GgmlType::kBF16, GgmlType::kF16,  GgmlType::kF32};
    const std::initializer_list<GgmlType> mtp_dense = {
        GgmlType::kQ8_0, GgmlType::kQ5_K, GgmlType::kQ6_K,
        GgmlType::kBF16, GgmlType::kF16,  GgmlType::kF32};
    const auto dense = mtp_block ? mtp_dense : trunk_dense;
    // BF16 routed experts (UD-Q8_K_XL ships them in its MTP block) are
    // re-encoded as Q8_0 at upload, in any layer. The IQ formats of the
    // 2-bit trunks (UD-IQ2_XXS, UD-Q2_K_XL) run as stored;
    // the draft block keeps the sidecar's formats.
    const std::initializer_list<GgmlType> trunk_experts = {
        GgmlType::kQ4_K,    GgmlType::kQ5_K,   GgmlType::kQ6_K,
        GgmlType::kQ5_1,    GgmlType::kQ8_0,   GgmlType::kBF16,
        GgmlType::kIQ2_XXS, GgmlType::kIQ2_XS, GgmlType::kIQ2_S,
        GgmlType::kIQ3_XXS, GgmlType::kIQ3_S,  GgmlType::kIQ4_XS};
    const std::initializer_list<GgmlType> mtp_experts = {
        GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K,
        GgmlType::kQ5_1, GgmlType::kQ8_0, GgmlType::kBF16};
    const auto experts = mtp_block ? mtp_experts : trunk_experts;

    l.hc_attn = Mixer(p + "hc_attn", c, true);
    l.hc_ffn = Mixer(p + "hc_ffn", c, true);

    if (linear) {
      // Newer converters write [qkv | gate] and [beta | alpha] as one weight
      // each, since both halves read the same hidden state.
      if (reader.FindTensor(p + "attn_qkv_gate.weight") != nullptr) {
        const TensorRef fused =
            Get(p + "attn_qkv_gate.weight", hidden,
                std::uint64_t{c.SsmConvChannels()} + c.SsmValueDim(), 1, dense);
        l.ssm_qkv = Slice(fused, 0, c.SsmConvChannels());
        l.ssm_gate = Slice(fused, c.SsmConvChannels(), c.SsmValueDim());
      } else {
        l.ssm_qkv =
            Get(p + "attn_qkv.weight", hidden, c.SsmConvChannels(), 1, dense);
        l.ssm_gate =
            Get(p + "attn_gate.weight", hidden, c.SsmValueDim(), 1, dense);
      }
      l.ssm_conv1d = Get(p + "ssm_conv1d.weight", c.ssm_conv_kernel,
                         c.SsmConvChannels(), 1, {GgmlType::kF32});
      const auto gate_types = {GgmlType::kF32, GgmlType::kBF16,
                               GgmlType::kQ8_0};
      if (reader.FindTensor(p + "ssm_beta_alpha.weight") != nullptr) {
        const TensorRef fused =
            Get(p + "ssm_beta_alpha.weight", hidden,
                2 * std::uint64_t{c.ssm_num_v_heads}, 1, gate_types);
        l.ssm_beta = Slice(fused, 0, c.ssm_num_v_heads);
        l.ssm_alpha = Slice(fused, c.ssm_num_v_heads, c.ssm_num_v_heads);
      } else {
        l.ssm_alpha = Get(p + "ssm_alpha.weight", hidden, c.ssm_num_v_heads, 1,
                          gate_types);
        l.ssm_beta = Get(p + "ssm_beta.weight", hidden, c.ssm_num_v_heads, 1,
                         gate_types);
      }
      l.ssm_dt =
          Get(p + "ssm_dt.bias", c.ssm_num_v_heads, 1, 1, {GgmlType::kF32});
      l.ssm_a = Get(p + "ssm_a", c.ssm_num_v_heads, 1, 1, {GgmlType::kF32});
      l.ssm_norm =
          Get(p + "ssm_norm.weight", c.ssm_head_dim, 1, 1, {GgmlType::kF32});
      l.ssm_out = Get(p + "ssm_out.weight", c.SsmValueDim(), hidden, 1, dense);
    } else {
      l.attn_q =
          Get(p + "attn_q.weight", hidden, 2 * c.AttentionQDim(), 1, dense);
      l.attn_k = Get(p + "attn_k.weight", hidden, c.AttentionKvDim(), 1, dense);
      l.attn_v = Get(p + "attn_v.weight", hidden, c.AttentionKvDim(), 1, dense);
      l.attn_out =
          Get(p + "attn_output.weight", c.AttentionQDim(), hidden, 1, dense);
      l.attn_q_norm =
          Get(p + "attn_q_norm.weight", c.head_dim, 1, 1, {GgmlType::kF32});
      l.attn_k_norm =
          Get(p + "attn_k_norm.weight", c.head_dim, 1, 1, {GgmlType::kF32});
      l.indexer_q = Get(p + "indexer.q_proj.weight", hidden,
                        c.indexer_heads * c.indexer_head_dim, 1, dense);
      l.indexer_k = Get(p + "indexer.k_proj.weight", hidden, c.indexer_head_dim,
                        1, dense);
      l.indexer_q_norm = Get(p + "indexer.q_norm.weight", c.indexer_head_dim, 1,
                             1, {GgmlType::kF32});
      l.indexer_k_norm = Get(p + "indexer.k_norm.weight", c.indexer_head_dim, 1,
                             1, {GgmlType::kF32});
    }

    if (ple) {
      const std::uint64_t ple_dim = c.PleEmbeddingDim();
      l.ple_key = Get(p + "ple_key.weight", ple_dim, hc_dim, 1, dense);
      l.ple_value = Get(p + "ple_value.weight", ple_dim, hidden, 1, dense);
      l.ple_norm_key =
          Get(p + "ple_norm_key.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_norm_query =
          Get(p + "ple_norm_query.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_norm_conv =
          Get(p + "ple_norm_conv.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_conv1d = Get(p + "ple_conv1d.weight", c.ple_conv_kernel, hc_dim, 1,
                         {GgmlType::kF32, GgmlType::kF16, GgmlType::kBF16});
    }

    l.router = Get(p + "ffn_gate_inp.weight", hidden, c.num_experts, 1,
                   {GgmlType::kF32});
    l.ffn_gate_exps = Get(p + "ffn_gate_exps.weight", hidden, c.expert_ff,
                          c.num_experts, experts);
    l.ffn_up_exps = Get(p + "ffn_up_exps.weight", hidden, c.expert_ff,
                        c.num_experts, experts);
    l.ffn_down_exps = Get(p + "ffn_down_exps.weight", c.expert_ff, hidden,
                          c.num_experts, experts);
    l.shexp_gate_inp =
        Get(p + "ffn_gate_inp_shexp.weight", hidden, 1, 1, {GgmlType::kF32});
    l.shexp_gate =
        Get(p + "ffn_gate_shexp.weight", hidden, c.shared_expert_ff, 1, dense);
    l.shexp_up =
        Get(p + "ffn_up_shexp.weight", hidden, c.shared_expert_ff, 1, dense);
    l.shexp_down =
        Get(p + "ffn_down_shexp.weight", c.shared_expert_ff, hidden, 1, dense);

    if (nextn) {
      l.nextn_enorm =
          Get(p + "nextn.enorm.weight", hidden, 1, 1, {GgmlType::kF32});
      l.nextn_hnorm =
          Get(p + "nextn.hnorm.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.nextn_eh_proj =
          Get(p + "nextn.eh_proj.weight", 2 * hidden, hidden, 1, dense);
      l.nextn_head = Mixer(p + "nextn.hc_head", c, false);
    }
    return l;
  }
};

}  // namespace

std::size_t TensorRef::RowBytes() const noexcept {
  const Format f = FormatOf(type);
  if (f.block == 0 || cols % f.block != 0) {
    return 0;
  }
  return static_cast<std::size_t>(cols / f.block) * f.bytes;
}

bool HasHadamardMetadata(const core::GgufReader& reader) {
  return std::ranges::any_of(qwen::kHadamardMetadataKeys, [&](auto key) {
    return reader.FindMetadata(key) != nullptr;
  });
}

bool HadamardFoldedOrUnreadable(const std::string& path, bool& unreadable) {
  auto reader = core::GgufReader::OpenFile(path, nullptr,
                                           {.allow_unsized_tensors = true});
  unreadable = !reader;
  return unreadable || HasHadamardMetadata(*reader);
}

std::optional<ModelWeights> ModelWeights::Bind(const core::GgufReader& reader,
                                               std::string* error_msg) {
  auto config = Config::FromGguf(reader, true, error_msg);
  if (!config.has_value()) {
    return std::nullopt;
  }
  Binder b{reader, error_msg};
  ModelWeights w;
  w.config = *config;
  w.hadamard_folded = HasHadamardMetadata(reader);
  const Config& c = w.config;

  {
    // The vocabulary is the embedding row count; no metadata key carries it.
    const auto* info = reader.FindTensor("token_embd.weight");
    if (info == nullptr || info->dimensions.size() != 2) {
      b.Fail("missing token_embd.weight");
      return std::nullopt;
    }
    w.config.vocab_size = static_cast<std::uint32_t>(info->dimensions[1]);
  }
  w.token_embd = b.Get("token_embd.weight", c.hidden_size, c.vocab_size, 1,
                       {GgmlType::kQ8_0, GgmlType::kIQ4_NL, GgmlType::kQ6_K,
                        GgmlType::kBF16, GgmlType::kF16, GgmlType::kF32});
  // Low-bit Unsloth files (UD-IQ2_XXS) store the head as Q5_K; the upload
  // re-encodes it as Q8_0 (DeviceModel CopyAsQ8_0).
  w.output = b.Get("output.weight", c.hidden_size, c.vocab_size, 1,
                   {GgmlType::kQ8_0, GgmlType::kQ5_K, GgmlType::kQ6_K,
                    GgmlType::kBF16, GgmlType::kF16, GgmlType::kF32},
                   false);
  if (w.output.empty()) {
    w.output = w.token_embd;
  }
  w.hc_head = b.Mixer("output_hc", c, false);
  if (c.ple_layer >= 0) {
    // The converter may pad the table beyond the hashed range, so take the
    // row count from the file and only check that it covers every head.
    const auto* info = reader.FindTensor("per_layer_token_embd.weight");
    const std::uint64_t rows = info != nullptr && info->dimensions.size() == 2
                                   ? info->dimensions[1]
                                   : 0;
    if (rows < c.ple_rows) {
      b.Fail("per_layer_token_embd.weight is missing or too short");
    } else {
      w.ple_table =
          b.Get("per_layer_token_embd.weight", c.ple_head_dim, rows, 1,
                {GgmlType::kIQ4_NL, GgmlType::kQ8_0, GgmlType::kBF16,
                 GgmlType::kQ5_0});
    }
  }
  w.layers.reserve(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    w.layers.push_back(
        b.Layer(c, il, c.IsLinearLayer(il), c.IsPleLayer(il), false));
  }
  if (!b.ok) {
    return std::nullopt;
  }
  return w;
}

std::optional<MtpWeights> MtpWeights::Bind(const core::GgufReader& reader,
                                           const Config& trunk,
                                           std::string* error_msg) {
  auto config = Config::FromGguf(reader, false, error_msg);
  if (!config.has_value()) {
    return std::nullopt;
  }
  Binder b{reader, error_msg};
  b.mtp_block = true;
  if (!config->MtpMatches(trunk)) {
    b.Fail(
        "MTP sidecar architecture or inference constants differ from the "
        "trunk");
    return std::nullopt;
  }
  MtpWeights m;
  m.config = *config;
  m.config.vocab_size = trunk.vocab_size;
  // The draft block is a full-attention layer at index num_layers.
  m.block = b.Layer(m.config, m.config.num_layers, false, false, true);
  if (!b.ok) {
    return std::nullopt;
  }
  return m;
}

std::size_t ExpandedQ8_0Tensors(const LayerWeights& layer) noexcept {
  std::size_t count = 0;
  for (const TensorRef* t : {&layer.hc_attn.inject, &layer.hc_ffn.inject,
                             &layer.ssm_alpha, &layer.ssm_beta}) {
    count += !t->empty() && t->type == GgmlType::kQ8_0;
  }
  return count;
}

}  // namespace gufo::models::qwen4exp
