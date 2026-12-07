#include "src/families/qwen/qwen4exp_engine/dflash2_checkpoint.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/safetensors.hpp>
#include <gufo/ext/sha256.hpp>
#include <iterator>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace gufo::models::qwen4exp {
namespace {

namespace fs = std::filesystem;

[[noreturn]] void Fail(const std::string& what) {
  throw std::runtime_error(what);
}

const json::Value& Member(const json::Value& o, const char* key) {
  const json::Value* v = o.is_object() ? o.find(key) : nullptr;
  if (v == nullptr)
    Fail(std::string("config.json: missing ") + key);
  return *v;
}

int Int(const json::Value& o, const char* key) {
  const json::Value& v = Member(o, key);
  const double d = v.as_double(NAN);
  if (!v.is_number() || d != std::floor(d) || d < 0 || d > 1e9)
    Fail(std::string("config.json: ") + key + " is not a count");
  return static_cast<int>(d);
}

double Number(const json::Value& o, const char* key) {
  const json::Value& v = Member(o, key);
  if (!v.is_number())
    Fail(std::string("config.json: ") + key + " is not a number");
  return v.as_double();
}

}  // namespace

bool Dflash2MoreBits(int layer, int layers) {
  return layer < layers / 8 || layer >= 7 * layers / 8 ||
         (layer - layers / 8) % 3 == 2;
}

std::string Dflash2ArtifactIdentity(const fs::path& path,
                                    std::string_view* scheme) {
  if (!Dflash2Checkpoint::Is(path)) {
    std::string err;
    const auto reader = core::GgufReader::OpenFile(path.string(), &err);
    if (!reader)
      Fail(err);
    *scheme = core::kGgufIdentityScheme;
    return core::GgufIdentityHex(*reader);
  }
  const fs::path root = fs::is_directory(path) ? path : path.parent_path();
  const fs::path weights =
      fs::is_directory(path) ? path / "model.safetensors" : path;
  crypto::Sha256Hasher hash;
  const auto framed = [&](const std::uint8_t* data, std::size_t size) {
    const std::string length = std::to_string(size) + ":";
    hash.Update(
        {reinterpret_cast<const std::uint8_t*>(length.data()), length.size()});
    constexpr std::size_t kChunk = std::size_t{8} << 20;
    for (std::size_t o = 0; o < size; o += kChunk)
      hash.Update({data + o, std::min(kChunk, size - o)});
  };
  const std::string tag = "dflash2-checkpoint-v1";
  framed(reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size());
  for (const fs::path& file : {root / "config.json", weights}) {
    std::string err;
    const auto map = platform::ReadOnlyMappedFile::Open(file, &err);
    if (!map.valid())
      Fail("cannot map " + file.string() + ": " + err);
    framed(map.data(), map.size());
  }
  *scheme = kDflash2CheckpointIdentityScheme;
  return hash.FinishHex();
}

bool Dflash2Checkpoint::Is(const fs::path& path) {
  std::error_code ec;
  if (fs::is_directory(path, ec))
    return true;
  return path.extension() == ".safetensors";
}

const Dflash2CheckpointTensor* Dflash2Checkpoint::Find(
    std::string_view name) const {
  for (const auto& t : tensors)
    if (t.name == name)
      return &t;
  return nullptr;
}

Dflash2Checkpoint Dflash2Checkpoint::Open(const fs::path& path) {
  std::error_code ec;
  const bool dir = fs::is_directory(path, ec);
  const fs::path root = dir ? path : path.parent_path();
  Dflash2Checkpoint c;
  c.weights = dir ? root / "model.safetensors" : path;

  json::Value cfg;
  {
    std::ifstream in(root / "config.json", std::ios::binary);
    if (!in)
      Fail("cannot read " + (root / "config.json").string());
    const std::string text((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    try {
      cfg = json::parse(text);
    } catch (const std::exception& e) {
      Fail(std::string("config.json: ") + e.what());
    }
  }
  const json::Value& dc = Member(cfg, "dflash_config");
  if (const json::Value* a = cfg.find("architectures");
      a == nullptr || !a->is_array() || a->items().size() != 1 ||
      a->items()[0].get_str() != "DFlash2DraftModel")
    Fail("config.json: not a DFlash2DraftModel checkpoint");
  c.layers = Int(cfg, "num_hidden_layers");
  c.embd = Int(cfg, "hidden_size");
  c.heads = Int(cfg, "num_attention_heads");
  c.kv_heads = Int(cfg, "num_key_value_heads");
  c.ff = Int(cfg, "intermediate_size");
  c.head_dim = Int(cfg, "head_dim");
  c.vocab = Int(cfg, "vocab_size");
  c.window = Int(cfg, "sliding_window");
  c.eps = static_cast<float>(Number(cfg, "rms_norm_eps"));
  c.causal =
      cfg.find("is_causal") != nullptr && cfg.find("is_causal")->as_bool();
  {
    const json::Value* rope = cfg.find("rope_parameters");
    c.theta = static_cast<float>(rope != nullptr && rope->is_object()
                                     ? Number(*rope, "rope_theta")
                                     : Number(cfg, "rope_theta"));
  }
  if (const json::Value* dv = cfg.find("draft_vocab_size");
      dv != nullptr && dv->as_double() != c.vocab)
    Fail("config.json: a reduced draft vocabulary is not supported");
  if (const json::Value* t = cfg.find("layer_types");
      t != nullptr && t->is_array())
    for (const auto& lt : t->items())
      if (lt.get_str() != "sliding_attention")
        Fail("config.json: every layer must use sliding attention");
  c.block = Int(dc, "block_size");
  c.conv_kernel = Int(dc, "conv_kernel_size");
  c.conv_group = Int(dc, "conv_group_size");
  c.rank = Int(dc, "selector_rank");
  c.top_k = Int(dc, "selector_top_k");
  c.mask_token = Int(dc, "mask_token_id");
  if (const json::Value* s = dc.find("final_logit_softcapping");
      s != nullptr && !s->is_null())
    c.softcap = static_cast<float>(s->as_double());
  for (const char* key : {"projector_type", "attention_value_scale"})
    if (const json::Value* v = dc.find(key); v != nullptr && !v->is_null())
      Fail(std::string("config.json: unsupported dflash_config.") + key);
  if (const json::Value* v = dc.find("attention_sink_bias");
      v != nullptr && v->as_bool())
    Fail("config.json: attention sink bias is not supported");
  if (const json::Value* v = dc.find("output_multiplier");
      v != nullptr && v->as_double(1.0) != 1.0)
    Fail("config.json: an output multiplier is not supported");
  {
    const json::Value& ids = Member(dc, "target_layer_ids");
    if (!ids.is_array())
      Fail("config.json: target_layer_ids is not an array");
    for (const auto& v : ids.items()) {
      if (!v.is_number() || v.as_double() < 0)
        Fail("config.json: bad target layer");
      c.target_layers.push_back(static_cast<std::int64_t>(v.as_double()) + 1);
    }
  }

  std::string err;
  c.file = platform::ReadOnlyMappedFile::Open(c.weights, &err);
  if (!c.file.valid())
    Fail("cannot map " + c.weights.string() + ": " + err);
  safetensors::Header header;
  try {
    header = safetensors::Parse(std::span<const std::byte>(
        reinterpret_cast<const std::byte*>(c.file.data()), c.file.size()));
  } catch (const std::exception& e) {
    Fail(c.weights.string() + ": " + e.what());
  }
  std::unordered_map<std::string, const safetensors::Tensor*> by_name;
  for (const auto& t : header.tensors)
    by_name.emplace(t.name, &t);

  std::size_t used = 0;
  // `type` -1: a matrix, Q4_K or Q6_K by the recipe; 0: F32.
  auto add = [&](std::string name, const std::string& source, int type) {
    const auto it = by_name.find(source);
    if (it == by_name.end())
      Fail(c.weights.string() + ": missing tensor " + source);
    const safetensors::Tensor& t = *it->second;
    if (t.dtype != safetensors::Dtype::kBF16 || t.shape.empty())
      Fail(c.weights.string() + ": " + source + " is not a BF16 tensor");
    Dflash2CheckpointTensor out;
    out.name = std::move(name);
    out.source = source;
    // GGUF rows x cols: the last dimension is a row, the others rows.
    out.cols = t.shape.back();
    out.rows = 1;
    for (std::size_t i = 0; i + 1 < t.shape.size(); ++i)
      out.rows *= t.shape[i];
    if (type == 0) {
      out.cols *= out.rows;
      out.rows = 1;
    }
    out.type = type;
    out.bf16 = reinterpret_cast<const std::uint16_t*>(
        c.file.data() + header.payload_offset + t.begin);
    c.bf16_bytes += t.end - t.begin;
    c.tensors.push_back(std::move(out));
    ++used;
  };
  auto matrix = [&](std::string name, const std::string& source,
                    bool more_bits = false) {
    add(std::move(name), source, more_bits ? 14 : 12);
  };
  matrix("fc.weight", "fc.weight");
  add("enc.output_norm.weight", "hidden_norm.weight", 0);
  add("output_norm.weight", "norm.weight", 0);
  matrix("selector_hidden.weight",
         "candidate_selector.hidden_projection.weight");
  matrix("selector_predecessor.weight",
         "candidate_selector.predecessor_codebook");
  matrix("selector_successor.weight", "candidate_selector.successor_codebook");
  for (int i = 0; i < c.layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    const std::string b = "blk." + std::to_string(i) + ".";
    const bool more = Dflash2MoreBits(i, c.layers);
    add(b + "attn_norm.weight", p + "input_layernorm.weight", 0);
    add(b + "ffn_norm.weight", p + "post_attention_layernorm.weight", 0);
    add(b + "attn_q_norm.weight", p + "self_attn.q_norm.weight", 0);
    add(b + "attn_k_norm.weight", p + "self_attn.k_norm.weight", 0);
    matrix(b + "attn_q.weight", p + "self_attn.q_proj.weight");
    matrix(b + "attn_k.weight", p + "self_attn.k_proj.weight");
    matrix(b + "attn_v.weight", p + "self_attn.v_proj.weight", more);
    matrix(b + "attn_output.weight", p + "self_attn.o_proj.weight");
    matrix(b + "ffn_gate.weight", p + "mlp.gate_proj.weight");
    matrix(b + "ffn_up.weight", p + "mlp.up_proj.weight");
    matrix(b + "ffn_down.weight", p + "mlp.down_proj.weight", more);
    // base [side][tap][hidden]; projection rows [side][tap][group]
    add(b + "attn_conv_base", p + "attention_conv.base_kernel", 0);
    matrix(b + "attn_conv_proj.weight",
           p + "attention_conv.kernel_projection.weight");
    add(b + "ffn_conv_base", p + "mlp_conv.base_kernel", 0);
    matrix(b + "ffn_conv_proj.weight", p + "mlp_conv.kernel_projection.weight");
  }
  if (used != header.tensors.size())
    Fail(c.weights.string() + ": tensors this drafter does not use");
  for (const auto& t : c.tensors)
    if (t.type != 0 && t.cols % 256 != 0)
      Fail(c.weights.string() + ": " + t.source +
           " rows are not whole K-quant superblocks");
  return c;
}

}  // namespace gufo::models::qwen4exp
