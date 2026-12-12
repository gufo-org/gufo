#include "src/models/qwen3_reranker/config.hpp"

#include <algorithm>
#include <cctype>
#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <sstream>

#include "src/models/qwen3_reranker/q8.hpp"

namespace gufo::models::qwen3_reranker {
namespace {

bool ReadFile(const std::string& path, std::string* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

}  // namespace

bool ReadModelConfig(const std::string& dir, ModelConfig* cfg,
                     std::string* err) {
  std::string text;
  if (ReadFile(dir + "/config.json", &text)) {
    try {
      const json::Value v = json::parse(text);
      auto num = [&](const char* key, double dflt) {
        const json::Value* f = v.find(key);
        return (f != nullptr && f->is_number()) ? f->as_double() : dflt;
      };
      cfg->layers = static_cast<int>(num("num_hidden_layers", 0));
      cfg->hidden = static_cast<int>(num("hidden_size", 0));
      cfg->heads = static_cast<int>(num("num_attention_heads", 0));
      cfg->kv_heads = static_cast<int>(num("num_key_value_heads", 0));
      cfg->head_dim = static_cast<int>(num("head_dim", 0));
      cfg->inter = static_cast<int>(num("intermediate_size", 0));
      cfg->vocab = static_cast<int>(num("vocab_size", 0));
      cfg->eps = static_cast<float>(num("rms_norm_eps", 1e-6));
      cfg->rope_theta = num("rope_theta", 1e6);
      const json::Value* tie = v.find("tie_word_embeddings");
      cfg->tied = tie != nullptr && tie->is_bool() ? tie->as_bool() : true;
    } catch (const std::exception& e) {
      if (err)
        *err = std::string("config.json: ") + e.what();
      return false;
    }
    return true;
  }
  // No config.json: a quantized directory holds exactly one .gguf file whose
  // metadata carries the shape (single-component install set).
  std::string gguf;
  if (!FindSingleGguf(dir, &gguf, err))
    return false;
  return ReadModelConfigFromGguf(gguf, cfg, err);
}

bool FindSingleGguf(const std::string& dir, std::string* path,
                    std::string* err) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::directory_iterator it(dir, ec);
  if (ec) {
    if (err)
      *err = "cannot list " + dir + ": " + ec.message();
    return false;
  }
  std::vector<std::string> ggufs;
  for (const auto& e : it) {
    if (e.is_regular_file() && e.path().extension() == ".gguf")
      ggufs.push_back(e.path().string());
  }
  if (ggufs.empty()) {
    if (err)
      *err = "missing config.json (or one .gguf file) in " + dir;
    return false;
  }
  if (ggufs.size() > 1) {
    if (err)
      *err = "ambiguous weights in " + dir + " (keep one .gguf file)";
    return false;
  }
  *path = ggufs[0];
  return true;
}

bool MixedWeights(const std::string& dir, std::string* err) {
  namespace fs = std::filesystem;
  const std::string st_path = dir + "/model.safetensors";
  if (!fs::exists(st_path))
    return false;
  std::error_code ec;
  std::vector<std::string> ggufs;
  for (fs::directory_iterator it(dir, ec);
       !ec && it != fs::directory_iterator{}; it.increment(ec)) {
    if (it->is_regular_file() && it->path().extension() == ".gguf")
      ggufs.push_back(it->path().filename().string());
  }
  if (ec || ggufs.empty())
    return false;
  if (err) {
    if (ggufs.size() == 1) {
      const std::string& gguf = ggufs[0];
      *err = "ambiguous weights in " + dir +
             " (remove model.safetensors to serve " + gguf + " or remove " +
             gguf + " to serve model.safetensors)";
    } else {
      *err = "ambiguous weights in " + dir +
             " (remove model.safetensors to serve one .gguf file or remove "
             "*.gguf to serve model.safetensors)";
    }
  }
  return true;
}

bool DescribeWeights(const std::string& dir, std::string* format,
                     std::string* artifact, std::string* err) {
  std::string mixed;
  if (MixedWeights(dir, &mixed)) {
    if (err)
      *err = mixed;
    return false;
  }
  const std::string st_path = dir + "/model.safetensors";
  if (std::filesystem::exists(st_path)) {
    if (format)
      *format = "bf16";
    if (artifact)
      *artifact = st_path;
    return true;
  }
  std::string gguf;
  if (!FindSingleGguf(dir, &gguf, err))
    return false;
  // The quantized format is whatever the file actually holds, not a
  // constant: the loader only serves Q8_0 today, but the description must
  // name the file's own linear type so a requantized artifact cannot read
  // as q8_0.
  std::string open_err;
  auto reader = gufo::core::GgufReader::OpenFile(gguf, &open_err);
  if (!reader) {
    if (err)
      *err = "cannot open " + gguf + ": " + open_err;
    return false;
  }
  const gufo::core::GgufTensorInfo* anchor =
      reader->FindTensor("blk.0.attn_q.weight");
  if (anchor == nullptr)
    anchor = reader->FindTensor("token_embd.weight");
  if (anchor == nullptr) {
    if (err)
      *err = "missing tensor blk.0.attn_q.weight in " + gguf;
    return false;
  }
  if (format)
    *format = GgmlTypeLabel(anchor->type);
  if (artifact)
    *artifact = gguf;
  return true;
}

std::string GgmlTypeLabel(gufo::core::GgmlType type) {
  std::string label(gufo::core::ToString(type));
  std::transform(
      label.begin(), label.end(), label.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return label;
}

bool CheckGgufQ8Linear(const gufo::core::GgufReader& reader,
                       const std::string& name, std::uint64_t rows,
                       std::uint64_t cols, std::string* err) {
  const gufo::core::GgufTensorInfo* t = reader.FindTensor(name);
  if (t == nullptr) {
    if (err)
      *err = "missing tensor " + name;
    return false;
  }
  if (t->type != gufo::core::GgmlType::kQ8_0 ||
      !q8::IsPackedShape(t->dimensions, rows, cols) ||
      t->size_bytes != rows * q8::PackedRowBytes(cols)) {
    if (err)
      *err = "tensor " + name + " has type " +
             std::string(gufo::core::ToString(t->type)) +
             ", need Q8_0 [cols, rows] with " +
             std::to_string(rows * q8::PackedRowBytes(cols)) + " bytes";
    return false;
  }
  return true;
}

bool ReadModelConfigFromGguf(const std::string& gguf_path, ModelConfig* cfg,
                             std::string* err) {
  std::string open_err;
  auto reader = gufo::core::GgufReader::OpenFile(gguf_path, &open_err);
  if (!reader) {
    if (err)
      *err = "cannot open " + gguf_path + ": " + open_err;
    return false;
  }
  const auto arch = reader->GetMetadataString("general.architecture");
  if (arch != std::optional<std::string_view>{"qwen3"}) {
    if (err)
      *err = gguf_path + ": not a qwen3 GGUF";
    return false;
  }
  const auto u32 = [&](const char* key) {
    return reader->GetMetadataUint32(key).value_or(0);
  };
  cfg->layers = static_cast<int>(u32("qwen3.block_count"));
  cfg->hidden = static_cast<int>(u32("qwen3.embedding_length"));
  cfg->heads = static_cast<int>(u32("qwen3.attention.head_count"));
  cfg->kv_heads = static_cast<int>(u32("qwen3.attention.head_count_kv"));
  cfg->head_dim = static_cast<int>(u32("qwen3.attention.key_length"));
  cfg->inter = static_cast<int>(u32("qwen3.feed_forward_length"));
  cfg->vocab = static_cast<int>(
      reader->GetMetadataStringArray("tokenizer.ggml.tokens").size());
  cfg->eps =
      reader->GetMetadataFloat32("qwen3.attention.layer_norm_rms_epsilon")
          .value_or(1e-6F);
  cfg->rope_theta =
      reader->GetMetadataFloat32("qwen3.rope.freq_base").value_or(1e6F);
  cfg->tied = true;
  return true;
}

bool SupportedShape(const ModelConfig& c, std::string* why) {
  const bool ok =
      c.layers == 28 && c.hidden == 1024 && c.heads == 16 && c.kv_heads == 8 &&
      c.head_dim == 128 && c.inter == 3072 && c.tied &&
      c.vocab > 9693;  // the yes/no token rows (9693, 2152) must exist
  if (!ok && why)
    *why = "unsupported model shape (this build runs Qwen3-Reranker-0.6B only)";
  return ok;
}

}  // namespace gufo::models::qwen3_reranker
