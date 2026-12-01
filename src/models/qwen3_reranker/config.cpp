#include "src/models/qwen3_reranker/config.hpp"

#include <fstream>
#include <sstream>

#include "src/models/qwen3_reranker/mini_json.hpp"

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
  if (!ReadFile(dir + "/config.json", &text)) {
    if (err)
      *err = "cannot read " + dir + "/config.json";
    return false;
  }
  try {
    const json::Value v = json::Parse(text);
    auto num = [&](const char* key, double dflt) {
      const json::Value* f = v.Find(key);
      return (f && f->IsNumber()) ? f->num : dflt;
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
    const json::Value* tie = v.Find("tie_word_embeddings");
    cfg->tied =
        tie != nullptr && tie->kind == json::Value::Kind::kBool ? tie->b : true;
  } catch (const std::exception& e) {
    if (err)
      *err = std::string("config.json: ") + e.what();
    return false;
  }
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
