#include "src/models/qwen3_embedding/probe.hpp"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>

#include "src/models/qwen3_embedding/config.hpp"

namespace gufo::models::qwen3_embedding {
namespace {

namespace fs = std::filesystem;

bool Slurp(const fs::path& p, std::string* out, std::size_t limit = 1 << 20) {
  std::ifstream f(p, std::ios::binary);
  if (!f)
    return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return out->size() <= limit;
}

bool HasEmbeddingArchitecture(const json::Value* arch) {
  if (arch == nullptr || !arch->is_array())
    return false;
  for (const auto& a : arch->items()) {
    if (!a.is_string())
      continue;
    std::string lower;
    for (char c : a.str())
      lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    // Scoped to Qwen: a bare "embedding" substring also matches
    // EmbeddingGemma2Model, which this probe must refuse.
    if (lower.find("embedding") != std::string::npos &&
        lower.find("qwen") != std::string::npos)
      return true;
  }
  return false;
}

bool HasWeights(const fs::path& root) {
  if (fs::exists(root / "model.safetensors"))
    return true;
  std::error_code ec;
  fs::directory_iterator it(root, ec);
  if (ec)
    return false;
  for (const auto& e : it) {
    if (e.is_regular_file() && e.path().extension() == ".gguf")
      return true;
  }
  return false;
}

bool LooksLikeEmbedding(const fs::path& root, const json::Value* arch) {
  std::string t;
  // The sentence-transformers pooling config is the strongest marker: the
  // official checkpoint sets pooling_mode_lasttoken true and every other
  // pooling mode false.
  if (Slurp(root / "1_Pooling/config.json", &t) &&
      t.find("pooling_mode_lasttoken") != std::string::npos)
    return true;
  if (Slurp(root / "config_sentence_transformers.json", &t) &&
      t.find("\"query\"") != std::string::npos)
    return true;
  if (Slurp(root / "README.md", &t) &&
      t.find("# Qwen3-Embedding") != std::string::npos)
    return true;
  // Sentence-transformers layout marker: the official checkpoint ships
  // modules.json naming its pooling stage.
  if (Slurp(root / "modules.json", &t) &&
      t.find("Pooling") != std::string::npos)
    return true;
  // An explicit embedding architecture marker counts as structural evidence.
  // The directory name never does: a plain Qwen3 language model renamed to
  // look like an embedding checkpoint must not be claimed.
  if (HasEmbeddingArchitecture(arch))
    return true;
  return false;
}

bool LooksLikeReranker(const fs::path& root) {
  std::string t;
  if (Slurp(root / "chat_template.jinja", &t) &&
      t.find("Judge whether the Document meets the requirements") !=
          std::string::npos)
    return true;
  return false;
}

}  // namespace

bool ProbeQwen3Embedding(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
    std::string cfg;
    if (!Slurp(root / "config.json", &cfg))
      return false;
    const json::Value v = json::parse(cfg);
    const json::Value* arch = v.find("architectures");
    bool is_qwen3 = false;
    if (arch != nullptr && arch->is_array()) {
      for (const auto& a : arch->items())
        is_qwen3 = is_qwen3 || (a.is_string() && a.str() == "Qwen3ForCausalLM");
    }
    // An explicit embedding architecture also satisfies the backbone check;
    // the embedding markers below still decide the claim.
    if (!is_qwen3 && !HasEmbeddingArchitecture(arch))
      return false;
    // BF16 safetensors is the default; the official Q8_0/F16 GGUF artifact
    // is the opt-in quantized path. Either one counts as weights.
    if (!HasWeights(root))
      return false;
    // The reranker shares the backbone shape; its chat template must not
    // claim an embedding directory and vice versa.
    if (LooksLikeReranker(root))
      return false;
    return LooksLikeEmbedding(root, arch);
  } catch (const std::exception&) {
    return false;
  }
}

bool ResolveQwen3Embedding(std::string_view model_root,
                           std::map<std::string, std::string>* prompts,
                           std::string* error) {
  const fs::path root{std::string(model_root)};
  auto fail = [&](const std::string& m) {
    if (error != nullptr)
      *error = m;
    return false;
  };
  for (const char* f : {"config.json", "tokenizer.json"}) {
    if (!fs::exists(root / f))
      return fail(std::string("missing ") + f + " in " +
                  std::string(model_root));
  }
  if (!HasWeights(root))
    return fail("missing model.safetensors (or one .gguf file) in " +
                std::string(model_root));
  ModelConfig cfg;
  std::string err;
  if (!ReadModelConfig(std::string(model_root), &cfg, &err))
    return fail(err);
  if (!SupportedShape(cfg, &err))
    return fail(err);
  if (prompts != nullptr) {
    prompts->clear();
    std::string text;
    if (Slurp(root / "config_sentence_transformers.json", &text)) {
      try {
        const json::Value v = json::parse(text);
        const json::Value* table = v.find("prompts");
        if (table != nullptr && table->is_object()) {
          for (const auto& [k, val] : table->members()) {
            if (val.is_string())
              prompts->emplace(k, val.str());
          }
        }
      } catch (const std::exception& e) {
        return fail(std::string("config_sentence_transformers.json: ") +
                    e.what());
      }
    }
  }
  return true;
}

}  // namespace gufo::models::qwen3_embedding
