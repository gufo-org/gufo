#include "src/models/qwen3_embedding/probe.hpp"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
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

// A quantized directory holds only the GGUF: no config.json, no
// tokenizer.json, no pooling files. The GGUF metadata must carry the shape
// and the embedding identity, or the directory is not claimed.
bool ProbeGgufOnly(const fs::path& root) {
  if (fs::exists(root / "config.json") ||
      fs::exists(root / "model.safetensors"))
    return false;
  std::string gguf_path;
  std::string err;
  if (!FindSingleGguf(root.string(), &gguf_path, &err))
    return false;
  auto reader = gufo::core::GgufReader::OpenFile(gguf_path, &err);
  if (!reader)
    return false;
  if (reader->GetMetadataString("general.architecture") !=
      std::optional<std::string_view>{"qwen3"})
    return false;
  const auto u32 = [&](const char* key) {
    return reader->GetMetadataUint32(key).value_or(0);
  };
  if (u32("qwen3.block_count") != 28 || u32("qwen3.embedding_length") != 1024 ||
      u32("qwen3.attention.head_count") != 16 ||
      u32("qwen3.attention.head_count_kv") != 8 ||
      u32("qwen3.attention.key_length") != 128 ||
      u32("qwen3.feed_forward_length") != 3072)
    return false;
  if (reader->GetMetadataStringArray("tokenizer.ggml.tokens").size() != 151669)
    return false;
  if (reader->GetMetadataString("tokenizer.ggml.pre") !=
      std::optional<std::string_view>{"qwen2"})
    return false;
  // The reranker shares the backbone and vocabulary; its GGUF carries a
  // rerank template and a different basename, and must not claim an
  // embedding directory.
  if (reader->GetMetadataString("tokenizer.chat_template.rerank").has_value())
    return false;
  const auto basename = reader->GetMetadataString("general.basename");
  if (basename.has_value()) {
    std::string lower;
    for (char c : *basename)
      lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower.find("reranker") != std::string::npos)
      return false;
    if (lower.find("embedding") != std::string::npos)
      return true;
  }
  // Without a basename, pooling_type 3 (last-token) marks the embedding;
  // the reranker uses 4. Fall through to false when neither says embedding.
  return reader->GetMetadataUint32("qwen3.pooling_type").value_or(0) == 3;
}

}  // namespace

bool ProbeQwen3Embedding(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
    // Quantized install set: exactly one .gguf file, no other files.
    if (!fs::exists(root / "config.json"))
      return ProbeGgufOnly(root);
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
    // Either the official BF16 weights or a single GGUF serves; holding both
    // is an ambiguous-weights error in Resolve and the engine. The engine
    // enumerates any .gguf file, so the probe accepts any, not just the
    // pinned name.
    if (fs::exists(root / "model.safetensors")) {
      // The reranker shares the backbone shape; its chat template must not
      // claim an embedding directory and vice versa.
      if (LooksLikeReranker(root))
        return false;
      return LooksLikeEmbedding(root, arch);
    }
    std::string gguf_path;
    std::string err;
    if (!FindSingleGguf(root.string(), &gguf_path, &err))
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
  // A directory holding both formats is a hard error, matching the engine:
  // a stale repin or a copied GGUF next to the checkpoint must not silently
  // serve one side.
  std::string mixed;
  if (MixedWeights(root.string(), &mixed))
    return fail(mixed);
  // Quantized install set: the GGUF carries weights, tokenizer and shape.
  // The sentence-transformers prompt file is not installed; the official
  // query prompt is the default when it is absent.
  if (!fs::exists(root / "config.json")) {
    if (!ProbeGgufOnly(root))
      return fail("not a Qwen3-Embedding GGUF directory in " +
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
      if (prompts->find("query") == prompts->end())
        prompts->emplace(
            "query",
            "Given a web search query, retrieve relevant passages that "
            "answer the query");
    }
    return true;
  }
  for (const char* f : {"config.json", "tokenizer.json"}) {
    if (!fs::exists(root / f))
      return fail(std::string("missing ") + f + " in " +
                  std::string(model_root));
  }
  if (!fs::exists(root / "model.safetensors")) {
    std::string gguf_path;
    std::string gguf_err;
    if (!FindSingleGguf(root.string(), &gguf_path, &gguf_err))
      return fail("missing model.safetensors (or one .gguf file) in " +
                  std::string(model_root));
  }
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
