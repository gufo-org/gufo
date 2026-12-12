#include "src/models/qwen3_reranker/probe.hpp"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <sstream>

#include "src/models/qwen3_reranker/config.hpp"

namespace gufo::models::qwen3_reranker {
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

constexpr char kRerankerMarker[] =
    "Judge whether the Document meets the requirements";

bool LooksLikeReranker(const fs::path& root) {
  std::string t;
  if (Slurp(root / "chat_template.jinja", &t) &&
      t.find(kRerankerMarker) != std::string::npos)
    return true;
  if (Slurp(root / "README.md", &t) &&
      t.find("# Qwen3-Reranker") != std::string::npos)
    return true;
  // Older snapshots carry no template file: the template text lives in
  // tokenizer_config.json only when it was added explicitly, so accept the
  // directory name as the last resort.
  const std::string name = root.filename().string();
  std::string lower;
  for (char c : name)
    lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return lower.find("qwen3-reranker") != std::string::npos;
}

// A quantized directory holds only the GGUF: no config.json, no
// tokenizer.json, no chat template file. The GGUF metadata must carry the
// shape and the rerank identity (rerank template, basename or pooling_type),
// or the directory is not claimed. As with the embedding, GGUF metadata does
// not encode the NFC normalizer or the plain byte-level stages; the loader
// assumes them, matching the official checkpoint.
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
  const auto rerank =
      reader->GetMetadataString("tokenizer.chat_template.rerank");
  if (rerank.has_value() &&
      rerank->find("Judge whether the Document meets the requirements") !=
          std::string_view::npos)
    return true;
  for (const auto& t :
       reader->GetMetadataStringArray("tokenizer.chat_templates")) {
    if (t == "rerank")
      return true;
  }
  const auto basename = reader->GetMetadataString("general.basename");
  if (basename.has_value()) {
    std::string lower;
    for (char c : *basename)
      lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower.find("reranker") != std::string::npos)
      return true;
    if (lower.find("embedding") != std::string::npos)
      return false;
  }
  return reader->GetMetadataUint32("qwen3.pooling_type").value_or(0) == 4;
}

}  // namespace

bool ProbeQwen3Reranker(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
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
    if (!is_qwen3)
      return false;
    // Either the official BF16 weights or a single GGUF serves; holding both
    // is an ambiguous-weights error in Resolve and the engine. The engine
    // enumerates any .gguf file, so the probe accepts any, not just the
    // pinned name.
    if (fs::exists(root / "model.safetensors"))
      return LooksLikeReranker(root);
    std::string gguf_path;
    std::string err;
    if (!FindSingleGguf(root.string(), &gguf_path, &err))
      return false;
    return LooksLikeReranker(root);
  } catch (const std::exception&) {
    return false;
  }
}

bool ResolveQwen3Reranker(std::string_view model_root, std::string* error) {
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
  if (!fs::exists(root / "config.json")) {
    if (!ProbeGgufOnly(root))
      return fail("not a Qwen3-Reranker GGUF directory in " +
                  std::string(model_root));
    ModelConfig cfg;
    std::string err;
    if (!ReadModelConfig(std::string(model_root), &cfg, &err))
      return fail(err);
    if (!SupportedShape(cfg, &err))
      return fail(err);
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
  return true;
}

}  // namespace gufo::models::qwen3_reranker
