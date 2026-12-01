#include "src/models/qwen3_reranker/probe.hpp"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "src/models/qwen3_reranker/config.hpp"
#include "src/models/qwen3_reranker/mini_json.hpp"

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

}  // namespace

bool ProbeQwen3Reranker(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
    std::string cfg;
    if (!Slurp(root / "config.json", &cfg))
      return false;
    const json::Value v = json::Parse(cfg);
    const json::Value* arch = v.Find("architectures");
    bool is_qwen3 = false;
    if (arch != nullptr && arch->IsArray()) {
      for (const auto& a : arch->arr)
        is_qwen3 = is_qwen3 || (a.IsString() && a.str == "Qwen3ForCausalLM");
    }
    if (!is_qwen3)
      return false;
    if (!fs::exists(root / "model.safetensors"))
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
  for (const char* f : {"config.json", "model.safetensors", "tokenizer.json"}) {
    if (!fs::exists(root / f))
      return fail(std::string("missing ") + f + " in " +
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
