// CPU test: the probe claims the embedding checkpoint and nothing else.
#include "src/models/qwen3_embedding/probe.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace gufo::models::qwen3_embedding;

namespace fs = std::filesystem;
namespace {

int failures = 0;
void Expect(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok)
    ++failures;
}
void Write(const fs::path& p, const std::string& s) {
  std::ofstream(p, std::ios::binary) << s;
}

const char* kConfig =
    R"({"architectures":["Qwen3ForCausalLM"],"head_dim":128,"hidden_size":1024,
"intermediate_size":3072,"num_attention_heads":16,"num_hidden_layers":28,"num_key_value_heads":8,
"rms_norm_eps":1e-06,"rope_theta":1000000,"tie_word_embeddings":true,"vocab_size":151669})";

const char* kPooling =
    R"({"word_embedding_dimension":1024,"pooling_mode_lasttoken":true})";

fs::path Make(const fs::path& base, const std::string& name,
              const std::string& config, bool weights, bool pooling,
              const std::string& reranker_template = "") {
  const fs::path d = base / name;
  fs::create_directories(d);
  Write(d / "config.json", config);
  if (weights)
    Write(d / "model.safetensors", "x");
  Write(d / "tokenizer.json", "{}");
  if (pooling) {
    fs::create_directories(d / "1_Pooling");
    Write(d / "1_Pooling/config.json", kPooling);
    Write(d / "config_sentence_transformers.json",
          R"({"prompts":{"query":"Instruct: x\nQuery:"}})");
  }
  if (!reranker_template.empty())
    Write(d / "chat_template.jinja", reranker_template);
  return d;
}

// Same layout as Make but with the official-style GGUF artifact instead of
// model.safetensors.
fs::path MakeGguf(const fs::path& base, const std::string& name,
                  const std::string& config, bool pooling) {
  const fs::path d = Make(base, name, config, false, pooling);
  Write(d / "Qwen3-Embedding-0.6B-Q8_0.gguf", "x");
  return d;
}

}  // namespace

int main() {
  const fs::path base =
      fs::temp_directory_path() /
      ("qwen3_embedding_probe_test_" + std::to_string(std::rand()));
  fs::create_directories(base);
  const auto good = Make(base, "model-a", kConfig, true, true);
  Expect(ProbeQwen3Embedding(good.string()), "embedding checkpoint is claimed");
  std::map<std::string, std::string> prompts;
  std::string err;
  Expect(ResolveQwen3Embedding(good.string(), &prompts, &err),
         "embedding artifacts resolve");
  Expect(prompts.count("query") == 1, "query prompt resolves");

  Expect(!ProbeQwen3Embedding(
             Make(base, "plain-qwen3", kConfig, true, false).string()),
         "a plain Qwen3 language model (no pooling markers) is not claimed");
  Expect(!ProbeQwen3Embedding(
             Make(base, "qwen3-embedding-0.6b", kConfig, true, false).string()),
         "a name-only qwen3-embedding directory is not claimed");
  Expect(!ProbeQwen3Embedding(
             Make(base, "Qwen3-Embedding-0.6B", kConfig, true, false).string()),
         "a name-only Qwen3-Embedding directory is not claimed whatever case "
         "the name uses");
  Expect(!ProbeQwen3Embedding(
             Make(base, "no-weights", kConfig, false, true).string()),
         "missing weights are not claimed");
  const auto gguf = MakeGguf(base, "model-q8", kConfig, true);
  Expect(ProbeQwen3Embedding(gguf.string()),
         "the GGUF artifact with pooling markers is claimed");
  Expect(ResolveQwen3Embedding(gguf.string(), &prompts, &err),
         "GGUF artifacts resolve with the shared tokenizer");
  Expect(!ProbeQwen3Embedding(
             MakeGguf(base, "plain-qwen3-gguf", kConfig, false).string()),
         "a GGUF directory without pooling markers is not claimed");
  std::string other = kConfig;
  other.replace(other.find("Qwen3ForCausalLM"), 16, "LlamaForCausalLM");
  Expect(!ProbeQwen3Embedding(Make(base, "llama", other, true, true).string()),
         "other architectures are not claimed");
  Expect(!ProbeQwen3Embedding((base / "absent").string()),
         "a missing directory is not claimed");

  const std::string reranker_tmpl =
      "<|im_start|>system\nJudge whether the Document meets the requirements "
      "...";
  const auto reranker_dir =
      Make(base, "qwen3-reranker-0.6b", kConfig, true, false, reranker_tmpl);
  Expect(!ProbeQwen3Embedding(reranker_dir.string()),
         "the matching reranker checkpoint is not claimed as embedding");

  std::string big = kConfig;
  big.replace(big.find("1024"), 4, "2560");
  const auto b4 = Make(base, "qwen3-embedding-4b", big, true, true);
  Expect(!ProbeQwen3Embedding(b4.string()) ||
             !ResolveQwen3Embedding(b4.string(), nullptr, &err) || !err.empty(),
         "a larger Qwen3 embedding shape does not resolve");
  const fs::path no_tok = base / "no-tokenizer";
  fs::create_directories(no_tok);
  Write(no_tok / "config.json", kConfig);
  Write(no_tok / "model.safetensors", "x");
  fs::create_directories(no_tok / "1_Pooling");
  Write(no_tok / "1_Pooling/config.json", kPooling);
  Expect(!ResolveQwen3Embedding(no_tok.string(), nullptr, &err),
         "resolve reports a missing tokenizer.json");

  fs::remove_all(base);
  std::printf("RESULT probe_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
