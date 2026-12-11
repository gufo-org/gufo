// CPU test: the probe claims the embedding checkpoint and nothing else.
#include "src/models/qwen3_embedding/probe.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "src/models/qwen3_embedding/config.hpp"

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

fs::path MakeGgufFile(const fs::path& base, const std::string& name,
                      const std::string& config, bool pooling,
                      const std::string& gguf_name) {
  const fs::path d = Make(base, name, config, false, pooling);
  Write(d / gguf_name, "x");
  return d;
}

void PutU32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i)
    out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}

void PutU64(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i)
    out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}

void PutStr(std::vector<std::uint8_t>& out, const char* s) {
  const std::size_t n = std::strlen(s);
  PutU64(out, n);
  out.insert(out.end(), s, s + n);
}

// Minimal GGUF on disk holding only the seven block-0 linears, all of one
// GGML type, so DescribeWeights can read the precision through the real
// reader without a full checkpoint. Q8_0 tensors are [32, 32] (1088 bytes),
// F16 tensors are [32, 32] (2048 bytes); payload bytes are zeros, which the
// reader accepts (it checks sizes, not values).
void WriteMinimalGguf(const fs::path& file, std::uint32_t ggml_type) {
  const char* const roles[7] = {"attn_q",   "attn_k", "attn_v",  "attn_output",
                                "ffn_gate", "ffn_up", "ffn_down"};
  const std::uint64_t q8_dims[2] = {32, 32};
  const std::uint64_t f16_dims[2] = {32, 32};
  const bool is_q8 = (ggml_type == 8);
  const std::size_t per_tensor = is_q8 ? 1088 : 2048;
  std::vector<std::uint8_t> out;
  out.insert(out.end(), {'G', 'G', 'U', 'F'});
  PutU32(out, 3);
  PutU64(out, 7);
  PutU64(out, 0);
  for (int r = 0; r < 7; ++r) {
    const std::string name = "blk.0." + std::string(roles[r]) + ".weight";
    PutStr(out, name.c_str());
    PutU32(out, 2);
    const std::uint64_t* dims = is_q8 ? q8_dims : f16_dims;
    PutU64(out, dims[0]);
    PutU64(out, dims[1]);
    PutU32(out, ggml_type);
    PutU64(out, static_cast<std::uint64_t>(r) * per_tensor);
  }
  while (out.size() % 32 != 0)
    out.push_back(0);
  for (int r = 0; r < 7; ++r) {
    for (std::size_t i = 0; i < per_tensor; ++i)
      out.push_back(0);
  }
  std::ofstream f(file, std::ios::binary);
  f.write(reinterpret_cast<const char*>(out.data()),
          static_cast<std::streamsize>(out.size()));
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
  const auto gguf_f16 =
      MakeGgufFile(base, "model-f16", kConfig, true, kF16GgufFile);
  Expect(ProbeQwen3Embedding(gguf_f16.string()),
         "the f16 GGUF artifact with pooling markers is claimed");
  Expect(ResolveQwen3Embedding(gguf_f16.string(), &prompts, &err),
         "f16 GGUF artifacts resolve with the shared tokenizer");
  Expect(!ProbeQwen3Embedding(
             MakeGguf(base, "plain-qwen3-gguf", kConfig, false).string()),
         "a GGUF directory without pooling markers is not claimed");
  Expect(!ProbeQwen3Embedding(MakeGgufFile(base, "plain-qwen3-gguf-f16",
                                           kConfig, false, kF16GgufFile)
                                  .string()),
         "an f16 GGUF directory without pooling markers is not claimed");
  // DescribeWeights reads the precision from the GGUF bytes, not the file
  // name: minimal valid GGUFs report their own type, while a placeholder
  // without tensor metadata fails instead of guessing q8_0.
  {
    const fs::path q8dir = base / "describe-q8";
    fs::create_directories(q8dir);
    WriteMinimalGguf(q8dir / "Qwen3-Embedding-0.6B-Q8_0.gguf", 8);
    std::string format, artifact, derr;
    Expect(DescribeWeights(q8dir.string(), &format, &artifact, &derr) &&
               format == "q8_0",
           "a q8_0 gguf directory reports the quantized format");
  }
  {
    const fs::path f16dir = base / "describe-f16";
    fs::create_directories(f16dir);
    WriteMinimalGguf(f16dir / kF16GgufFile, 1);
    std::string format, artifact, derr;
    Expect(DescribeWeights(f16dir.string(), &format, &artifact, &derr) &&
               format == "f16",
           "an f16 gguf directory reports the full-precision format");
  }
  {
    std::string format, artifact, derr;
    Expect(DescribeWeights(good.string(), &format, &artifact, &derr) &&
               format == "bf16",
           "a safetensors directory reports the bf16 default");
  }
  const auto mixed = Make(base, "mixed", kConfig, true, true);
  Write(mixed / kQ8GgufFile, "x");
  {
    std::string merr;
    Expect(!ResolveQwen3Embedding(mixed.string(), nullptr, &merr) &&
               merr.find("model.safetensors") != std::string::npos &&
               merr.find(kQ8GgufFile) != std::string::npos,
           "a mixed directory fails to load naming both weight files");
  }
  {
    std::string format, artifact, derr;
    Expect(!DescribeWeights(mixed.string(), &format, &artifact, &derr) &&
               derr.find("model.safetensors") != std::string::npos &&
               derr.find(kQ8GgufFile) != std::string::npos,
           "a mixed directory reports both files in the weight error");
  }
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
