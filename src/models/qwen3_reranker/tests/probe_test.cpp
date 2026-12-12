// CPU test: the probe claims the reranker checkpoint and nothing else.
#include "src/models/qwen3_reranker/probe.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <vector>

#include "src/models/qwen3_reranker/config.hpp"
#include "tests/fixtures/gguf_builder.hpp"

using namespace gufo::models::qwen3_reranker;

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
void WriteGguf(const fs::path& p, gufo::core::GgmlType type) {
  gufo::test_fixture::GgufBuilder builder;
  builder.AddTensor("token_embd.weight", {32, 1}, type, 0);
  builder.AddTensor("blk.0.attn_q.weight", {32, 1}, type, 512);
  auto binary = builder.Build(1024);
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(binary.data()),
          static_cast<std::streamsize>(binary.size()));
}

const char* kConfig =
    R"({"architectures":["Qwen3ForCausalLM"],"head_dim":128,"hidden_size":1024,
"intermediate_size":3072,"num_attention_heads":16,"num_hidden_layers":28,"num_key_value_heads":8,
"rms_norm_eps":1e-06,"rope_theta":1000000,"tie_word_embeddings":true,"vocab_size":151669})";

fs::path Make(const fs::path& base, const std::string& name,
              const std::string& config, bool weights,
              const std::string& template_text, bool tokenizer = true) {
  const fs::path d = base / name;
  fs::create_directories(d);
  Write(d / "config.json", config);
  if (weights)
    Write(d / "model.safetensors", "x");
  if (tokenizer)
    Write(d / "tokenizer.json", "{}");
  if (!template_text.empty())
    Write(d / "chat_template.jinja", template_text);
  return d;
}

}  // namespace

int main() {
  const fs::path base =
      fs::temp_directory_path() /
      ("qwen3_reranker_probe_test_" + std::to_string(std::rand()));
  fs::create_directories(base);
  const std::string tmpl =
      "<|im_start|>system\nJudge whether the Document meets the requirements "
      "...";
  const auto good = Make(base, "model-a", kConfig, true, tmpl);
  Expect(ProbeQwen3Reranker(good.string()), "reranker checkpoint is claimed");
  std::string err;
  Expect(ResolveQwen3Reranker(good.string(), &err),
         "reranker artifacts resolve");

  Expect(!ProbeQwen3Reranker(
             Make(base, "plain-qwen3", kConfig, true, "").string()),
         "a plain Qwen3 language model (no reranker template) is not claimed");
  Expect(!ProbeQwen3Reranker(
             Make(base, "no-weights", kConfig, false, tmpl).string()),
         "missing model.safetensors is not claimed");
  std::string other = kConfig;
  other.replace(other.find("Qwen3ForCausalLM"), 16, "LlamaForCausalLM");
  Expect(!ProbeQwen3Reranker(Make(base, "llama", other, true, tmpl).string()),
         "other architectures are not claimed");
  Expect(!ProbeQwen3Reranker((base / "absent").string()),
         "a missing directory is not claimed");

  std::string big = kConfig;
  big.replace(big.find("1024"), 4, "2560");
  const auto b4 = Make(base, "qwen3-reranker-4b", big, true, tmpl);
  Expect(ProbeQwen3Reranker(b4.string()),
         "a larger Qwen3 reranker is probed as a reranker");
  Expect(!ResolveQwen3Reranker(b4.string(), &err) && !err.empty(),
         "but resolve reports the unsupported shape");
  const auto nt = Make(base, "no-tokenizer", kConfig, true, tmpl, false);
  Expect(!ResolveQwen3Reranker(nt.string(), &err),
         "resolve reports a missing tokenizer.json");
  const auto gg = Make(base, "q8-gguf", kConfig, false, tmpl);
  WriteGguf(gg / kQ8GgufFile, gufo::core::GgmlType::kQ8_0);
  Expect(ProbeQwen3Reranker(gg.string()),
         "a directory with the Q8 GGUF instead of model.safetensors is "
         "claimed");
  Expect(ResolveQwen3Reranker(gg.string(), &err), "Q8 GGUF artifacts resolve");
  {
    std::string format, artifact, derr;
    Expect(DescribeWeights(gg.string(), &format, &artifact, &derr) &&
               format == "q8_0",
           "a gguf-only directory reports the quantized format");
  }
  {
    // The label is the file's own linear type, not a constant: an F32 file
    // reports f32, and the Q8 check refuses it naming the type it found.
    Expect(GgmlTypeLabel(gufo::core::GgmlType::kQ8_0) == "q8_0",
           "the Q8_0 label is q8_0");
    Expect(GgmlTypeLabel(gufo::core::GgmlType::kF32) == "f32",
           "the F32 label is f32");
    const auto f32dir = Make(base, "f32-gguf", kConfig, false, tmpl);
    WriteGguf(f32dir / kQ8GgufFile, gufo::core::GgmlType::kF32);
    std::string format, artifact, derr;
    Expect(DescribeWeights(f32dir.string(), &format, &artifact, &derr) &&
               format == "f32",
           "a gguf-only directory reports the file's own type, not q8_0");
    std::string open_err;
    auto q8_reader = gufo::core::GgufReader::OpenFile(
        (gg / kQ8GgufFile).string(), &open_err);
    auto f32_reader = gufo::core::GgufReader::OpenFile(
        (f32dir / kQ8GgufFile).string(), &open_err);
    Expect(q8_reader != nullptr && f32_reader != nullptr,
           "synthetic Q8 and F32 GGUFs open");
    if (q8_reader != nullptr && f32_reader != nullptr) {
      std::string why;
      Expect(CheckGgufQ8Linear(*q8_reader, "blk.0.attn_q.weight", 1, 32, &why),
             "a Q8_0 linear passes the loader check");
      Expect(
          !CheckGgufQ8Linear(*f32_reader, "blk.0.attn_q.weight", 1, 32, &why) &&
              why.find("F32") != std::string::npos,
          "a non-Q8_0 linear is refused naming the type it found");
    }
  }
  {
    std::string format, artifact, derr;
    Expect(DescribeWeights(good.string(), &format, &artifact, &derr) &&
               format == "bf16",
           "a safetensors directory reports the bf16 default");
  }
  const auto mixed = Make(base, "mixed", kConfig, true, tmpl);
  Write(mixed / kQ8GgufFile, "x");
  {
    std::string merr;
    Expect(!ResolveQwen3Reranker(mixed.string(), &merr) &&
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

  fs::remove_all(base);
  std::printf("RESULT probe_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
