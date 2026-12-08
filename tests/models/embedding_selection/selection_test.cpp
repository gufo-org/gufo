// CPU test: with both embedding extensions installed, each wins its own
// artifact. This is the conflict case the single-probe test cannot prove:
// the Qwen probe alone passing does not show it wins ahead of Gemma, and
// vice versa. Selection is first-probe-accepts in registration order
// (src/ext/runtime.cpp ProbeEmbeddingProvider), with embedding_gemma2
// registered before qwen3_embedding (generated extension_registry.cpp).
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "gufo/ext/embeddings.hpp"
#include "gufo/ext/registry.hpp"
#include "src/models/embedding_gemma2/probe.hpp"
#include "src/models/qwen3_embedding/probe.hpp"

void embedding_gemma2_register(gufo::ext::Registry& registry);
void qwen3_embedding_register(gufo::ext::Registry& registry);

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

const char* kQwenConfig =
    R"({"architectures":["Qwen3ForCausalLM"],"head_dim":128,"hidden_size":1024,
"intermediate_size":3072,"num_attention_heads":16,"num_hidden_layers":28,"num_key_value_heads":8,
"rms_norm_eps":1e-06,"rope_theta":1000000,"tie_word_embeddings":true,"vocab_size":151669})";
const char* kQwenPooling =
    R"({"word_embedding_dimension":1024,"pooling_mode_lasttoken":true})";

// Text-only google/embeddinggemma-2 config (matches
// tests/models/embedding_gemma2/config_test.cpp).
const char* kGemmaConfig = R"json(
{
 "architectures": ["EmbeddingGemma2Model"],
 "dtype": "bfloat16",
 "model_type": "embedding_gemma2",
 "text_config": {
  "hidden_activation": "gelu_pytorch_tanh",
  "hidden_size": 512,
  "hidden_size_per_layer_input": 512,
  "intermediate_size": 2048,
  "num_hidden_layers": 24,
  "num_attention_heads": 4,
  "embedding_dim": 768,
  "sliding_window": 512,
  "vocab_size": 262144,
  "head_dim": 256,
  "num_key_value_heads": 2,
  "rms_norm_eps": 1e-06,
  "model_type": "embedding_gemma2_text",
  "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
  "per_layer_config": {"05": {"head_dim": 512, "num_key_value_heads": 1}, "11": {"head_dim": 512, "num_key_value_heads": 1}, "17": {"head_dim": 512, "num_key_value_heads": 1}, "23": {"head_dim": 512, "num_key_value_heads": 1}},
  "rope_parameters": {"full_attention": {"rope_theta": 1000000.0, "rope_type": "default"}, "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}
 },
 "image_token_id": 258880,
 "video_token_id": 258884,
 "vision_soft_tokens_per_image": 280
}
)json";

fs::path MakeQwen(const fs::path& base, const std::string& name) {
  const fs::path d = base / name;
  fs::create_directories(d);
  Write(d / "config.json", kQwenConfig);
  Write(d / "model.safetensors", "x");
  Write(d / "tokenizer.json", "{}");
  fs::create_directories(d / "1_Pooling");
  Write(d / "1_Pooling/config.json", kQwenPooling);
  Write(d / "config_sentence_transformers.json",
        R"({"prompts":{"query":"Instruct: x\nQuery:"}})");
  return d;
}

fs::path MakeGemma(const fs::path& base, const std::string& name) {
  const fs::path d = base / name;
  fs::create_directories(d);
  Write(d / "config.json", kGemmaConfig);
  Write(d / "model.safetensors", "x");
  Write(d / "tokenizer.json", "{}");
  return d;
}

}  // namespace

int main() {
  // Register in the same order as the generated registry: embedding_gemma2
  // first, qwen3_embedding second. ProbeEmbeddingProvider asks in this
  // order and returns the first probe that accepts.
  gufo::ext::Registry registry;
  ::embedding_gemma2_register(registry);
  ::qwen3_embedding_register(registry);

  const fs::path base =
      fs::temp_directory_path() /
      ("qwen3_embedding_selection_test_" + std::to_string(std::rand()));
  fs::create_directories(base);
  const auto qwen_dir = MakeQwen(base, "qwen3-embedding-0.6b");
  const auto gemma_dir = MakeGemma(base, "embeddinggemma-2");

  const std::string qwen = qwen_dir.string();
  const std::string gemma = gemma_dir.string();

  // Direct probes: each claims its own, neither claims the other's.
  Expect(gufo::models::qwen3_embedding::ProbeQwen3Embedding(qwen),
         "qwen probe claims the qwen embedding dir");
  Expect(!gufo::models::embedding_gemma2::ProbeEmbeddingGemma2(qwen),
         "gemma probe refuses the qwen embedding dir");
  Expect(gufo::models::embedding_gemma2::ProbeEmbeddingGemma2(gemma),
         "gemma probe claims the gemma dir");
  Expect(!gufo::models::qwen3_embedding::ProbeQwen3Embedding(gemma),
         "qwen probe refuses the gemma dir");

  // Governed selection: first probe to accept wins, asked gemma then qwen.
  const auto* qwen_provider = gufo::ext::ProbeEmbeddingProvider(qwen);
  Expect(qwen_provider != nullptr && qwen_provider->id == "qwen3-embedding",
         "selection picks qwen3-embedding for the qwen dir");
  const auto* gemma_provider = gufo::ext::ProbeEmbeddingProvider(gemma);
  Expect(gemma_provider != nullptr && gemma_provider->id == "embeddinggemma-2",
         "selection picks embeddinggemma-2 for the gemma dir");

  fs::remove_all(base);
  std::printf("RESULT selection_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
