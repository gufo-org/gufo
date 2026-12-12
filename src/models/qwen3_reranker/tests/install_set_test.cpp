// CPU test: the Q8 model id installs exactly one file the loader serves as
// Q8. It reads the repository's own extension.json and models.lock.json,
// resolves the qwen3-reranker-0.6b-q8_0 install set, and asserts the single
// required --model component installs the pinned GGUF and nothing else: the
// tokenizer comes from the GGUF metadata (proven identical on the committed
// fixtures), so no second component and no --tokenizer-model option exist.
// It also pins the BF16 id to a single weights component and rebuilds a BF16
// directory on disk to prove the probe still claims it.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/qwen3_reranker/config.hpp"
#include "src/models/qwen3_reranker/probe.hpp"
#include "tests/support/source_path.hpp"

using namespace gufo::models::qwen3_reranker;

namespace fs = std::filesystem;
namespace {

int failures = 0;
void Expect(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok)
    ++failures;
}
std::string Slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
void Write(const fs::path& p, const std::string& s) {
  std::ofstream(p, std::ios::binary) << s;
}

const char* kQ8Id = "qwen3-reranker-0.6b-q8_0";
const char* kBf16Id = "qwen3-reranker-0.6b";
const char* kGgufRepo = "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF";
const char* kGgufRevision = "a02f48bb4f057028298c21fa033da2b30d7742d5";
const char* kGgufFile = "qwen3-reranker-0.6b-q8_0.gguf";
const char* kGgufSha256 =
    "22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48";
const std::uint64_t kGgufSize = 639153184;
const char* kBf16Repo = "Qwen/Qwen3-Reranker-0.6B";
const char* kBf16Revision = "e61197ed45024b0ed8a2d74b80b4d909f1255473";

const gufo::json::Value* FindModel(const gufo::json::Value& manifest,
                                   const std::string& id) {
  const auto* models = manifest.find("models");
  if (models == nullptr || !models->is_array())
    return nullptr;
  for (const auto& m : models->items()) {
    if (m.member_str("id") == id)
      return &m;
  }
  return nullptr;
}

bool HasInclude(const gufo::json::Value& component, const std::string& file) {
  const auto* include = component.find("include");
  if (include == nullptr || !include->is_array())
    return false;
  for (const auto& v : include->items()) {
    if (v.is_string() && v.str() == file)
      return true;
  }
  return false;
}

const gufo::json::Value* FindComponent(const gufo::json::Value& model,
                                       const std::string& role) {
  const auto* components = model.find("components");
  if (components == nullptr || !components->is_array())
    return nullptr;
  for (const auto& c : components->items()) {
    if (c.member_str("role") == role)
      return &c;
  }
  return nullptr;
}

bool AnySafetensors(const gufo::json::Value& model) {
  const auto* components = model.find("components");
  if (components == nullptr || !components->is_array())
    return false;
  for (const auto& c : components->items()) {
    if (HasInclude(c, "model.safetensors"))
      return true;
  }
  return false;
}

}  // namespace

int main() {
  const std::string root = gufo::testing::SourcePath(QWEN3_RERANKER_SOURCE_DIR);
  const std::string manifest_text = Slurp(root + "/extension.json");
  const std::string lock_text = Slurp(root + "/models.lock.json");
  if (manifest_text.empty() || lock_text.empty()) {
    std::printf("SKIP: extension.json or models.lock.json not found under %s\n",
                root.c_str());
    return 77;
  }
  const auto manifest = gufo::json::parse(manifest_text);
  const auto lock = gufo::json::parse(lock_text);

  // The quantized id exists on the same provider and installs the GGUF.
  const auto* q8 = FindModel(manifest, kQ8Id);
  Expect(q8 != nullptr, "the Q8 model id is declared");
  if (q8 == nullptr) {
    std::printf("RESULT install_set_test FAIL\n");
    return 1;
  }
  Expect(q8->member_str("provider") == "qwen3-reranker",
         "the Q8 id serves through the reranker provider");
  const auto* components = q8->find("components");
  Expect(components != nullptr && components->is_array() &&
             components->size() == 1,
         "the Q8 id has exactly one component");
  const auto* weights = FindComponent(*q8, "weights");
  Expect(weights != nullptr, "the Q8 id has a weights component");
  if (weights != nullptr) {
    const auto* source = weights->find("source");
    Expect(weights->member_str("option") == "--model" &&
               weights->member_str("install") == "required",
           "the Q8 weights install required into the model directory");
    Expect(source != nullptr && source->member_str("hf") == kGgufRepo &&
               source->member_str("revision") == kGgufRevision,
           "the Q8 weights come from the pinned ggml-org revision");
    Expect(HasInclude(*weights, kGgufFile),
           "the Q8 weights install the GGUF file");
  }
  Expect(FindComponent(*q8, "tokenizer") == nullptr,
         "the Q8 id has no tokenizer component (tokenizer from GGUF)");
  // No serve parser declares --tokenizer-model; Install ignores option except
  // for --model, so the string would be inert metadata. It must not appear.
  {
    bool inert_option = false;
    if (components != nullptr && components->is_array()) {
      for (const auto& c : components->items()) {
        if (c.member_str("option") == "--tokenizer-model")
          inert_option = true;
      }
    }
    Expect(!inert_option, "no component uses --tokenizer-model");
  }
  Expect(!AnySafetensors(*q8), "no Q8-id component installs model.safetensors");

  // The lock pins exactly that install set.
  const auto* lock_models = lock.find("models");
  const auto* lock_q8 =
      lock_models != nullptr ? lock_models->find(kQ8Id) : nullptr;
  Expect(lock_q8 != nullptr, "the lock pins the Q8 id");
  if (lock_q8 != nullptr) {
    const auto* lock_weights = lock_q8->find("weights");
    const auto* files =
        lock_weights != nullptr ? lock_weights->find("files") : nullptr;
    bool gguf_pinned = false;
    bool safetensors_locked = false;
    if (files != nullptr && files->is_array()) {
      for (const auto& f : files->items()) {
        if (f.member_str("path") == kGgufFile &&
            f.member_str("sha256") == kGgufSha256 &&
            static_cast<std::uint64_t>(f.member_size("size")) == kGgufSize)
          gguf_pinned = true;
        if (f.member_str("path") == "model.safetensors")
          safetensors_locked = true;
      }
    }
    Expect(gguf_pinned, "the lock pins the GGUF by name, size and sha256");
    const auto* lock_source =
        lock_weights != nullptr ? lock_weights->find("source") : nullptr;
    Expect(lock_source != nullptr &&
               lock_source->member_str("hf") == kGgufRepo &&
               lock_source->member_str("revision") == kGgufRevision,
           "the lock pins the ggml-org repo and revision");
    Expect(lock_q8->find("tokenizer") == nullptr,
           "the lock holds no tokenizer entry for the Q8 id");
    for (const auto& f : files->items()) {
      safetensors_locked =
          safetensors_locked || f.member_str("path") == "model.safetensors";
    }
    Expect(!safetensors_locked,
           "the locked Q8 install set holds no model.safetensors");
  }

  // The BF16 id is a single required --model component and still the
  // default. An optional second --model would fail catalog validation and sit
  // on disk unread, so it must not exist.
  const auto* bf16 = FindModel(manifest, kBf16Id);
  Expect(bf16 != nullptr, "the BF16 model id is still declared");
  if (bf16 != nullptr) {
    const auto* bf16_components = bf16->find("components");
    Expect(bf16_components != nullptr && bf16_components->is_array() &&
               bf16_components->size() == 1,
           "the BF16 id has exactly one component");
    const auto* bf16_weights = FindComponent(*bf16, "weights");
    const auto* source =
        bf16_weights != nullptr ? bf16_weights->find("source") : nullptr;
    Expect(bf16_weights != nullptr &&
               bf16_weights->member_str("option") == "--model" &&
               bf16_weights->member_str("install") == "required" &&
               HasInclude(*bf16_weights, "model.safetensors"),
           "the BF16 id still installs model.safetensors as required");
    Expect(source != nullptr && source->member_str("hf") == kBf16Repo &&
               source->member_str("revision") == kBf16Revision,
           "the BF16 id still pins the official checkpoint");
  }

  // A BF16 directory holding the pinned install set is claimed and
  // resolves. The Q8 install set is a single GGUF file whose probe needs real
  // GGUF metadata (12 tokenizer.* keys, including the rerank template), so a
  // placeholder file cannot prove the claim here; the Q8 directory layout is
  // exercised by devlab with the installed model instead.
  const fs::path base =
      fs::temp_directory_path() /
      ("qwen3_reranker_install_set_test_" + std::to_string(std::rand()));
  fs::create_directories(base);
  const std::string kConfig =
      R"({"architectures":["Qwen3ForCausalLM"],"head_dim":128,"hidden_size":1024,
"intermediate_size":3072,"num_attention_heads":16,"num_hidden_layers":28,"num_key_value_heads":8,
"rms_norm_eps":1e-06,"rope_theta":1000000,"tie_word_embeddings":true,"vocab_size":151669})";
  Write(base / "config.json", kConfig);
  Write(base / "tokenizer.json", "{}");
  Write(base / "chat_template.jinja",
        "<|im_start|>system\nJudge whether the Document meets the "
        "requirements ...");
  Write(base / "model.safetensors", "x");
  Expect(ProbeQwen3Reranker(base.string()), "the BF16 install set is claimed");
  std::string err;
  Expect(ResolveQwen3Reranker(base.string(), &err),
         "the BF16 install set resolves");
  // A placeholder GGUF without GGUF metadata is not claimed as Q8.
  const fs::path q8base =
      fs::temp_directory_path() /
      ("qwen3_reranker_install_set_q8_" + std::to_string(std::rand()));
  fs::create_directories(q8base);
  Write(q8base / kGgufFile, "x");
  Expect(!ProbeQwen3Reranker(q8base.string()),
         "a placeholder GGUF without metadata is not claimed");
  fs::remove_all(base);
  fs::remove_all(q8base);

  std::printf("RESULT install_set_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
