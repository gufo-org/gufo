// CPU test: the model ids install exactly one file each. It reads the
// repository's own extension.json and models.lock.json, resolves the
// qwen3-embedding-0.6b, qwen3-embedding-0.6b-q8_0 and qwen3-embedding-0.6b-f16
// install sets, and asserts each single required --model component installs
// only its pinned file and nothing else: the tokenizer comes from the GGUF
// metadata (proven identical on the committed fixtures), so no second
// component and no --tokenizer-model option exist. It also rebuilds a BF16
// directory on disk to prove the probe still claims it.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/qwen3_embedding/config.hpp"
#include "src/models/qwen3_embedding/probe.hpp"
#include "tests/support/source_path.hpp"

using namespace gufo::models::qwen3_embedding;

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

const char* kQ8Id = "qwen3-embedding-0.6b-q8_0";
const char* kF16Id = "qwen3-embedding-0.6b-f16";
const char* kBf16Id = "qwen3-embedding-0.6b";
const char* kGgufRepo = "Qwen/Qwen3-Embedding-0.6B-GGUF";
const char* kGgufRevision = "370f27d7550e0def9b39c1f16d3fbaa13aa67728";
const char* kGgufFile = "Qwen3-Embedding-0.6B-Q8_0.gguf";
const char* kGgufSha256 =
    "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439";
const std::uint64_t kGgufSize = 639150592;
const char* kF16File = "Qwen3-Embedding-0.6B-f16.gguf";
const char* kF16Sha256 =
    "421a27e58d165478cc7acb984a688c2aa41404968b0203e7cd743ece44c54340";
const std::uint64_t kF16Size = 1197629632;
const char* kBf16Repo = "Qwen/Qwen3-Embedding-0.6B";
const char* kBf16Revision = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3";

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
  const std::string root =
      gufo::testing::SourcePath(QWEN3_EMBEDDING_SOURCE_DIR);
  const std::string manifest_text = Slurp(root + "/extension.json");
  const std::string lock_text = Slurp(root + "/models.lock.json");
  if (manifest_text.empty() || lock_text.empty()) {
    std::printf("SKIP: extension.json or models.lock.json not found under %s\n",
                root.c_str());
    return 77;
  }
  const auto manifest = gufo::json::parse(manifest_text);
  const auto lock = gufo::json::parse(lock_text);

  // All three ids exist on the same provider, each with a single required
  // --model weights component and no tokenizer component (the GGUF ids
  // carry the tokenizer in the GGUF metadata). No component anywhere may
  // declare --tokenizer-model: no serve parser declares it, so it would be
  // inert metadata.
  const auto* q8 = FindModel(manifest, kQ8Id);
  const auto* f16 = FindModel(manifest, kF16Id);
  const auto* bf16 = FindModel(manifest, kBf16Id);
  Expect(q8 != nullptr, "the Q8 model id is declared");
  Expect(f16 != nullptr, "the F16 model id is declared");
  Expect(bf16 != nullptr, "the BF16 model id is still declared");
  if (q8 == nullptr || f16 == nullptr || bf16 == nullptr) {
    std::printf("RESULT install_set_test FAIL\n");
    return 1;
  }
  for (const auto* m : {q8, f16, bf16}) {
    Expect(m->member_str("provider") == "qwen3-embedding",
           "each id serves through the embedding provider");
    const auto* comps = m->find("components");
    Expect(comps != nullptr && comps->is_array() && comps->size() == 1,
           "each id has exactly one component");
    Expect(FindComponent(*m, "tokenizer") == nullptr,
           "no id has a tokenizer component (tokenizer from GGUF or BF16 set)");
    bool inert_option = false;
    if (comps != nullptr && comps->is_array()) {
      for (const auto& c : comps->items()) {
        if (c.member_str("option") == "--tokenizer-model")
          inert_option = true;
      }
    }
    Expect(!inert_option, "no component uses --tokenizer-model");
  }
  // The quantized id installs only its own GGUF file.
  const auto* q8_components = q8->find("components");
  (void)q8_components;
  const auto* q8_weights = FindComponent(*q8, "weights");
  Expect(q8_weights != nullptr, "the Q8 id has a weights component");
  if (q8_weights != nullptr) {
    const auto* source = q8_weights->find("source");
    const auto* include = q8_weights->find("include");
    Expect(q8_weights->member_str("option") == "--model" &&
               q8_weights->member_str("install") == "required",
           "the Q8 weights install required into the model directory");
    Expect(source != nullptr && source->member_str("hf") == kGgufRepo &&
               source->member_str("revision") == kGgufRevision,
           "the Q8 weights come from the pinned Qwen revision");
    Expect(HasInclude(*q8_weights, kGgufFile),
           "the Q8 weights install the Q8 GGUF file");
    Expect(!HasInclude(*q8_weights, kF16File),
           "the Q8 weights do not install the F16 file");
    Expect(include != nullptr && include->is_array() && include->size() == 1,
           "the Q8 weights include exactly one file");
  }
  Expect(!AnySafetensors(*q8), "no Q8-id component installs model.safetensors");
  // The full-precision GGUF id installs only its own GGUF file, mirroring
  // the quantized shape: single --model weights component, no second
  // component, no --tokenizer-model option.
  const auto* f16_weights = FindComponent(*f16, "weights");
  Expect(f16_weights != nullptr, "the F16 id has a weights component");
  if (f16_weights != nullptr) {
    const auto* source = f16_weights->find("source");
    const auto* include = f16_weights->find("include");
    Expect(f16_weights->member_str("option") == "--model" &&
               f16_weights->member_str("install") == "required",
           "the F16 weights install required into the model directory");
    Expect(source != nullptr && source->member_str("hf") == kGgufRepo &&
               source->member_str("revision") == kGgufRevision,
           "the F16 weights come from the pinned Qwen revision");
    Expect(HasInclude(*f16_weights, kF16File),
           "the F16 weights install the F16 GGUF file");
    Expect(!HasInclude(*f16_weights, kGgufFile),
           "the F16 weights do not install the Q8 file");
    Expect(include != nullptr && include->is_array() && include->size() == 1,
           "the F16 weights include exactly one file");
  }
  Expect(!AnySafetensors(*f16),
         "no F16-id component installs model.safetensors");

  // The lock pins exactly those install sets: each GGUF id holds one file.
  const auto* lock_models = lock.find("models");
  const auto* lock_q8 =
      lock_models != nullptr ? lock_models->find(kQ8Id) : nullptr;
  const auto* lock_f16 =
      lock_models != nullptr ? lock_models->find(kF16Id) : nullptr;
  Expect(lock_q8 != nullptr, "the lock pins the Q8 id");
  Expect(lock_f16 != nullptr, "the lock pins the F16 id");
  if (lock_q8 != nullptr) {
    const auto* lock_weights = lock_q8->find("weights");
    const auto* files =
        lock_weights != nullptr ? lock_weights->find("files") : nullptr;
    bool gguf_pinned = false;
    bool safetensors_locked = false;
    bool f16_in_q8 = false;
    if (files != nullptr && files->is_array()) {
      Expect(files->size() == 1,
             "the locked Q8 install set holds exactly one file");
      for (const auto& f : files->items()) {
        if (f.member_str("path") == kGgufFile &&
            f.member_str("sha256") == kGgufSha256 &&
            static_cast<std::uint64_t>(f.member_size("size")) == kGgufSize)
          gguf_pinned = true;
        if (f.member_str("path") == "model.safetensors")
          safetensors_locked = true;
        if (f.member_str("path") == kF16File)
          f16_in_q8 = true;
      }
    }
    Expect(gguf_pinned, "the lock pins the Q8 GGUF by name, size and sha256");
    Expect(!f16_in_q8, "the locked Q8 install set holds no F16 file");
    const auto* lock_source =
        lock_weights != nullptr ? lock_weights->find("source") : nullptr;
    Expect(lock_source != nullptr &&
               lock_source->member_str("hf") == kGgufRepo &&
               lock_source->member_str("revision") == kGgufRevision,
           "the lock pins the Qwen repo and revision for Q8");
    Expect(lock_q8->find("tokenizer") == nullptr,
           "the lock holds no tokenizer entry for the Q8 id");
    for (const auto& f : files->items()) {
      safetensors_locked =
          safetensors_locked || f.member_str("path") == "model.safetensors";
    }
    Expect(!safetensors_locked,
           "the locked Q8 install set holds no model.safetensors");
  }
  if (lock_f16 != nullptr) {
    const auto* lock_weights = lock_f16->find("weights");
    const auto* files =
        lock_weights != nullptr ? lock_weights->find("files") : nullptr;
    bool f16_pinned = false;
    bool safetensors_locked = false;
    bool q8_in_f16 = false;
    if (files != nullptr && files->is_array()) {
      Expect(files->size() == 1,
             "the locked F16 install set holds exactly one file");
      for (const auto& f : files->items()) {
        if (f.member_str("path") == kF16File &&
            f.member_str("sha256") == kF16Sha256 &&
            static_cast<std::uint64_t>(f.member_size("size")) == kF16Size)
          f16_pinned = true;
        if (f.member_str("path") == "model.safetensors")
          safetensors_locked = true;
        if (f.member_str("path") == kGgufFile)
          q8_in_f16 = true;
      }
    }
    Expect(f16_pinned, "the lock pins the F16 GGUF by name, size and sha256");
    Expect(!q8_in_f16, "the locked F16 install set holds no Q8 file");
    const auto* lock_source =
        lock_weights != nullptr ? lock_weights->find("source") : nullptr;
    Expect(lock_source != nullptr &&
               lock_source->member_str("hf") == kGgufRepo &&
               lock_source->member_str("revision") == kGgufRevision,
           "the lock pins the Qwen repo and revision for F16");
    Expect(lock_f16->find("tokenizer") == nullptr,
           "the lock holds no tokenizer entry for the F16 id");
    for (const auto& f : files->items()) {
      safetensors_locked =
          safetensors_locked || f.member_str("path") == "model.safetensors";
    }
    Expect(!safetensors_locked,
           "the locked F16 install set holds no model.safetensors");
  }

  // The BF16 id still installs model.safetensors as required. An optional
  // second --model would fail catalog validation and sit on disk unread,
  // so it must not exist.
  {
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
  // resolves. The GGUF install sets are single GGUF files whose probe needs
  // real GGUF metadata, so placeholder files cannot prove the claim here;
  // the directory layouts are exercised by devlab with the installed models
  // instead.
  const fs::path base =
      fs::temp_directory_path() /
      ("qwen3_embedding_install_set_test_" + std::to_string(std::rand()));
  fs::create_directories(base);
  const std::string kConfig =
      R"({"architectures":["Qwen3ForCausalLM"],"head_dim":128,"hidden_size":1024,
"intermediate_size":3072,"num_attention_heads":16,"num_hidden_layers":28,"num_key_value_heads":8,
"rms_norm_eps":1e-06,"rope_theta":1000000,"tie_word_embeddings":true,"vocab_size":151669})";
  Write(base / "config.json", kConfig);
  Write(base / "tokenizer.json", "{}");
  fs::create_directories(base / "1_Pooling");
  Write(base / "1_Pooling/config.json",
        R"({"word_embedding_dimension":1024,"pooling_mode_lasttoken":true})");
  Write(base / "model.safetensors", "x");
  Expect(ProbeQwen3Embedding(base.string()), "the BF16 install set is claimed");
  std::string err;
  Expect(ResolveQwen3Embedding(base.string(), nullptr, &err),
         "the BF16 install set resolves");
  // Placeholders without GGUF metadata are claimed by neither GGUF id.
  const fs::path q8base =
      fs::temp_directory_path() /
      ("qwen3_embedding_install_set_q8_" + std::to_string(std::rand()));
  fs::create_directories(q8base);
  Write(q8base / kGgufFile, "x");
  Expect(!ProbeQwen3Embedding(q8base.string()),
         "a placeholder Q8 GGUF without metadata is not claimed");
  const fs::path f16base =
      fs::temp_directory_path() /
      ("qwen3_embedding_install_set_f16_" + std::to_string(std::rand()));
  fs::create_directories(f16base);
  Write(f16base / kF16File, "x");
  Expect(!ProbeQwen3Embedding(f16base.string()),
         "a placeholder F16 GGUF without metadata is not claimed");
  fs::remove_all(base);
  fs::remove_all(q8base);
  fs::remove_all(f16base);

  std::printf("RESULT install_set_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
