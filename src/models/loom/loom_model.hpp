// Loom package probing and the shared model handle (libloom_text_embed).
#ifndef GUFO_LOOM_MODEL_HPP_
#define GUFO_LOOM_MODEL_HPP_

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/generated/loom_constants.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/sha256.hpp>
#include <gufo/ext/text.hpp>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "loom_api.hpp"
#include "loom_lock.hpp"
#include "loom_package.hpp"

namespace gufo::loom {

namespace fs = std::filesystem;
using ext::TextRunnerToken;

inline constexpr std::uint64_t kExtentSlack = 1024;
// Retained row checkpoints, and host blocks naming them in Gufo's cache.
inline constexpr std::size_t kCheckpoints = 64;
inline constexpr std::size_t kMarkerBytes = 16;
// Marker blocks plus the cache's per-slot metadata.
inline constexpr std::size_t kHostCacheBytes = std::size_t{8} << 20;
inline constexpr std::size_t kTextBuffer = 1 << 16;

// The Loom SDK release of the linked library (a library built from an older
// copy of this repository's loom-embed does not say: no check).
#ifdef LOOM_TEXT_EMBED_HRX_LOOM
inline constexpr std::string_view kRuntimeSdk = LOOM_TEXT_EMBED_HRX_LOOM;
#else
inline constexpr std::string_view kRuntimeSdk = {};
#endif

// ---------------------------------------------------------------- probe ---

inline std::optional<fs::path> ManifestPath(std::string_view model_root) {
  std::error_code error;
  fs::path path(model_root);
  if (fs::is_directory(path, error))
    path /= "model.json";
  if (path.filename() != "model.json" || !fs::is_regular_file(path, error))
    return std::nullopt;
  return path;
}

// A Loom model card with programs and a service of kind "text".
inline bool ProbeLoomText(std::string_view model_root) {
  const auto manifest = ManifestPath(model_root);
  if (!manifest)
    return false;
  std::error_code error;
  if (fs::file_size(*manifest, error) > (std::size_t{4} << 20) || error)
    return false;
  std::ifstream in(*manifest, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), {});
  try {
    const auto card = json::parse(text);
    const auto* services = card.find("services");
    if (!card.contains("schema_version") || !card.contains("programs") ||
        services == nullptr || !services->is_object())
      return false;
    for (const auto& [name, service] : services->members()) {
      (void)name;
      if (service.is_object() && service.member_str("kind") == "text")
        return true;
    }
  } catch (const std::exception&) {
  }
  return false;
}

// ---------------------------------------------------------------- model ---

// The option that gave the draft model, for errors.
inline std::string DraftOption(const ext::TextSpeculativeConfig& speculative) {
  switch (speculative.backend) {
    case ext::TextSpeculativeBackend::kDFlash:
      return "--dflash-model";
    case ext::TextSpeculativeBackend::kDSpark:
      return "--dspark-model";
    default:
      return "--mtp-model";
  }
}

// The --speculative value that selected the backend, for errors.
inline std::string BackendName(const ext::TextSpeculativeConfig& speculative) {
  switch (speculative.backend) {
    case ext::TextSpeculativeBackend::kDFlash:
      return "dflash2";
    case ext::TextSpeculativeBackend::kDSpark:
      return "dspark";
    default:
      return "mtp";
  }
}

// One opened package; every Loom call is serialized on its mutex (recursive:
// releasing a cache entry can release a checkpoint inside a runner call; fair:
// decode epochs must not keep captures and new requests out).
class LoomModel {
public:
  // Gufo's own options size and complete the package: --sessions rows, each
  // able to reach --context (the package's context by default) at once, and
  // --mmproj or the draft model in place of the card's vision or draft file.
  // Loom opens its default device, the first AMD GPU.
  explicit LoomModel(const ext::TextRunnerOptions& options) {
    const std::string& path = options.model_path;
    const bool checkpoint_images = !options.disk_cache.directory.empty();
    std::map<std::string, package::Override> overrides;
    if (!options.vision_model_path.empty())
      overrides.emplace(
          "vision", package::Override{options.vision_model_path, "--mmproj"});
    if (!options.speculative.draft_model_path.empty())
      overrides.emplace("draft",
                        package::Override{options.speculative.draft_model_path,
                                          DraftOption(options.speculative)});
    // The preset follows the GPU Loom opens by default, as its driver reports
    // it on Linux and Windows alike.
    package::Gpu gpu;
    loom_text_embed_gpu_t found{};
    char gpu_error[512] = {};
    if (loom_text_embed_query_gpu(&found, gpu_error, sizeof(gpu_error)) == 0)
      gpu = {.target = found.target, .memory_bytes = found.memory_bytes};
    else
      Warn(std::string("cannot read the GPU from the Loom driver (") +
           gpu_error + ")");
    device_arch_ = gpu.target;
    package_ = package::Resolve(path, overrides, gpu, kRuntimeSdk);
    const std::string preset = package_.preset;
    if (!package_.note.empty())
      std::fprintf(stderr, "loom: %s\n", package_.note.c_str());
    if (!package_.warning.empty())
      Warn(package_.warning);
    if (!package_.overlay.empty())
      std::fprintf(stderr,
                   "loom: parameter files found by origin in the model "
                   "directory\n");
    loom_text_embed_options_ex_t embed_options{};
    embed_options.struct_size = sizeof(embed_options);
    embed_options.base = {
        .model_path = package_.load_path.c_str(),
        .preset = preset.c_str(),
        .device_uri = nullptr,
        // Gufo sizes the pool in tokens (row_context), not bytes.
        .memory_bytes = 0,
        .rows = static_cast<std::uint32_t>(
            std::max<std::size_t>(options.session_count, 1)),
        .checkpoints = kCheckpoints,
    };
    // Every row's full context, committed at load: Gufo admits requests per
    // session, so the pool never refuses one it admitted.
    embed_options.row_context =
        options.max_context ? options.max_context : UINT32_MAX;
    // The logits capability whenever the package declares it.
    embed_options.logits = DeclaresLogits(path);
    // A disk tier stores checkpoint images, which need elastic state.
    embed_options.elastic = checkpoint_images;
    // --speculative off leaves the drafter's weights and state out: loaded but
    // idle, it still takes memory and slows every decoded token.
    embed_options.undrafted = options.speculative.off;
    char error[2048] = {};
    const auto open = [&] {
      error[0] = 0;
      return loom_text_embed_open_ex(&embed_options, &embed_, error,
                                     sizeof(error));
    };
    // Loom's compiler can reject a package's kernels at a small span count
    // that a wider one compiles (Qwen4 35B-A3B at 3 or 4 sessions: TARGET/034
    // in head_q6_k_wmma_m32). One epoch never holds more spans than rows, so
    // more capacity only pads the per-span regions: retry once with a
    // multiple of 8.
    const std::uint32_t rows = embed_options.base.rows;
    const std::uint32_t wider = (rows + 7) / 8 * 8;
    const auto open_wide = [&] {
      int status = open();
      if (status != 0 && wider > rows && embed_options.span_capacity == 0 &&
          std::string_view(error).find("TARGET/") != std::string_view::npos) {
        Warn(std::string("the package's kernels do not compile for ") +
             std::to_string(rows) + " sessions (" + error +
             "); opening with room for " + std::to_string(wider));
        embed_options.span_capacity = wider;
        status = open();
      }
      return status;
    };
    // A package whose programs need their drafter still serves with it loaded
    // and idle. Not when memory ran out: the drafter only takes more.
    const auto open_undrafted = [&] {
      int status = open_wide();
      if (status != 0 && embed_options.undrafted &&
          std::string_view(error).find("RESOURCE_EXHAUSTED") ==
              std::string_view::npos) {
        const std::string why = error;
        embed_options.undrafted = 0;
        status = open_wide();
        if (status == 0)
          Warn("the package does not open without its drafter (" + why +
               "); it stays loaded, unused");
      }
      return status;
    };
    int status = open_undrafted();
    if (status != 0 && embed_options.logits) {
      // A package whose state cannot return rows still serves, as before.
      std::fprintf(stderr,
                   "loom: logits unavailable (%s); sampling stays on the "
                   "device\n",
                   error);
      embed_options.logits = 0;
      embed_options.undrafted = options.speculative.off;
      status = open_undrafted();
    }
    if (status != 0)
      throw std::runtime_error(std::string("loom: ") + error);
    loom_text_embed_info(embed_, &info_);
    // Loom drafts with the package's drafter: speculation without one would
    // decode autoregressively, so it is refused rather than ignored.
    if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
        info_.draft_depth == 0) {
      loom_text_embed_close(embed_);
      throw std::runtime_error(
          "loom: --speculative " + BackendName(options.speculative) +
          " needs a drafter, and this package has none; give one with " +
          DraftOption(options.speculative));
    }
    draft_depth_ = options.speculative.off ? 0 : info_.draft_depth;
    loom_text_embed_logits_info(embed_, &logits_);
    chat_config_ = LoadChatConfig(path);
    extra_stops_ = LoadExtraStops(path);
    LoadSamplingDefaults(path, preset);
    fingerprint_ = PackageFingerprint(path, preset);
    // State saved without the drafter does not hold the drafter's part.
    if (embed_options.undrafted)
      fingerprint_ += ":undrafted";
  }
  ~LoomModel() {
    for (auto& [id, retained] : checkpoints_)
      loom_text_embed_checkpoint_release(embed_, retained.checkpoint);
    loom_text_embed_close(embed_);
  }
  LoomModel(const LoomModel&) = delete;
  LoomModel& operator=(const LoomModel&) = delete;

  [[nodiscard]] const loom_text_embed_info_t& info() const { return info_; }
  /// Verified tokens per drafted step: the package's, or zero when the
  /// package has no drafter or --speculative off left it out.
  [[nodiscard]] std::uint32_t draft_depth() const { return draft_depth_; }
  // The package's chat dialect: the "chat" object of its llm_config.json,
  // when it has one.
  [[nodiscard]] const std::optional<json::Value>& chat_config() const {
    return chat_config_;
  }
  // Tokens beside the package's stop token that end a response
  // (llm_config.json "extra_eos_ids", as llama.cpp's end-of-generation
  // tokens): Loom's sampler stops only at the stop token, so Gufo ends the
  // response at these itself. Gemma 4 writes <|tool_response> after its
  // calls, then <eos>.
  [[nodiscard]] bool ExtraStop(std::int32_t id) const {
    return std::ranges::find(extra_stops_, id) != extra_stops_.end();
  }
  // The package's own sampling defaults, for requests and server options that
  // set none; none when the package names none.
  [[nodiscard]] const std::optional<sampling::TextSamplingDefaults>&
  sampling_defaults() const {
    return sampling_defaults_;
  }
  // The package's own sampler has min_p.
  [[nodiscard]] bool device_min_p() const { return device_min_p_; }
  // The logits capability of this load (enabled: rows can be read).
  [[nodiscard]] const loom_text_embed_logits_info_t& logits() const {
    return logits_;
  }
  // The compiler target of the GPU Loom opens, such as "gfx1151"; empty when
  // its driver did not say.
  [[nodiscard]] const std::string& device_arch() const { return device_arch_; }
  // The package's manifest and programs (and the preset, and whether its
  // drafter is loaded): persisted state is only valid for the same ones.
  [[nodiscard]] const std::string& Fingerprint() const { return fingerprint_; }
  [[nodiscard]] loom_text_embed_t* embed() const { return embed_; }
  FairRecursiveMutex& mutex() const { return mutex_; }

  // Throws on a nonzero status other than `allowed`.
  int Check(int status, const char* what, int allowed = 0) const {
    if (status != 0 && status != allowed)
      throw std::runtime_error(std::string("loom: ") + what + ": " +
                               loom_text_embed_error(embed_));
    return status;
  }

  // Check for calls that run the text model's device work: row reservations
  // and resets, epochs, logits, checkpoint pins and restores. Checkpoint
  // images and image projection keep Check: they commit memory or run a
  // separate component outside the model's epochs, so their failure does not
  // show that the model failed. Loom refuses an invalid plan or a reservation
  // with the codes Refused() lists; any other failure ends the model, which
  // keeps the failed work for its destruction
  // (loom/serve/service/text/model.h), so every later call fails too. The
  // model then reports itself lost (Failed), and Gufo stops serving it, as
  // loom-serve retires a failed registration. A failure reported with a
  // refusal code (device memory exhausted during submitted work) still goes
  // unnoticed: the embed library returns only the status text.
  int Run(int status, const char* what, int allowed = 0) const {
    if (status != 0 && status != allowed) {
      const std::string error = loom_text_embed_error(embed_);
      if (!Refused(error) && !failed_.exchange(true))
        ext::Host{}.Log(ext::LogLevel::kError, "loom",
                        std::string("the model failed (") + what + ": " +
                            error + "); it cannot serve until Gufo restarts");
      throw std::runtime_error(std::string("loom: ") + what + ": " + error);
    }
    return status;
  }
  // A Run call failed: the model can no longer serve.
  [[nodiscard]] bool Failed() const { return failed_.load(); }

  // Checkpoint handles named by cache payloads.
  std::uint64_t Keep(loom_text_embed_checkpoint_t* checkpoint) {
    const auto id = next_checkpoint_++;
    checkpoints_.emplace(id, Retained{checkpoint, ++use_clock_});
    return id;
  }
  // A checkpoint a restore is about to use: it becomes the most recently
  // used.
  loom_text_embed_checkpoint_t* Use(std::uint64_t id) {
    const auto found = checkpoints_.find(id);
    if (found == checkpoints_.end())
      return nullptr;
    found->second.used = ++use_clock_;
    return found->second.checkpoint;
  }
  // Releases the least recently used retained checkpoint, captured or
  // restored last longest ago (its cache entry then misses); false when none
  // is left. Used when the device pool cannot back a row. A prefix every
  // request restores, such as a shared system prompt, stays.
  bool ReleaseLeastRecent() {
    std::lock_guard lock(mutex_);
    if (checkpoints_.empty())
      return false;
    auto least = checkpoints_.begin();
    for (auto it = checkpoints_.begin(); it != checkpoints_.end(); ++it)
      if (it->second.used < least->second.used)
        least = it;
    loom_text_embed_checkpoint_release(embed_, least->second.checkpoint);
    checkpoints_.erase(least);
    return true;
  }
  void Release(std::uint64_t id) {
    std::lock_guard lock(mutex_);
    const auto found = checkpoints_.find(id);
    if (found == checkpoints_.end())
      return;
    loom_text_embed_checkpoint_release(embed_, found->second.checkpoint);
    checkpoints_.erase(found);
  }

private:
  package::Resolved package_;
  loom_text_embed_t* embed_{nullptr};
  loom_text_embed_info_t info_{};
  std::uint32_t draft_depth_{0};
  std::string device_arch_;
  std::optional<sampling::TextSamplingDefaults> sampling_defaults_;
  bool device_min_p_{false};
  loom_text_embed_logits_info_t logits_{};
  std::optional<json::Value> chat_config_;
  std::vector<std::int32_t> extra_stops_;
  mutable FairRecursiveMutex mutex_;
  struct Retained {
    loom_text_embed_checkpoint_t* checkpoint;
    // use_clock_ when it was captured or last restored.
    std::uint64_t used;
  };
  std::unordered_map<std::uint64_t, Retained> checkpoints_;
  std::uint64_t next_checkpoint_{1};
  std::uint64_t use_clock_{0};
  std::string fingerprint_;
  mutable std::atomic<bool> failed_{false};

  // Loom refused the call before submitting any work: the status codes of
  // its plan and reservation checks. The model stays usable.
  static bool Refused(std::string_view error) {
    for (const std::string_view code :
         {"INVALID_ARGUMENT", "OUT_OF_RANGE", "FAILED_PRECONDITION",
          "RESOURCE_EXHAUSTED"})
      if (error.find(code) != std::string_view::npos)
        return true;
    return false;
  }

  // The "chat" object of the package's llm_config.json (the kit's input,
  // which model.json lists so loom-fetch delivers it).
  static std::optional<json::Value> LoadChatConfig(const std::string& path) {
    const auto manifest = ManifestPath(path);
    if (!manifest)
      return std::nullopt;
    std::ifstream in(manifest->parent_path() / "llm_config.json",
                     std::ios::binary);
    if (!in)
      return std::nullopt;
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    try {
      const auto config = json::parse(text);
      const auto* chat = config.find("chat");
      if (chat != nullptr && chat->is_object())
        return *chat;
    } catch (const std::exception&) {
    }
    return std::nullopt;
  }

  // llm_config.json's "extra_eos_ids"; none without the file.
  static std::vector<std::int32_t> LoadExtraStops(const std::string& path) {
    std::vector<std::int32_t> ids;
    const auto manifest = ManifestPath(path);
    if (!manifest)
      return ids;
    std::ifstream in(manifest->parent_path() / "llm_config.json",
                     std::ios::binary);
    if (!in)
      return ids;
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    try {
      const auto config = json::parse(text);
      if (const auto* extra = config.find("extra_eos_ids");
          extra != nullptr && extra->is_array())
        for (const auto& id : extra->items())
          if (id.is_number())
            ids.push_back(static_cast<std::int32_t>(id.as_size(0)));
    } catch (const std::exception&) {
    }
    return ids;
  }

  static std::optional<json::Value> ReadJson(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    if (!in)
      return std::nullopt;
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    try {
      return json::parse(text);
    } catch (const std::exception&) {
      return std::nullopt;
    }
  }

  // What the package samples with when a request says nothing: the "sampling"
  // options of the served preset, which Loom gives its chat program, else
  // llm_config.json's "sampling_defaults" or "sampling". The same for every
  // thinking mode: a chat program that changes them when thinking is off
  // (Qwen's) does so in code. Only the controls Gufo sends the package's
  // device sampler are published: its default of any other stays in force
  // there. Every sampler takes temperature, top_p and top_k. min_p counts as
  // supported when the served preset names it, because a chat program without
  // it ignores a request's silently; llm_config.json proves nothing, as no
  // program reads it.
  void LoadSamplingDefaults(const std::string& path,
                            const std::string& preset) {
    const auto manifest = ManifestPath(path);
    if (!manifest)
      return;
    const auto object = [](const json::Value* parent,
                           const std::string& key) -> const json::Value* {
      const auto* child = parent != nullptr && parent->is_object()
                              ? parent->find(key)
                              : nullptr;
      return child != nullptr && child->is_object() ? child : nullptr;
    };
    const auto card = ReadJson(*manifest);
    const auto config = ReadJson(manifest->parent_path() / "llm_config.json");
    const auto* presets = object(card ? &*card : nullptr, "presets");
    const json::Value* served = nullptr;
    if (!preset.empty())
      served = object(presets, preset);
    else if (presets != nullptr && presets->members().size() == 1)
      served = &presets->members().front().second;
    const auto* options = object(object(served, "options"), "sampling");
    if (const auto* min_p =
            options != nullptr ? options->find("min_p") : nullptr)
      device_min_p_ = min_p->is_number();
    const auto* given = options;
    for (const char* key : {"sampling_defaults", "sampling"})
      if (given == nullptr)
        given = object(config ? &*config : nullptr, key);
    if (given == nullptr)
      return;

    sampling::TextSamplingValues values;
    const auto read = [&](const char* key, double low, double high, auto set) {
      const auto* value = given->find(key);
      if (value == nullptr || value->is_null())
        return;
      const double number = value->is_number() ? value->as_double() : -1.0;
      if (number >= low && number <= high)
        set(number);
      else
        Warn(std::string("ignoring the package's default ") + key + " " +
             value->dump());
    };
    read("temperature", 0.0, 100.0,
         [&](double v) { values.temperature = static_cast<float>(v); });
    read("top_p", 0.0, 1.0,
         [&](double v) { values.top_p = static_cast<float>(v); });
    read("top_k", 0.0, std::numeric_limits<std::int32_t>::max(),
         [&](double v) { values.top_k = static_cast<std::int32_t>(v); });
    if (device_min_p_)
      read("min_p", 0.0, 1.0,
           [&](double v) { values.min_p = static_cast<float>(v); });
    for (const auto& [key, neutral] :
         {std::pair{"presence_penalty", 0.0},
          std::pair{"frequency_penalty", 0.0}, std::pair{"repeat_penalty", 1.0},
          std::pair{"repetition_penalty", 1.0}})
      if (const auto* value = options != nullptr ? options->find(key) : nullptr;
          value != nullptr && value->is_number() &&
          value->as_double() != neutral)
        std::fprintf(stderr,
                     "loom: the package's own sampler applies its default %s "
                     "%s; Gufo does not report it\n",
                     key, value->dump().c_str());
    if (values != sampling::TextSamplingValues{})
      sampling_defaults_ =
          sampling::TextSamplingDefaults{values, values, values};
  }

  static void Warn(const std::string& message) {
    ext::Host{}.Log(ext::LogLevel::kWarn, "loom", message);
  }

  // The card declares "llm.logits" (the package carries the readback).
  static bool DeclaresLogits(const std::string& path) {
    const auto manifest = ManifestPath(path);
    if (!manifest)
      return false;
    std::ifstream in(*manifest, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    return text.find("\"llm.logits\"") != std::string::npos;
  }

  static std::string PackageFingerprint(const std::string& path,
                                        const std::string& preset) {
    namespace fs = std::filesystem;
    const fs::path root =
        fs::is_directory(path) ? fs::path(path) : fs::path(path).parent_path();
    std::vector<fs::path> files{root / "model.json"};
    std::error_code error;
    for (const auto& entry : fs::directory_iterator(root / "program", error))
      if (entry.is_regular_file())
        files.push_back(entry.path());
    std::sort(files.begin() + 1, files.end());
    crypto::Sha256Hasher hasher;
    hasher.Update(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(preset.data()), preset.size()));
    for (const auto& file : files) {
      std::ifstream in(file, std::ios::binary);
      const std::string bytes((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
      hasher.Update(std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex;
    for (const auto byte : hasher.Finish()) {
      hex += kHex[byte >> 4];
      hex += kHex[byte & 15];
    }
    return hex;
  }
};

// One request's output reader (the package's chat program and parser).
class LoomPromptContext final : public ext::TextPromptContext {
public:
  LoomPromptContext(std::shared_ptr<LoomModel> model,
                    loom_text_embed_request_t* request)
      : model(std::move(model)), request(request) {}
  ~LoomPromptContext() override {
    // Only a projection is the model's; the rest is the request's own.
    std::unique_lock lock(model->mutex(), std::defer_lock);
    if (projecting)
      lock.lock();
    loom_text_embed_request_free(request);
  }
  std::shared_ptr<LoomModel> model;
  loom_text_embed_request_t* request;
  // Input ranges replaced by projected image features; images are projected
  // on the first prefill that needs them.
  std::vector<std::pair<std::size_t, std::size_t>> images;
  // A projection was started, whether or not it succeeded: the projector may
  // hold the request until it is freed under the model mutex.
  mutable bool projecting{false};
  // Reasoning tokens allowed before the runner closes reasoning.
  std::optional<std::size_t> reasoning_budget;
  // The prompt ends inside an open reasoning block.
  bool opens_reasoning{false};
  // The request's grammar can constrain this package's raw tokens: its
  // reasoning markers and (when the request declares tools) its native
  // tool-call syntax are the ones Gufo's grammars are written for.
  bool constraint_ok{false};
  // The marker that starts a native tool call (a lazy tool grammar restricts
  // once it is written).
  std::string lazy_open;
  // The request declares tools with tool_choice auto and no response format:
  // its grammar is lazy, free until the call marker has been written.
  bool lazy_tools{false};
  // The rendered prompt, where a request's copy drafts come from.
  std::vector<std::int32_t> tokens;
  // The request may call tools, and Gufo's parsers read this package's
  // native calls: they stream raw from their marker (LoomRunner::raw_calls_).
  bool stream_calls{false};
  // The request asks for a constrained answer: a response format, or a
  // required or named tool call.
  bool shaped{false};
  [[nodiscard]] bool has_images() const { return !images.empty(); }
};

}  // namespace gufo::loom

#endif  // GUFO_LOOM_MODEL_HPP_
