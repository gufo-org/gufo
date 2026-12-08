#include <algorithm>
#include <cctype>
#include <gufo/ext/generated/qwen3_tts_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/tts.hpp>

#include "config.hpp"
#include "hip/synthesis_runtime.hpp"
#include "probe.hpp"

namespace gufo::models::qwen3_tts {

#if defined(ENGINE_ENABLE_HIP)
class Qwen3TtsRunnerImpl : public ext::TtsRunner {
public:
  Qwen3TtsRunnerImpl(std::unique_ptr<hip::SynthesisHipRuntime> runtime,
                     ext::TtsVariant variant, std::vector<std::string> voices,
                     bool concurrent)
      : runtime_(std::move(runtime)),
        variant_(variant),
        voices_(std::move(voices)),
        concurrent_(concurrent) {}

  bool Synthesize(const ext::SynthesisRequest& request,
                  const ext::CancellationCheck& is_cancelled,
                  ext::SynthesisResult* result, std::string* error) override {
    return runtime_->Generate(request, is_cancelled, result, error);
  }

  bool Concurrent() const override { return concurrent_; }

  std::vector<std::string> Voices() const override {
    if (!voices_.empty()) {
      return voices_;
    }
    if (variant_ == ext::TtsVariant::kVoiceDesign) {
      return {"voice-design"};
    }
    if (variant_ == ext::TtsVariant::kBase) {
      return {"voice-clone"};
    }
    return {};
  }

  ext::TtsVariant Variant() const override { return variant_; }

private:
  std::unique_ptr<hip::SynthesisHipRuntime> runtime_;
  ext::TtsVariant variant_;
  std::vector<std::string> voices_;
  bool concurrent_{false};
};

bool ParseQuantMode(std::string_view raw, hip::TalkerQuantMode* out,
                    std::string* error) {
  std::string lower(raw);
  std::ranges::transform(lower, lower.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  if (lower.empty() || lower == "bf16") {
    *out = hip::TalkerQuantMode::kBf16;
    return true;
  }
  if (lower == "q8_0" || lower == "q8") {
    *out = hip::TalkerQuantMode::kQ8_0;
    return true;
  }
  if (lower == "q8_q4") {
    *out = hip::TalkerQuantMode::kQ8Q4;
    return true;
  }
  if (lower == "q4_1" || lower == "q4_0" || lower == "q4") {
    *out = hip::TalkerQuantMode::kQ4_1;
    return true;
  }
  if (error != nullptr) {
    *error = "unsupported --quant value '" + std::string(raw) +
             "' (expected bf16, q8_0, q8_q4, or q4_1)";
  }
  return false;
}

std::unique_ptr<ext::TtsRunner> CreateRunner(const std::string& model_root,
                                             std::size_t maximum_context_tokens,
                                             hip::SynthesisDevice device,
                                             hip::TalkerQuantMode quant,
                                             std::string* error) {
  if (device == hip::SynthesisDevice::kNpu &&
      quant != hip::TalkerQuantMode::kBf16) {
    if (error != nullptr) {
      *error = "--quant is only supported on the GPU backend (not with --npu)";
    }
    return nullptr;
  }
  const auto config = LoadModelConfigFromPath(model_root);
  if (!config.has_value()) {
    if (error != nullptr) {
      *error = "cannot load config from " + model_root;
    }
    return nullptr;
  }
  auto runtime =
      hip::SynthesisHipRuntime::Create(model_root, maximum_context_tokens,
                                       config->variant, error, device, quant);
  if (!runtime) {
    return nullptr;
  }
  std::vector<std::string> voices;
  for (const auto& [spk, id] : config->talker.spk_id) {
    voices.push_back(spk);
  }
  ext::TtsVariant ext_variant = config->variant == ModelVariant::kBase
                                    ? ext::TtsVariant::kBase
                                : config->variant == ModelVariant::kVoiceDesign
                                    ? ext::TtsVariant::kVoiceDesign
                                : config->variant == ModelVariant::kCustomVoice
                                    ? ext::TtsVariant::kCustomVoice
                                    : ext::TtsVariant::kUnsupported;
  return std::make_unique<Qwen3TtsRunnerImpl>(
      std::move(runtime), ext_variant, std::move(voices),
      device == hip::SynthesisDevice::kGpu);
}

std::unique_ptr<ext::TtsRunner> CreateQwen3TtsRunner(
    const std::string& model_root, std::size_t maximum_context_tokens,
    std::string* error) {
  return CreateRunner(model_root, maximum_context_tokens,
                      hip::SynthesisDevice::kGpu, hip::TalkerQuantMode::kBf16,
                      error);
}

std::unique_ptr<ext::TtsRunner> CreateQwen3TtsRunnerWithOptions(
    const ext::TtsRunnerOptions& options, std::string* error) {
  const bool* npu = ext::FindOption<bool>(options.provider_options, "--npu");
  hip::TalkerQuantMode quant = hip::TalkerQuantMode::kBf16;
  if (const auto* quant_opt =
          ext::FindOption<std::string>(options.provider_options, "--quant");
      quant_opt != nullptr && !ParseQuantMode(*quant_opt, &quant, error)) {
    return nullptr;
  }
  return CreateRunner(options.model_root, options.maximum_context_tokens,
                      npu != nullptr && *npu ? hip::SynthesisDevice::kNpu
                                             : hip::SynthesisDevice::kGpu,
                      quant, error);
}
#endif

}  // namespace gufo::models::qwen3_tts

void qwen3_tts_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen3_tts::kProvider_qwen3_tts);
#if defined(ENGINE_ENABLE_HIP)
  using namespace gufo::models::qwen3_tts;
  registry.AddTtsProvider({
      .id = "qwen3-tts",
      .probe = &ProbeQwen3Tts,
      .resolve = &ResolveQwen3TtsArtifacts,
      .create = &CreateQwen3TtsRunner,
      .create_with_options = &CreateQwen3TtsRunnerWithOptions,
  });
#endif
}
