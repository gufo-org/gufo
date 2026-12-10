#include <algorithm>
#include <cctype>
#include <gufo/ext/asr.hpp>
#include <gufo/ext/generated/qwen3_asr_constants.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/registry.hpp>
#include <string_view>

#include "hip/transcription_runtime.hpp"
#include "probe.hpp"

namespace gufo::models::qwen3_asr {

#if defined(ENGINE_ENABLE_HIP)
class Qwen3AsrRunnerImpl : public ext::AsrRunner {
public:
  explicit Qwen3AsrRunnerImpl(
      std::unique_ptr<hip::TranscriptionHipRuntime> runtime)
      : runtime_(std::move(runtime)) {}

  bool Transcribe(const ext::TranscriptionRequest& request,
                  const ext::CancellationCheck& is_cancelled,
                  ext::TranscriptionResult* result,
                  std::string* error) override {
    return runtime_->Transcribe(request, is_cancelled, result, error);
  }

  bool SupportsLiveTranscription() const override {
    return runtime_->SupportsLiveTranscription();
  }

  std::unique_ptr<ext::LiveTranscription> CreateLiveTranscription(
      std::uint32_t rate, std::string* error) override {
    return runtime_->CreateLiveTranscription({.rate = rate}, error);
  }

  std::unique_ptr<ext::LiveTranscription> CreateLiveTranscription(
      const ext::LiveTranscriptionOptions& options,
      std::string* error) override {
    return runtime_->CreateLiveTranscription(options, error);
  }

private:
  std::unique_ptr<hip::TranscriptionHipRuntime> runtime_;
};

std::unique_ptr<ext::AsrRunner> CreateQwen3AsrRunner(
    const std::string& model_root, std::size_t maximum_context_tokens,
    std::string* error) {
  auto runtime = hip::TranscriptionHipRuntime::Create(
      model_root, maximum_context_tokens, error);
  if (!runtime) {
    return nullptr;
  }
  return std::make_unique<Qwen3AsrRunnerImpl>(std::move(runtime));
}

bool ParseQuantMode(std::string_view raw, hip::TextDecodeQuantMode* out,
                    std::string* error) {
  std::string lower(raw);
  std::ranges::transform(lower, lower.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  if (lower.empty() || lower == "bf16") {
    *out = hip::TextDecodeQuantMode::kBf16;
    return true;
  }
  if (lower == "q8_0" || lower == "q8") {
    *out = hip::TextDecodeQuantMode::kQ8_0;
    return true;
  }
  if (lower == "q4_q8") {
    *out = hip::TextDecodeQuantMode::kQ4Q8;
    return true;
  }
  if (lower == "q4_1" || lower == "q4") {
    *out = hip::TextDecodeQuantMode::kQ4_1;
    return true;
  }
  if (error != nullptr) {
    *error = "unsupported --quant value '" + std::string(raw) +
             "' (expected bf16, q8_0, q4_q8, or q4_1)";
  }
  return false;
}

std::unique_ptr<ext::AsrRunner> CreateQwen3AsrRunnerWithOptions(
    const ext::AsrRunnerOptions& options, std::string* error) {
  if (!options.projector_path.empty()) {
    if (error)
      *error = "Qwen3-ASR does not take --mmproj";
    return nullptr;
  }
  const bool* npu = ext::FindOption<bool>(options.provider_options, "--npu");
  const bool use_npu = npu != nullptr && *npu;
  hip::TextDecodeQuantMode quant = hip::TextDecodeQuantMode::kBf16;
  if (const auto* quant_opt =
          ext::FindOption<std::string>(options.provider_options, "--quant");
      quant_opt != nullptr && !ParseQuantMode(*quant_opt, &quant, error)) {
    return nullptr;
  }
  if (use_npu && quant != hip::TextDecodeQuantMode::kBf16) {
    if (error != nullptr) {
      *error = "--quant is only supported on the GPU backend (not with --npu)";
    }
    return nullptr;
  }
  auto runtime = hip::TranscriptionHipRuntime::Create(
      options.model_root, options.maximum_context_tokens, error, use_npu,
      quant);
  if (!runtime) {
    return nullptr;
  }
  return std::make_unique<Qwen3AsrRunnerImpl>(std::move(runtime));
}
#endif

}  // namespace gufo::models::qwen3_asr

void qwen3_asr_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen3_asr::kProvider_qwen3_asr);
#if defined(ENGINE_ENABLE_HIP)
  using namespace gufo::models::qwen3_asr;
  registry.AddAsrProvider({
      .id = "qwen3-asr",
      .probe = &ProbeQwen3Asr,
      .resolve = &ResolveQwen3AsrArtifacts,
      .create = &CreateQwen3AsrRunner,
      .create_with_options = &CreateQwen3AsrRunnerWithOptions,
  });
  registry.AddAsrProvider({
      .id = "qwen3-asr-1.7b",
      .probe = &ProbeQwen3Asr,
      .resolve = &ResolveQwen3AsrArtifacts,
      .create = &CreateQwen3AsrRunner,
      .create_with_options = &CreateQwen3AsrRunnerWithOptions,
  });
#endif
}
