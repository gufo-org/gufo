// The audio encoder of `--npu` against the GPU's on the same recording: the
// error of its embeddings. Skips (77) without the model, the GPU or the NPU.
// Usage: qwen3_asr_npu_audio_encoder_hip_test <wav>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen3_asr/audio.hpp"
#include "src/models/qwen3_asr/hip/audio_encoder_runtime.hpp"
#include "src/models/qwen3_asr/npu/runtime.hpp"
#include "tests/support/model_path.hpp"

namespace asr = gufo::models::qwen3_asr;

int main(int argc, char** argv) {
  const std::string model =
      gufo::testing::ModelPath("qwen3-asr", "QWEN3_ASR_MODEL_ROOT").string();
  if (argc < 2 || model.empty()) {
    std::printf(
        "SKIP: no recording, or no GUFO_MODELS_DIR and QWEN3_ASR_MODEL_ROOT\n");
    return 77;
  }
  std::ifstream in(argv[1], std::ios::binary);
  const std::vector<char> raw((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
  asr::AudioBuffer audio;
  std::string error;
  if (raw.empty() ||
      !asr::DecodeWav(std::as_bytes(std::span(raw)), &audio, &error)) {
    std::printf("SKIP: no recording (%s)\n", error.c_str());
    return 77;
  }
  const auto gpu = asr::hip::AudioEncoderHipRuntime::Create(model, &error);
  std::unique_ptr<asr::npu::Runtime> npu;
  try {
    npu = asr::npu::Runtime::Create(model, 1024);
  } catch (const std::exception& e) {
    error = e.what();
  }
  if (!gpu || !npu) {
    std::printf("SKIP: %s\n", error.c_str());
    return 77;
  }
  const std::vector<float> pcm = asr::ResampleMono16k(audio);
  asr::LogMelFeatures features = asr::ComputeLogMelFeatures(pcm);
  asr::hip::AudioEncoderTrace expected;
  asr::AudioEncoderDeviceOutput at_once, prepared;
  if (!gpu->Encode(features.values, features.frames, &expected, &error) ||
      !npu->EncodeDevice(features, &at_once, &error)) {
    std::printf("FAIL: %s\n", error.c_str());
    return 1;
  }
  npu->Prepare(&features, false);
  if (!npu->EncodeDevice(features, &prepared, &error) ||
      prepared.host != at_once.host ||
      at_once.host.size() != expected.final.values.size()) {
    std::printf("FAIL: the embeddings differ after Prepare %s\n",
                error.c_str());
    return 1;
  }
  double off = 0, power = 0;
  for (std::size_t i = 0; i < at_once.host.size(); ++i) {
    off += std::pow(double(at_once.host[i]) - expected.final.values[i], 2);
    power += std::pow(double(expected.final.values[i]), 2);
  }
  const double relative = std::sqrt(off / power);
  std::printf("%zu tokens, relative error %.3f\n", at_once.tokens, relative);
  const bool ok = relative < 0.05;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return !ok;
}
