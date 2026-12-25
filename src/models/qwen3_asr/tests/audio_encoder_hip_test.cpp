#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/models/qwen3_asr/hip/audio_encoder_runtime.hpp"
#include "src/models/qwen3_asr/hip/audio_ops.hpp"
#include "tests/support/model_path.hpp"
#include "tests/support/source_path.hpp"

namespace qwen3_asr_hip = gufo::models::qwen3_asr::hip;

namespace {

[[noreturn]] void Fail(std::string_view message) {
  std::cerr << "FAIL qwen3_asr_audio_encoder_hip_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, std::string_view message) {
  if (!condition) {
    Fail(message);
  }
}

float Bfloat16(float value) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  bits += 0x7FFFU + ((bits >> 16U) & 1U);
  return std::bit_cast<float>(bits & 0xFFFF0000U);
}

void CheckConvolutions() {
  // Exactly representable products let an independent FP64 convolution test
  // indexing, packing, padding, spatial tails and batch isolation without a
  // tolerance that could conceal a wrong channel or tap.
  const auto encode = [](float value) {
    return static_cast<std::uint16_t>(
        std::bit_cast<std::uint32_t>(Bfloat16(value)) >> 16U);
  };
  const auto decode = [](std::uint16_t value) {
    return std::bit_cast<float>(std::uint32_t(value) << 16U);
  };
  for (int stage = 0; stage < 3; ++stage) {
    const int channels = stage == 0 ? 1 : 480;
    const int height = 128 >> stage;
    const int width = stage == 0 ? 100 : stage == 1 ? 50 : 25;
    const int oh = (height + 1) / 2, ow = (width + 1) / 2;
    const int pixels = oh * ow;
    std::vector<std::uint16_t> input(2 * channels * height * width);
    std::vector<std::uint16_t> weight(480 * channels * 9);
    std::vector<std::uint16_t> bias(480);
    std::vector<std::uint16_t> output(2 * 480 * pixels + 16);
    for (std::size_t i = 0; i < input.size(); ++i)
      input[i] =
          encode(static_cast<float>(int((i * 17 + i / 31) % 9) - 4) / 16.0F);
    for (std::size_t i = 0; i < weight.size(); ++i)
      weight[i] =
          encode(static_cast<float>(int((i * 13 + i / 7) % 9) - 4) / 16.0F);
    for (std::size_t i = 0; i < bias.size(); ++i)
      bias[i] = encode(static_cast<float>(int(i % 5) - 2) / 8.0F);
    std::uint16_t *x = nullptr, *w = nullptr, *packed = nullptr, *b = nullptr,
                  *y = nullptr;
    Check(hipMalloc(&x, input.size() * 2) == hipSuccess &&
              hipMalloc(&w, weight.size() * 2) == hipSuccess &&
              hipMalloc(&packed, weight.size() * 2) == hipSuccess &&
              hipMalloc(&b, bias.size() * 2) == hipSuccess &&
              hipMalloc(&y, output.size() * 2) == hipSuccess,
          "allocate convolution check");
    Check(hipMemcpy(x, input.data(), input.size() * 2, hipMemcpyHostToDevice) ==
                  hipSuccess &&
              hipMemcpy(w, weight.data(), weight.size() * 2,
                        hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(b, bias.data(), bias.size() * 2,
                        hipMemcpyHostToDevice) == hipSuccess &&
              hipMemset(y, 0x5a, output.size() * 2) == hipSuccess,
          "initialize convolution check");
    if (channels == 480)
      qwen3_asr_hip::LaunchPackConvolutionWeights(w, packed, nullptr);
    qwen3_asr_hip::LaunchConvolution3x3(x, channels == 480 ? packed : w, b, y,
                                        2, channels, height, width, nullptr);
    Check(hipMemcpy(output.data(), y, output.size() * 2,
                    hipMemcpyDeviceToHost) == hipSuccess,
          "copy convolution check");
    for (int batch = 0; batch < 2; ++batch)
      for (int channel = 0; channel < 480; channel += 7)
        for (int pixel : {0, 1, ow - 1, ow, 127, 128, pixels - 2, pixels - 1}) {
          double expected = 0;
          for (int c = 0; c < channels; ++c)
            for (int dy = 0; dy < 3; ++dy)
              for (int dx = 0; dx < 3; ++dx) {
                const int row = pixel / ow * 2 - 1 + dy;
                const int col = pixel % ow * 2 - 1 + dx;
                if (row >= 0 && row < height && col >= 0 && col < width)
                  expected +=
                      double(
                          decode(input[((batch * channels + c) * height + row) *
                                           width +
                                       col])) *
                      decode(
                          weight[(channel * channels + c) * 9 + dy * 3 + dx]);
              }
          const double value = Bfloat16(Bfloat16(static_cast<float>(expected)) +
                                        decode(bias[channel]));
          const double activated =
              0.5 * value * (1.0 + std::erf(value * std::sqrt(0.5)));
          Check(output[(batch * 480 + channel) * pixels + pixel] ==
                    encode(static_cast<float>(activated)),
                "native convolution differs from independent formula");
        }
    for (std::size_t i = output.size() - 16; i < output.size(); ++i)
      Check(output[i] == 0x5a5a, "convolution overwrote output guard");
    Check(hipFree(x) == hipSuccess && hipFree(w) == hipSuccess &&
              hipFree(packed) == hipSuccess && hipFree(b) == hipSuccess &&
              hipFree(y) == hipSuccess,
          "free convolution check");
  }
}

void CheckAttentionTails() {
  constexpr std::size_t kHeads = 16;
  constexpr std::size_t kDim = 64;
  constexpr std::size_t kHidden = kHeads * kDim;
  for (const std::size_t tokens : {1, 26, 63, 104, 209}) {
    const std::size_t elements = tokens * kHidden;
    const std::size_t split = qwen3_asr_hip::AttentionHeadsSize(tokens);
    float* device = nullptr;
    std::uint16_t *bias = nullptr, *heads = nullptr, *result = nullptr;
    Check(hipMalloc(&device, elements * 3 * sizeof(float)) == hipSuccess &&
              hipMalloc(&bias, kHidden * 2) == hipSuccess &&
              hipMalloc(&heads, split * 2) == hipSuccess &&
              hipMalloc(&result, elements * 2) == hipSuccess,
          "allocate attention check");
    // Every projection lacks its bias of 0.5.
    const std::vector<std::uint16_t> half(kHidden, 0x3F00);
    Check(hipMemcpy(bias, half.data(), kHidden * 2, hipMemcpyHostToDevice) ==
              hipSuccess,
          "copy attention bias");
    const auto value = [](std::size_t token, std::size_t column) {
      return static_cast<float>((token + column) % 13) / 16.0F;
    };
    std::vector<float> input(elements * 3);
    std::vector<std::uint16_t> output(elements);
    for (const float scale : {0.125F, 8.0F}) {
      for (std::size_t i = 0; i < elements; ++i) {
        input[i] = 0.5F;
        input[elements + i] = scale - 0.5F;
        input[2 * elements + i] = value(i / kHidden, i % kHidden) - 0.5F;
      }
      Check(hipMemcpy(device, input.data(), input.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "copy attention check");
      for (int replay = 0; replay < 4; ++replay) {
        qwen3_asr_hip::LaunchSplitAttentionHeads(
            {device, device + elements, device + 2 * elements},
            {bias, bias, bias}, heads, tokens, nullptr);
        qwen3_asr_hip::LaunchSelfAttention(heads, result, tokens, nullptr);
        Check(hipMemcpy(output.data(), result, elements * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "copy attention result");
        const float probability = Bfloat16(1.0F / static_cast<float>(tokens));
        for (std::size_t column = 0; column < kHidden; ++column) {
          float expected = 0;
          for (std::size_t p = 0; p < tokens; ++p) {
            expected = std::fma(probability, value(p, column), expected);
          }
          for (std::size_t token = 0; token < tokens; ++token) {
            Check(std::bit_cast<float>(
                      std::uint32_t(output[token * kHidden + column]) << 16U) ==
                      Bfloat16(expected),
                  "uniform attention matches independent BF16 formula at "
                  "ragged tails");
          }
        }
      }
    }
    Check(hipFree(device) == hipSuccess && hipFree(bias) == hipSuccess &&
              hipFree(heads) == hipSuccess && hipFree(result) == hipSuccess,
          "free attention check");
  }
}

std::uint16_t ReadU16(std::istream& input) {
  unsigned char bytes[2]{};
  input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
  return static_cast<std::uint16_t>(bytes[0]) |
         (static_cast<std::uint16_t>(bytes[1]) << 8U);
}

std::uint32_t ReadU32(std::istream& input) {
  unsigned char bytes[4]{};
  input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
  return static_cast<std::uint32_t>(bytes[0]) |
         (static_cast<std::uint32_t>(bytes[1]) << 8U) |
         (static_cast<std::uint32_t>(bytes[2]) << 16U) |
         (static_cast<std::uint32_t>(bytes[3]) << 24U);
}

struct NpyFloat {
  std::vector<float> values;
  std::vector<std::size_t> shape;
};

template<typename Element>
NpyFloat ReadNpy(const std::filesystem::path& path,
                 std::string_view descriptor) {
  std::ifstream input(path, std::ios::binary);
  Check(input.good(), "cannot open reference NPY");
  char magic[6]{};
  input.read(magic, sizeof(magic));
  Check(std::string_view(magic, sizeof(magic)) == "\x93NUMPY",
        "invalid NPY magic");
  const int major = input.get();
  (void)input.get();
  const std::size_t header_size = major == 1 ? ReadU16(input) : ReadU32(input);
  std::string header(header_size, '\0');
  input.read(header.data(), static_cast<std::streamsize>(header.size()));
  Check(header.find("'descr': '" + std::string(descriptor) + "'") !=
            std::string::npos,
        "unexpected reference NPY dtype");
  const std::size_t key = header.find("'shape'");
  const std::size_t open = header.find('(', key);
  const std::size_t close = header.find(')', open);
  Check(key != std::string::npos && open != std::string::npos &&
            close != std::string::npos,
        "cannot parse NPY shape");
  NpyFloat result;
  std::size_t elements = 1;
  for (std::size_t position = open + 1U; position < close;) {
    while (position < close &&
           (header[position] == ' ' || header[position] == ',')) {
      ++position;
    }
    if (position == close) {
      break;
    }
    std::size_t end = position;
    while (end < close && header[end] >= '0' && header[end] <= '9') {
      ++end;
    }
    Check(end != position, "invalid NPY dimension");
    const std::size_t dimension =
        std::stoull(header.substr(position, end - position));
    Check(dimension == 0U ||
              elements <= std::numeric_limits<std::size_t>::max() / dimension,
          "NPY shape overflow");
    result.shape.push_back(dimension);
    elements *= dimension;
    position = end;
  }
  std::vector<Element> stored(elements);
  input.read(reinterpret_cast<char*>(stored.data()),
             static_cast<std::streamsize>(elements * sizeof(Element)));
  Check(input.gcount() ==
            static_cast<std::streamsize>(elements * sizeof(Element)),
        "reference NPY is truncated");
  if constexpr (std::is_same_v<Element, float>) {
    result.values = std::move(stored);
  } else {
    result.values.resize(elements);
    std::ranges::transform(stored, result.values.begin(), [](Element bits) {
      return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
    });
  }
  return result;
}

// The model computes in bfloat16; the files hold the bits of its values.
NpyFloat ReadBf16(const std::filesystem::path& path) {
  return ReadNpy<std::uint16_t>(path, "<u2");
}

double Cosine(std::span<const float> left, std::span<const float> right) {
  Check(left.size() == right.size(), "activation sizes differ");
  double dot = 0.0;
  double left_norm = 0.0;
  double right_norm = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    dot += static_cast<double>(left[index]) * right[index];
    left_norm += static_cast<double>(left[index]) * left[index];
    right_norm += static_cast<double>(right[index]) * right[index];
  }
  return dot / std::sqrt(left_norm * right_norm);
}

// While set, every large upload must read memory that HIP owns.
bool g_check_uploads = false;
int g_large_uploads = 0;

}  // namespace

extern "C" hipError_t __real_hipMemcpyAsync(void*, const void*, std::size_t,
                                            hipMemcpyKind, hipStream_t);
extern "C" hipError_t __wrap_hipMemcpyAsync(void* destination,
                                            const void* source,
                                            std::size_t bytes,
                                            hipMemcpyKind kind,
                                            hipStream_t stream) {
  if (g_check_uploads && kind == hipMemcpyHostToDevice &&
      bytes >= std::size_t{1} << 20) {
    ++g_large_uploads;
    hipMemoryType type{};
    Check(hipPointerGetAttribute(&type, HIP_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                 const_cast<void*>(source)) == hipSuccess &&
              type != hipMemoryTypeUnregistered,
          "a large upload reads pageable memory");
  }
  return __real_hipMemcpyAsync(destination, source, bytes, kind, stream);
}

int main() {
  CheckConvolutions();
  CheckAttentionTails();
  const std::filesystem::path model_root =
      gufo::testing::ModelPath("qwen3-asr", "QWEN3_ASR_MODEL_ROOT");
  if (model_root.empty()) {
    std::cerr << "SKIP qwen3_asr_audio_encoder_hip_test: no model given\n";
    return 77;
  }
  Check(std::filesystem::is_regular_file(model_root / "config.json"),
        "no config.json in " + model_root.string());
  const std::filesystem::path artifacts =
      gufo::testing::SourcePath(GUFO_QWEN3_ASR_REFERENCE);

  const NpyFloat features =
      ReadNpy<float>(artifacts / "input_features.npy", "<f4");
  Check(features.shape == std::vector<std::size_t>({1, 128, 1000}),
        "input feature oracle shape changed");
  const NpyFloat expected =
      ReadBf16(artifacts / "audio_encoder_input_bf16.npy");
  Check(expected.shape == std::vector<std::size_t>({130, 1024}),
        "encoder-input oracle shape changed");
  const NpyFloat expected_layer0 =
      ReadBf16(artifacts / "audio_layer0_bf16.npy");
  Check(expected_layer0.shape == std::vector<std::size_t>({130, 1024}),
        "layer0 oracle shape changed");
  const NpyFloat expected_final = ReadBf16(artifacts / "audio_final_bf16.npy");
  Check(expected_final.shape == std::vector<std::size_t>({130, 2048}),
        "audio-final oracle shape changed");

  std::string error;
  auto runtime = qwen3_asr_hip::AudioEncoderHipRuntime::Create(
      model_root.string(), &error);
  Check(runtime != nullptr, error);
  qwen3_asr_hip::AudioEncoderOutput actual;
  Check(runtime->EncodeFrontend(features.values, 1000, &actual, &error), error);
  Check(actual.tokens == 130 && actual.values.size() == expected.values.size(),
        "native encoder-input shape differs");

  double squared_error = 0.0;
  double squared_reference = 0.0;
  float maximum_error = 0.0F;
  for (std::size_t index = 0; index < expected.values.size(); ++index) {
    const float difference = actual.values[index] - expected.values[index];
    squared_error += static_cast<double>(difference) * difference;
    squared_reference +=
        static_cast<double>(expected.values[index]) * expected.values[index];
    maximum_error = std::max(maximum_error, std::abs(difference));
  }
  const double relative_l2 = std::sqrt(squared_error / squared_reference);
  const double cosine = Cosine(actual.values, expected.values);
  std::cout << std::defaultfloat << std::setprecision(6)
            << "qwen3_asr_audio_frontend tokens=" << actual.tokens
            << " cosine=" << cosine << " relL2=" << relative_l2
            << " max_abs=" << maximum_error << '\n';
  Check(cosine > 0.9999 && relative_l2 < 0.02,
        "native convolutional frontend diverges from official reference");

  qwen3_asr_hip::AudioEncoderTrace trace;
  Check(runtime->Encode(features.values, 1000, &trace, &error), error);
  const auto report = [](std::string_view name, std::span<const float> actual,
                         std::span<const float> reference) {
    Check(actual.size() == reference.size(), "encoder trace size differs");
    double squared_error = 0.0;
    double squared_reference = 0.0;
    float maximum_error = 0.0F;
    for (std::size_t index = 0; index < reference.size(); ++index) {
      const float difference = actual[index] - reference[index];
      squared_error += static_cast<double>(difference) * difference;
      squared_reference +=
          static_cast<double>(reference[index]) * reference[index];
      maximum_error = std::max(maximum_error, std::abs(difference));
    }
    const double relative_l2 = std::sqrt(squared_error / squared_reference);
    const double cosine = Cosine(actual, reference);
    std::cout << std::defaultfloat << std::setprecision(6) << name
              << " cosine=" << cosine << " relL2=" << relative_l2
              << " max_abs=" << maximum_error << '\n';
    return std::pair(cosine, relative_l2);
  };
  const auto layer0_quality = report(
      "qwen3_asr_audio_layer0", trace.layer0.values, expected_layer0.values);
  Check(layer0_quality.first > 0.999 && layer0_quality.second < 0.05,
        "native audio layer0 diverges from official reference");
  const auto final_quality = report("qwen3_asr_audio_final", trace.final.values,
                                    expected_final.values);
  Check(final_quality.first > 0.999 && final_quality.second < 0.03,
        "native audio encoder final diverges from official reference");

  // 30 s of frames, 1.5 MiB, on the path the server takes.
  gufo::models::qwen3_asr::LogMelFeatures long_features;
  long_features.frames = 3000;
  for (int copy = 0; copy < 3; ++copy)
    long_features.values.insert(long_features.values.end(),
                                features.values.begin(), features.values.end());
  gufo::models::qwen3_asr::AudioEncoderDeviceOutput on_device;
  g_check_uploads = true;
  Check(runtime->EncodeDevice(long_features, &on_device, &error), error);
  g_check_uploads = false;
  Check(g_large_uploads == 1, "the frames are one large upload");

  std::cout << "PASS qwen3_asr_audio_encoder_hip_test\n";
  return 0;
}
