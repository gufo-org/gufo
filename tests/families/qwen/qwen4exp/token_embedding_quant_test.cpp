#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_model/cpu_ops.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace gufo::models::qwen4exp::detail {
struct ModelWeightsTestAccess {
  static std::optional<TensorRef> Bind(const core::GgufReader& reader,
                                       std::string_view name,
                                       const Config& config, bool required,
                                       std::string* error) {
    return ModelWeights::BindDense(reader, name, config, required, error);
  }
};
}  // namespace gufo::models::qwen4exp::detail

namespace gufo::models::qwen4exp::rocm {
struct DeviceModelTestAccess {
  static std::optional<DeviceTensor> Upload(const TensorRef& tensor,
                                            std::string* error) {
    return DeviceModel::UploadDenseForTest(tensor, error);
  }
  static std::optional<std::array<std::uint64_t, 2>> SplitMtpProjection(
      const TensorRef& tensor, std::string* error) {
    return DeviceModel::SplitMtpProjectionBytesForTest(tensor, error);
  }
};
}  // namespace gufo::models::qwen4exp::rocm

namespace {

using gufo::core::GgmlType;
using gufo::models::qwen4exp::TensorRef;
using gufo::test_fixture::GgufBuilder;

constexpr std::uint64_t kHidden = 256;
constexpr std::uint64_t kVocab = 2;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

void CheckHip(hipError_t status, const char* what) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(status));
}

bool ConvertsToQ8(GgmlType type) {
  switch (type) {
    case GgmlType::kIQ4_NL:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_1:
    case GgmlType::kIQ3_S:
    case GgmlType::kIQ4_XS:
      return true;
    default:
      return false;
  }
}

bool UsesExactLegacyConversion(GgmlType type) {
  return type == GgmlType::kIQ4_NL || type == GgmlType::kQ5_K ||
         type == GgmlType::kQ6_K;
}

void ReferenceLegacyRow(const TensorRef& tensor,
                        std::vector<std::uint8_t>& out) {
  const std::size_t cols = tensor.cols;
  const std::size_t blocks = cols / 32;
  out.assign(blocks * 34, 0);
  const auto* in = static_cast<const std::uint8_t*>(tensor.data);
  if (tensor.type == GgmlType::kIQ4_NL) {
    for (std::size_t b = 0; b < blocks; ++b) {
      const std::uint8_t* q = in + b * 18;
      std::uint8_t* o = out.data() + b * 34;
      std::memcpy(o, q, 2);
      auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
      for (std::size_t j = 0; j < 16; ++j) {
        qs[j] = gufo::quant::kValuesIq4Nl[q[2 + j] & 0x0F];
        qs[j + 16] = gufo::quant::kValuesIq4Nl[q[2 + j] >> 4];
      }
    }
    return;
  }
  std::vector<float> values(cols);
  if (tensor.type == GgmlType::kQ5_K)
    gufo::quant::DequantizeQ5_K(in, values.data(), cols);
  else
    gufo::quant::DequantizeQ6_K(in, values.data(), cols);
  for (std::size_t b = 0; b < blocks; ++b) {
    const float* x = values.data() + b * 32;
    float amax = 0.0F;
    for (std::size_t j = 0; j < 32; ++j)
      amax = std::max(amax, std::fabs(x[j]));
    const float scale = amax / 127.0F;
    const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
    std::uint8_t* o = out.data() + b * 34;
    const auto half = static_cast<_Float16>(scale);
    std::memcpy(o, &half, 2);
    auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
    for (std::size_t j = 0; j < 32; ++j) {
      qs[j] = static_cast<std::int8_t>(std::lround(x[j] * inverse));
    }
  }
}

void CheckFormat(GgmlType type) {
  const std::uint64_t encoded = gufo::core::EncodedSizeBytes(type, kHidden);
  GgufBuilder builder;
  builder.AddTensor("token_embd.weight", {kHidden, kVocab}, type, 0);
  const std::uint64_t output_offset = (encoded * kVocab + 31) / 32 * 32;
  builder.AddTensor("output.weight", {kHidden, kVocab}, type, output_offset);
  const auto image = builder.Build();
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenMemory(image.data(), image.size(), &error);
  Require(reader != nullptr, error.c_str());
  gufo::models::qwen4exp::Config config;
  config.hidden_size = static_cast<std::uint32_t>(kHidden);
  config.vocab_size = static_cast<std::uint32_t>(kVocab);

  for (const auto* name : {"token_embd.weight", "output.weight"}) {
    auto tensor = gufo::models::qwen4exp::detail::ModelWeightsTestAccess::Bind(
        *reader, name, config, true, &error);
    Require(tensor.has_value(), "dense format was rejected by binding");
    Require(tensor->type == type && tensor->cols == kHidden &&
                tensor->rows == kVocab,
            "bound dense tensor changed shape or format");
    tensor->shard = gufo::models::qwen4exp::kHostShard;
    const auto uploaded =
        gufo::models::qwen4exp::rocm::DeviceModelTestAccess::Upload(*tensor,
                                                                    &error);
    Require(uploaded.has_value(), "dense upload failed");
    const GgmlType expected = ConvertsToQ8(type) ? GgmlType::kQ8_0 : type;
    Require(uploaded->type == expected,
            "dense upload produced the wrong encoding");
    const std::size_t expected_row =
        gufo::core::EncodedSizeBytes(expected, kHidden);
    Require(uploaded->cols == kHidden && uploaded->rows == kVocab,
            "uploaded dense tensor changed shape");
    const std::size_t uploaded_bytes = expected_row * kVocab;
    std::vector<std::uint8_t> host(uploaded_bytes);
    CheckHip(hipMemcpy(host.data(), uploaded->data, uploaded_bytes,
                       hipMemcpyDeviceToHost),
             "dense upload readback");
    if (UsesExactLegacyConversion(type)) {
      std::vector<std::uint8_t> reference;
      ReferenceLegacyRow(*tensor, reference);
      Require(reference.size() == expected_row &&
                  std::memcmp(reference.data(), host.data(), expected_row) == 0,
              "legacy dense conversion bytes changed");
    }

    const auto weight_type =
        gufo::models::qwen4exp::rocm::SmallType(uploaded->type);
    if (expected == GgmlType::kF32)
      Require(weight_type == gufo::models::qwen4exp::rocm::WeightType::kF32,
              "SmallType rejected F32");
    else if (expected == GgmlType::kF16)
      Require(weight_type == gufo::models::qwen4exp::rocm::WeightType::kF16,
              "SmallType rejected F16");
    else if (expected == GgmlType::kBF16)
      Require(weight_type == gufo::models::qwen4exp::rocm::WeightType::kBF16,
              "SmallType rejected BF16");
    else
      Require(weight_type == gufo::models::qwen4exp::rocm::WeightType::kQ8_0,
              "SmallType rejected Q8_0");

    // Tiny gather: token 0 from the uploaded row must match the CPU decode.
    TensorRef uploaded_host;
    uploaded_host.data = host.data();
    uploaded_host.type = uploaded->type;
    uploaded_host.cols = uploaded->cols;
    uploaded_host.rows = uploaded->rows;
    std::vector<float> expected_row_values(kHidden);
    gufo::models::qwen4exp::cpu::DequantizeRow(uploaded_host, 0, 0,
                                               expected_row_values.data());
    std::int32_t* tokens = nullptr;
    float* result = nullptr;
    CheckHip(hipMalloc(&tokens, sizeof(std::int32_t)), "token allocation");
    CheckHip(hipMalloc(&result, kHidden * sizeof(float)), "result allocation");
    const std::int32_t token = 0;
    CheckHip(hipMemcpy(tokens, &token, sizeof(token), hipMemcpyHostToDevice),
             "token upload");
    gufo::models::qwen4exp::rocm::EmbedTokens(
        uploaded->data, weight_type, tokens, result, 1,
        static_cast<std::uint32_t>(kHidden), 1, nullptr);
    CheckHip(hipGetLastError(), "embedding gather");
    std::vector<float> gathered(kHidden);
    CheckHip(hipMemcpy(gathered.data(), result, kHidden * sizeof(float),
                       hipMemcpyDeviceToHost),
             "embedding readback");
    for (std::size_t i = 0; i < kHidden; ++i) {
      const float tolerance =
          1.0e-5F * std::max(1.0F, std::fabs(expected_row_values[i]));
      Require(std::fabs(gathered[i] - expected_row_values[i]) <= tolerance,
              "embedding gather value mismatch");
    }
    CheckHip(hipFree(result), "result free");
    CheckHip(hipFree(tokens), "token free");
    CheckHip(hipFree(uploaded->data), "uploaded dense free");
  }
}

void CheckMtpProjectionAccounting(GgmlType type) {
  constexpr std::uint64_t kCols = 512;
  constexpr std::uint64_t kRows = 2;
  const std::uint64_t row_bytes = gufo::core::EncodedSizeBytes(type, kCols);
  std::vector<std::uint8_t> data(static_cast<std::size_t>(row_bytes * kRows));
  TensorRef tensor;
  tensor.data = data.data();
  tensor.type = type;
  tensor.cols = kCols;
  tensor.rows = kRows;
  tensor.experts = 1;
  tensor.shard = gufo::models::qwen4exp::kHostShard;
  tensor.name = "test.nextn_eh_proj.weight";
  std::string error;
  const auto accounting =
      gufo::models::qwen4exp::rocm::DeviceModelTestAccess::SplitMtpProjection(
          tensor, &error);
  Require(accounting.has_value(), error.c_str());
  Require((*accounting)[0] == (*accounting)[1],
          "MTP projection measurement does not match upload bytes");
  Require((*accounting)[0] != 0, "MTP projection accounting is empty");
}

}  // namespace

int main() {
  try {
    for (const auto type :
         {GgmlType::kF32, GgmlType::kF16, GgmlType::kBF16, GgmlType::kQ8_0,
          GgmlType::kIQ4_NL, GgmlType::kQ5_K, GgmlType::kQ6_K, GgmlType::kQ4_K,
          GgmlType::kQ5_1, GgmlType::kIQ3_S, GgmlType::kIQ4_XS}) {
      CheckFormat(type);
    }
    for (const auto type : {GgmlType::kQ5_K, GgmlType::kQ4_K, GgmlType::kIQ4_XS,
                            GgmlType::kQ8_0}) {
      CheckMtpProjectionAccounting(type);
    }
    std::cout << "token_embedding_quant_test: all dense formats bind, upload, "
                 "dispatch and gather correctly, and MTP projection "
                 "measurement matches upload\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "token_embedding_quant_test: " << error.what() << '\n';
    return 1;
  }
}
