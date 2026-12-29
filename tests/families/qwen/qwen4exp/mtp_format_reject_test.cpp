// A GGUF whose MTP draft block is quantized outside the runtime's supported
// set is rejected at load by the shared binder; the rejection has to name the
// tensor and point at the --mtp-model Q8_0 sidecar fix. CPU-only: synthetic
// GGUFs in memory, on the Flash-Next geometry the family config test pins,
// with shapes named as literals like that test's expectations.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace qfn = gufo::models::qwen4exp;

using gufo::test_fixture::GgufBuilder;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

// The 48-trunk-layer metadata set; `sidecar` adds the nextn_predict_layers
// key a draft-shaped file carries. hc_dim is 4 * 2560 = 10240 and the fused
// HC mixer weight is [10240, 320 + 4], the shapes Config::HcDim() and the
// binder's Mixer() expect.
void AddMetadata(GgufBuilder& builder, std::uint32_t block_count,
                 bool sidecar) {
  builder.AddMetadataString("general.architecture", "qwen4exp");
  builder.AddMetadataUint32("qwen4exp.block_count", block_count);
  builder.AddMetadataUint32("qwen4exp.embedding_length", 2560);
  builder.AddMetadataUint32("qwen4exp.context_length", 262144);
  builder.AddMetadataUint32("qwen4exp.hyper_connection.count", 4);
  builder.AddMetadataUint32("qwen4exp.hyper_connection.low_rank", 320);
  builder.AddMetadataUint32("qwen4exp.full_attention_interval", 4);
  builder.AddMetadataUint32("qwen4exp.attention.head_count", 24);
  builder.AddMetadataUint32("qwen4exp.attention.head_count_kv", 2);
  builder.AddMetadataUint32("qwen4exp.attention.key_length", 256);
  builder.AddMetadataUint32("qwen4exp.rope.dimension_count", 64);
  builder.AddMetadataUint32("qwen4exp.attention.indexer.head_count", 4);
  builder.AddMetadataUint32("qwen4exp.attention.indexer.key_length", 128);
  builder.AddMetadataUint32("qwen4exp.attention.indexer.top_k", 2048);
  builder.AddMetadataUint32("qwen4exp.ssm.conv_kernel", 4);
  builder.AddMetadataUint32("qwen4exp.ssm.state_size", 128);
  builder.AddMetadataUint32("qwen4exp.ssm.group_count", 16);
  builder.AddMetadataUint32("qwen4exp.ssm.time_step_rank", 48);
  builder.AddMetadataUint32("qwen4exp.ssm.inner_size", 6144);
  builder.AddMetadataUint32("qwen4exp.expert_count", 512);
  builder.AddMetadataUint32("qwen4exp.expert_used_count", 10);
  builder.AddMetadataUint32("qwen4exp.expert_feed_forward_length", 640);
  builder.AddMetadataUint32("qwen4exp.expert_shared_feed_forward_length", 640);
  builder.AddMetadataFloat32("qwen4exp.attention.layer_norm_rms_epsilon",
                             1e-6F);
  builder.AddMetadataFloat32("qwen4exp.rope.freq_base", 1e7F);
  builder.AddMetadataArray<std::uint64_t>("qwen4exp.rope.dimension_sections",
                                          gufo::core::GgufValueType::kUint64,
                                          {11, 11, 10, 0});
  std::vector<std::uint64_t> ratios(block_count, 0);
  for (std::size_t i = 3; i < ratios.size(); i += 4)
    ratios[i] = 4;
  builder.AddMetadataArray<std::uint64_t>("qwen4exp.attention.compress_ratios",
                                          gufo::core::GgufValueType::kUint64,
                                          ratios);
  if (sidecar)
    builder.AddMetadataUint32("qwen4exp.nextn_predict_layers", 1);
}

int main() {
  // The draft block (index 48) stores its fused HC mixer weight in Q4_K
  // (the case from #1933): rejected at load, and the rejection has to carry
  // the user to --mtp-model.
  GgufBuilder sidecar;
  AddMetadata(sidecar, 49, true);
  sidecar.AddTensor("blk.48.hc_attn_norm.weight", {10240, 1},
                    gufo::core::GgmlType::kF32, 0);
  sidecar.AddTensor("blk.48.hc_attn_down_inject.weight", {10240, 324},
                    gufo::core::GgmlType::kQ4_K, 10240 * sizeof(float));
  const auto sidecar_bytes = sidecar.Build(0);

  GgufBuilder trunk_builder;
  AddMetadata(trunk_builder, 48, false);
  const auto trunk_bytes = trunk_builder.Build(0);

  std::string error;
  const auto trunk_reader = gufo::core::GgufReader::OpenMemory(
      trunk_bytes.data(), trunk_bytes.size(), &error);
  Expect(trunk_reader != nullptr, "trunk reader opens: " + error);
  const auto trunk = qfn::Config::FromGguf(*trunk_reader, true, &error);
  Expect(trunk.has_value(), "trunk config parses: " + error);

  const auto sidecar_reader = gufo::core::GgufReader::OpenMemory(
      sidecar_bytes.data(), sidecar_bytes.size(), &error);
  Expect(sidecar_reader != nullptr, "sidecar reader opens: " + error);

  error.clear();
  const auto bound = qfn::MtpWeights::Bind(*sidecar_reader, *trunk, &error);
  Expect(!bound.has_value(), "a Q4_K draft mixer must be rejected");
  Expect(error.find("blk.48.hc_attn_down_inject.weight") != std::string::npos,
         "the rejection names the tensor: " + error);
  Expect(error.find("Q4_K") != std::string::npos,
         "the rejection names the format: " + error);
  Expect(error.find("--mtp-model") != std::string::npos,
         "the rejection points at --mtp-model: " + error);
  Expect(error.find("Q8_0") != std::string::npos,
         "the rejection names the Q8_0 sidecar: " + error);

  // The same mixer in a format an extension registered binds: the first
  // rejection is then the next tensor, which this file does not have.
  gufo::quant::RegisterTensorFormat(
      {.id = 200,
       .name = "bytes",
       .block_cols = 1,
       .block_bytes = 1,
       .decode = [](const gufo::quant::TensorFormatMatrix& m,
                    std::uint64_t first_row, std::uint64_t rows,
                    float* out) noexcept {
         for (std::uint64_t i = 0; i < rows * m.cols; ++i)
           out[i] = static_cast<float>(m.data[first_row * m.cols + i]);
         return true;
       }});
  const auto bind = [&](std::string_view declared) {
    GgufBuilder builder;
    AddMetadata(builder, 49, true);
    if (!declared.empty())
      builder.AddMetadataString("gufo.format.200", declared);
    builder.AddTensor("blk.48.hc_attn_norm.weight", {10240, 1},
                      gufo::core::GgmlType::kF32, 0);
    builder.AddTensor("blk.48.hc_attn_down_inject.weight", {10240, 324},
                      static_cast<gufo::core::GgmlType>(200),
                      10240 * sizeof(float));
    const auto bytes = builder.Build(10240 * sizeof(float) + 10240 * 324);
    gufo::core::GgufOpenOptions options;
    options.allow_unsized_tensors = true;
    error.clear();
    const auto reader = gufo::core::GgufReader::OpenMemory(
        bytes.data(), bytes.size(), &error, options);
    Expect(reader != nullptr, "registered-format file opens: " + error);
    error.clear();
    Expect(!qfn::MtpWeights::Bind(*reader, *trunk, &error).has_value(),
           "the file has no other tensor");
  };
  bind("bytes");
  Expect(error == "missing tensor blk.48.hc_attn_up.weight",
         "a registered format binds: " + error);
  bind("");
  Expect(error == "missing tensor blk.48.hc_attn_up.weight",
         "a registered format binds without its key: " + error);
  bind("other");
  Expect(error.find("blk.48.hc_attn_down_inject.weight has unsupported") !=
             std::string::npos,
         "an id the file names as another format is rejected: " + error);
  return 0;
}
