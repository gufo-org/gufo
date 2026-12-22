// A GGUF whose MTP draft block is quantized outside the runtime's supported
// set is rejected at load by the shared binder; the rejection has to name the
// tensor and point at the --mtp-model Q8_0 sidecar fix. CPU-only: synthetic
// GGUFs in memory, on the Flash-Next geometry the family config test pins,
// with shapes named as literals like that test's expectations.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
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

// A draft block bound in supported formats up to and including `last`,
// which is stored as `last_type`; the binder stops at the first failure, so
// the rejection under test is the one for `last`. Payloads follow each
// other at 32-byte alignment.
std::vector<std::uint8_t> DraftBlockUpTo(const std::string& last,
                                         gufo::core::GgmlType last_type) {
  using gufo::core::GgmlType;
  struct Tensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type;
  };
  // Flash-Next geometry: hidden 2560, hc_dim 10240, low rank 320, 4 streams,
  // 24 query heads of 256, 2 KV heads, indexer 4 x 128, 512 experts of 640.
  const std::vector<Tensor> tensors = {
      {"blk.48.hc_attn_norm.weight", {10240}, GgmlType::kF32},
      {"blk.48.hc_attn_down_inject.weight", {10240, 324}, GgmlType::kQ8_0},
      {"blk.48.hc_attn_up.weight", {320, 10240}, GgmlType::kQ8_0},
      {"blk.48.hc_ffn_norm.weight", {10240}, GgmlType::kF32},
      {"blk.48.hc_ffn_down_inject.weight", {10240, 324}, GgmlType::kQ8_0},
      {"blk.48.hc_ffn_up.weight", {320, 10240}, GgmlType::kQ8_0},
      {"blk.48.attn_q.weight", {2560, 12288}, GgmlType::kQ5_K},
      {"blk.48.attn_k.weight", {2560, 512}, GgmlType::kQ8_0},
      {"blk.48.attn_v.weight", {2560, 512}, GgmlType::kQ8_0},
      {"blk.48.attn_output.weight", {6144, 2560}, GgmlType::kQ5_K},
      {"blk.48.attn_q_norm.weight", {256}, GgmlType::kF32},
      {"blk.48.attn_k_norm.weight", {256}, GgmlType::kF32},
      {"blk.48.indexer.q_proj.weight", {2560, 512}, GgmlType::kQ8_0},
      {"blk.48.indexer.k_proj.weight", {2560, 128}, GgmlType::kQ8_0},
      {"blk.48.indexer.q_norm.weight", {128}, GgmlType::kF32},
      {"blk.48.indexer.k_norm.weight", {128}, GgmlType::kF32},
      {"blk.48.ffn_gate_inp.weight", {2560, 512}, GgmlType::kF32},
      {"blk.48.ffn_gate_exps.weight", {2560, 640, 512}, GgmlType::kQ8_0},
  };
  GgufBuilder builder;
  AddMetadata(builder, 49, true);
  std::uint64_t offset = 0;
  for (const auto& t : tensors) {
    const bool is_last = t.name == last;
    const auto type = is_last ? last_type : t.type;
    builder.AddTensor(t.name, t.dims, type, offset);
    std::uint64_t elements = 1;
    for (const auto d : t.dims)
      elements *= d;
    offset += (gufo::core::EncodedSizeBytes(type, elements) + 31) / 32 * 32;
    if (is_last)
      break;
  }
  return builder.Build(0);
}

// Binds `bytes` as the draft block of `trunk` and expects the rejection of
// `tensor` in `format`, pointing at the Q8_0 sidecar.
void ExpectDraftRejected(const std::vector<std::uint8_t>& bytes,
                         const qfn::Config& trunk, const std::string& tensor,
                         const std::string& format) {
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  Expect(reader != nullptr, "draft reader opens: " + error);
  error.clear();
  const auto bound = qfn::MtpWeights::Bind(*reader, trunk, &error);
  Expect(!bound.has_value(), "a " + format + " " + tensor + " is rejected");
  Expect(error.find(tensor) != std::string::npos,
         "the rejection names " + tensor + ": " + error);
  Expect(error.find(format) != std::string::npos,
         "the rejection names " + format + ": " + error);
  Expect(error.find("--mtp-model") != std::string::npos,
         "the rejection points at --mtp-model: " + error);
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
  // Trunk layers of the 2-bit files accept Q4_K dense weights and IQ routed
  // experts; the draft block keeps the sidecar's formats only.
  ExpectDraftRejected(
      DraftBlockUpTo("blk.48.attn_q.weight", gufo::core::GgmlType::kQ4_K),
      *trunk, "blk.48.attn_q.weight", "Q4_K");
  ExpectDraftRejected(DraftBlockUpTo("blk.48.ffn_gate_exps.weight",
                                     gufo::core::GgmlType::kIQ2_XXS),
                      *trunk, "blk.48.ffn_gate_exps.weight", "IQ2_XXS");
  return 0;
}
