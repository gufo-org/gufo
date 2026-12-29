#include "src/formats/gguf/cpp/gguf_reader.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "src/platform/os/mapped_file.hpp"
#include "src/platform/os/mapped_prefetch.hpp"
#include "src/runtime/model/model_config.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"
#include "tests/fixtures/gguf_builder.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {

using gufo::test_fixture::GgufBuilder;

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "Assertion failed: " << msg << "\n";
    std::exit(1);
  }
}

void TestBasicGgufParsing() {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "qwen35");
  builder.AddMetadataString("general.name", "qwen3.5-4b-text");
  builder.AddMetadataUint32("qwen35.block_count", 36);
  builder.AddMetadataUint32("qwen35.embedding_length", 2560);
  builder.AddMetadataUint32("qwen35.feed_forward_length", 9728);
  builder.AddMetadataUint32("qwen35.attention.head_count", 20);
  builder.AddMetadataUint32("qwen35.attention.head_count_kv", 4);
  builder.AddMetadataUint32("qwen35.attention.key_length", 128);
  builder.AddMetadataUint32("qwen35.context_length", 32768);
  builder.AddMetadataUint32("qwen35.full_attention_interval", 4);
  builder.AddMetadataFloat32("qwen35.rope.freq_base", 1000000.0F);
  builder.AddMetadataInt32Array("qwen35.rope.dimension_sections",
                                {64, 0, 0, 0});

  builder.AddTensor("token_embd.weight", {2560, 8}, gufo::core::GgmlType::kBF16,
                    0);
  builder.AddTensor("blk.0.attn_q.weight", {256, 8},
                    gufo::core::GgmlType::kQ4_K, 64);
  builder.AddTensor("mtp.0.proj.weight", {256, 8}, gufo::core::GgmlType::kQ8_0,
                    128);

  auto binary = builder.Build(512);

  std::string err;
  auto reader =
      gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &err);
  Expect(reader != nullptr, "Reader open succeeds: " + err);
  Expect(reader->GetVersion() == 3, "GGUF version 3");
  Expect(reader->GetTensorCount() == 3, "3 tensors parsed");
  Expect(reader->GetMetadataCount() == 12, "12 metadata entries");

  // Metadata retrieval
  Expect(reader->GetMetadataString("general.architecture") == "qwen35",
         "Architecture is qwen35");
  Expect(reader->GetMetadataUint32("qwen35.block_count") == 36, "36 layers");
  Expect(reader->GetMetadataUint32("qwen35.embedding_length") == 2560,
         "Hidden size 2560");
  const auto* rope_sections =
      reader->FindMetadata("qwen35.rope.dimension_sections");
  Expect(rope_sections != nullptr, "signed integer array found");
  Expect(
      std::holds_alternative<std::vector<std::int64_t>>(rope_sections->value),
      "signed integer array retains its type");
  Expect(std::get<std::vector<std::int64_t>>(rope_sections->value) ==
             std::vector<std::int64_t>({64, 0, 0, 0}),
         "signed integer array values match");

  // Tensor inspection
  const auto* t0 = reader->FindTensor("token_embd.weight");
  Expect(t0 != nullptr, "token_embd.weight found");
  Expect(t0->dimensions.size() == 2, "2 dimensions");
  Expect(t0->dimensions[0] == 2560 && t0->dimensions[1] == 8,
         "Dimensions match");
  Expect(t0->type == gufo::core::GgmlType::kBF16, "BF16 type");
  Expect(t0->data != nullptr, "Valid memory mapped data pointer");

  const auto* t1 = reader->FindTensor("blk.0.attn_q.weight");
  Expect(t1 != nullptr, "blk.0.attn_q.weight found");
  Expect(t1->type == gufo::core::GgmlType::kQ4_K, "Q4_K type");

  // MTP presence
  Expect(reader->HasMtpTensors(), "MTP tensors detected");
  Expect(!reader->HasVisionTensors(), "No vision tensors");

  // ExtractQwenConfig assertions moved with the function to
  // tests/families/qwen/qwen_config_test.cpp.
}

void WriteBinaryFile(const std::filesystem::path& path,
                     const std::vector<std::uint8_t>& data) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
  Expect(out.good(), "Write GGUF test shard");
}

void TestSplitGgufDiscovery() {
  // Declared first, so it is removed after the readers unmap its files.
  TemporaryDirectory temp("gufo-gguf-reader");
  const auto& temp_dir = temp.path();
  const auto first_path = temp_dir / "model-00001-of-00002.gguf";
  const auto second_path = temp_dir / "model-00002-of-00002.gguf";

  GgufBuilder first;
  first.AddMetadataString("general.architecture", "qwen35");
  first.AddMetadataStringArray("tokenizer.ggml.tokens", {"one", "two"});
  first.AddMetadataUint32("split.no", 0);
  first.AddMetadataUint32("split.count", 2);
  first.AddMetadataInt32("split.tensors.count", 2);
  first.AddTensor("token_embd.weight", {8, 4}, gufo::core::GgmlType::kBF16, 0);

  GgufBuilder second;
  second.AddMetadataUint32("split.no", 1);
  second.AddMetadataUint32("split.count", 2);
  second.AddMetadataInt32("split.tensors.count", 2);
  second.AddTensor("output_norm.weight", {4}, gufo::core::GgmlType::kF32, 0);

  WriteBinaryFile(first_path, first.Build(128));
  WriteBinaryFile(second_path, second.Build(128));

  std::string err;
  const auto reader = gufo::core::GgufReader::OpenFile(second_path, &err);
  Expect(reader != nullptr, "Split reader opens from any shard: " + err);
  Expect(reader->GetMetadataStringArray("tokenizer.ggml.tokens") ==
             std::vector<std::string_view>{"one", "two"},
         "Split reader retains the first shard's tokenizer metadata");
  Expect(reader->GetTensorCount() == 2, "Split reader merges tensor indexes");
  Expect(reader->FindTensor("token_embd.weight") != nullptr,
         "Tensor from first shard found");
  Expect(reader->FindTensor("output_norm.weight") != nullptr,
         "Tensor from second shard found");
  Expect(reader->GetMappedRegions().size() == 2,
         "Split reader exposes two mapped regions");
  Expect(reader->GetData() == nullptr,
         "Split reader has no single contiguous backing pointer");
}

void TestZeroSplitCountIsSingleFile() {
  // Some writers record split.count = 0 for a one-file model. llama.cpp reads
  // that as "not split", and so does the reader: the file opens whole rather
  // than being rejected before any provider can probe it.
  // Declared first, so it is removed after the readers unmap its files.
  TemporaryDirectory temp("gufo-gguf-zero-split");
  const auto& temp_dir = temp.path();
  const auto path = temp_dir / "model.gguf";

  GgufBuilder single;
  single.AddMetadataString("general.architecture", "qwen4exp");
  single.AddMetadataUint32("split.count", 0);
  single.AddTensor("token_embd.weight", {32, 4}, gufo::core::GgmlType::kF32, 0);
  WriteBinaryFile(path, single.Build(32));

  std::string err;
  {
    // Unmapped before the file is rewritten, which Windows refuses while a
    // view of it is open.
    const auto reader = gufo::core::GgufReader::OpenFile(path, &err);
    Expect(reader != nullptr, "split.count = 0 opens as a single file: " + err);
    Expect(reader != nullptr && reader->GetTensorCount() == 1,
           "single file keeps its tensor");
    Expect(reader != nullptr && reader->GetMappedRegions().size() == 1,
           "single file maps one region");
  }

  GgufBuilder bogus;
  bogus.AddMetadataUint32("split.count", 65536);
  bogus.AddTensor("token_embd.weight", {32, 4}, gufo::core::GgmlType::kF32, 0);
  WriteBinaryFile(path, bogus.Build(32));
  err.clear();
  Expect(gufo::core::GgufReader::OpenFile(path, &err) == nullptr,
         "split.count above 65535 is still rejected");
}

void TestRejectedSingleFileKeepsAllowance() {
  GgufBuilder split;
  split.AddMetadataUint32("split.count", 2);
  split.AddTensor("token_embd.weight", {32, 4}, gufo::core::GgmlType::kF32, 0);
  const auto bytes = split.Build(32);
  std::size_t allowance = 1 << 20;
  std::string err;
  Expect(!gufo::core::GgufReader::OpenMemory(
             bytes.data(), bytes.size(), &err,
             {.single_file = true, .descriptor_allowance = &allowance}),
         "single_file rejects a split declaration");
  Expect(allowance == 1 << 20, "a rejected file keeps the allowance");
  GgufBuilder single;
  single.AddTensor("token_embd.weight", {32, 4}, gufo::core::GgmlType::kF32, 0);
  const auto whole = single.Build(32);
  Expect(gufo::core::GgufReader::OpenMemory(
             whole.data(), whole.size(), &err,
             {.single_file = true, .descriptor_allowance = &allowance}) &&
             allowance < 1 << 20,
         "an accepted file consumes the allowance: " + err);
}

void TestTensorlessFirstShard() {
  // Unsloth's engram repack stores only metadata in shard 1 and ends it right
  // after the header, without padding to the data alignment.
  // Declared first, so it is removed after the readers unmap its files.
  TemporaryDirectory temp("gufo-gguf-tensorless");
  const auto& temp_dir = temp.path();
  const auto first_path = temp_dir / "model-00001-of-00002.gguf";
  const auto second_path = temp_dir / "model-00002-of-00002.gguf";

  GgufBuilder first;
  first.AddMetadataUint32("split.no", 0);
  first.AddMetadataUint32("split.count", 2);
  first.AddMetadataInt32("split.tensors.count", 1);
  first.AddMetadataString("general.architecture", "qwen35");
  auto first_bytes = first.Build(0);
  while (!first_bytes.empty() && first_bytes.back() == 0)
    first_bytes.pop_back();
  Expect(first_bytes.size() % 32 != 0, "Tensorless shard ends unaligned");

  GgufBuilder second;
  second.AddMetadataUint32("split.no", 1);
  second.AddMetadataUint32("split.count", 2);
  second.AddMetadataInt32("split.tensors.count", 1);
  second.AddTensor("token_embd.weight", {32, 4}, gufo::core::GgmlType::kQ8_0,
                   0);

  WriteBinaryFile(first_path, first_bytes);
  WriteBinaryFile(second_path, second.Build(0));

  std::string err;
  const auto shard = gufo::core::GgufReader::OpenMemory(
      first_bytes.data(), first_bytes.size(), &err);
  Expect(shard != nullptr, "Unpadded tensorless GGUF opens: " + err);
  Expect(shard->GetTensorCount() == 0, "Tensorless GGUF has no tensors");

  const auto reader = gufo::core::GgufReader::OpenFile(first_path, &err);
  Expect(reader != nullptr, "Split set with tensorless shard opens: " + err);
  Expect(reader->GetTensorCount() == 1, "Tensor shard supplies the tensor");
  Expect(reader->FindTensor("token_embd.weight") != nullptr,
         "Tensor from second shard found");
  Expect(reader->GetMetadataString("general.architecture") == "qwen35",
         "Metadata comes from the tensorless first shard");
}

void TestQuantizationLabel() {
  // The label the benchmark table prints, derived from the tensor table rather
  // than from `general.file_type`: the Unsloth UD-Q8_K_XL artifact records
  // ftype 15 (Q4_K_M) over Q8_0 weights, so a recorded ftype cannot be trusted
  // and must not override what the tensors say.
  {
    GgufBuilder builder;
    builder.AddMetadataString("general.architecture", "qwen35");
    builder.AddMetadataUint32("general.file_type", 15);
    builder.AddTensor("token_embd.weight", {256, 256},
                      gufo::core::GgmlType::kQ8_0, 0);
    builder.AddTensor("blk.0.attn_norm.weight", {64},
                      gufo::core::GgmlType::kF32, 64);
    builder.AddTensor("blk.1.attn_norm.weight", {64},
                      gufo::core::GgmlType::kF32, 128);
    builder.AddTensor("blk.2.attn_norm.weight", {64},
                      gufo::core::GgmlType::kF32, 192);
    auto binary = builder.Build(512);
    std::string err;
    auto reader =
        gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &err);
    Expect(reader != nullptr, "Q8_0 label reader opens: " + err);
    Expect(reader->GetQuantizationLabel() == "Q8_0",
           "dominant type beats a stale ftype and F32 norms outnumbering it");
  }
  {
    // A mixed shard: no single format holds four fifths of the weights, so the
    // label has to say so instead of claiming the file is its largest format.
    GgufBuilder builder;
    builder.AddMetadataString("general.architecture", "qwen35");
    builder.AddTensor("blk.0.ffn_up.weight", {256, 16},
                      gufo::core::GgmlType::kQ5_K, 0);
    builder.AddTensor("blk.0.ffn_gate.weight", {256, 8},
                      gufo::core::GgmlType::kIQ4_XS, 64);
    builder.AddTensor("blk.0.attn_qkv.weight", {256, 4},
                      gufo::core::GgmlType::kQ4_K, 128);
    auto binary = builder.Build(512);
    std::string err;
    auto reader =
        gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &err);
    Expect(reader != nullptr, "mixed label reader opens: " + err);
    Expect(reader->GetQuantizationLabel() == "Q5_K mixed",
           "a shard with no dominant format is reported as mixed");
  }
  {
    // Every GGML importance format opens with its block geometry, so a
    // public mix fails at the model's binder (if at all), not at open.
    struct Format {
      gufo::core::GgmlType type;
      std::uint64_t block_bytes;
    };
    for (const Format f : {Format{gufo::core::GgmlType::kIQ2_XXS, 66},
                           Format{gufo::core::GgmlType::kIQ2_XS, 74},
                           Format{gufo::core::GgmlType::kIQ2_S, 82},
                           Format{gufo::core::GgmlType::kIQ3_XXS, 98},
                           Format{gufo::core::GgmlType::kIQ3_S, 110},
                           Format{gufo::core::GgmlType::kIQ1_S, 50},
                           Format{gufo::core::GgmlType::kIQ1_M, 56}}) {
      GgufBuilder builder;
      builder.AddMetadataString("general.architecture", "qwen35");
      builder.AddTensor("blk.0.ffn_up.weight", {512, 3}, f.type, 0);
      auto binary = builder.Build(512);
      std::string err;
      auto reader = gufo::core::GgufReader::OpenMemory(binary.data(),
                                                       binary.size(), &err);
      const std::string name(gufo::core::ToString(f.type));
      Expect(reader != nullptr, name + " tensor opens: " + err);
      const auto* t = reader->FindTensor("blk.0.ffn_up.weight");
      Expect(t != nullptr && t->type == f.type &&
                 t->size_bytes == 2 * 3 * f.block_bytes,
             name + " tensor keeps its type and block size");
    }
  }
  {
    GgufBuilder builder;
    builder.AddMetadataString("general.architecture", "qwen35");
    builder.AddTensor("blk.0.ffn_up.weight", {256, 256},
                      gufo::core::GgmlType::kBF16, 0);
    auto binary = builder.Build(512);
    std::string err;
    auto reader =
        gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &err);
    Expect(reader != nullptr, "BF16 label reader opens: " + err);
    Expect(reader->GetQuantizationLabel() == "BF16",
           "a single-format artifact is named without a suffix");
  }
}

void TestMalformedGgufRejection() {
  // Bad magic
  const std::uint8_t bad_magic[24] = {'N', 'O', 'P', 'E', 3, 0, 0, 0};
  std::string err;
  auto r1 =
      gufo::core::GgufReader::OpenMemory(bad_magic, sizeof(bad_magic), &err);
  Expect(r1 == nullptr, "Bad magic rejected");

  // Truncated buffer
  const std::uint8_t truncated[10] = {'G', 'G', 'U', 'F'};
  auto r2 =
      gufo::core::GgufReader::OpenMemory(truncated, sizeof(truncated), &err);
  Expect(r2 == nullptr, "Truncated buffer rejected");
}

void TestHostileHeaders() {
  const auto rejects = [](const std::vector<std::uint8_t>& bytes) {
    std::string error;
    Expect(
        !gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error),
        "malformed GGUF must fail closed");
    Expect(!error.empty(), "failed parse explains rejection");
  };
  const auto patch = [](auto& bytes, std::size_t offset, auto value) {
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
  };
  for (std::size_t offset : {8U, 16U}) {
    auto bytes = GgufBuilder{}.Build(0);
    patch(bytes, offset, UINT64_MAX);
    rejects(bytes);
  }
  for (std::uint32_t alignment : {0U, 3U, UINT32_MAX}) {
    GgufBuilder builder;
    builder.AddMetadataUint32("general.alignment", alignment);
    rejects(builder.Build());
  }
  {
    GgufBuilder builder;
    builder.AddMetadataString("x", "y");
    auto original = builder.Build();
    for (std::size_t offset : {24U, 37U}) {
      auto bytes = original;
      patch(bytes, offset, UINT64_MAX);
      rejects(bytes);
    }
    auto bytes = original;
    patch(bytes, 33, std::uint32_t{0x108});  // Must not truncate to STRING.
    rejects(bytes);
  }
  for (const auto type :
       {gufo::core::GgufValueType::kString, gufo::core::GgufValueType::kUint64,
        gufo::core::GgufValueType::kInt32,
        gufo::core::GgufValueType::kFloat32}) {
    GgufBuilder builder;
    builder.AddMetadataArray<std::uint64_t>("x", type, {});
    auto bytes = builder.Build();
    patch(bytes, 41, UINT64_MAX);
    rejects(bytes);
  }
  {
    GgufBuilder builder;
    builder.AddMetadataUint32("x", 0);
    builder.AddMetadataUint32("x", 1);
    rejects(builder.Build());
  }
  {
    GgufBuilder builder;
    builder.AddTensor("x", {32}, gufo::core::GgmlType::kQ8_0, 0);
    auto original = builder.Build(34);
    auto bytes = original;
    bytes.pop_back();
    rejects(bytes);  // Tensor start fits, final byte does not.
    bytes = original;
    patch(bytes, 37, UINT64_MAX);  // Dimension/product overflow.
    rejects(bytes);
    bytes = original;
    patch(bytes, 45, std::uint32_t{0x10008});  // No narrowing of storage type.
    rejects(bytes);
    bytes = original;
    patch(bytes, 49, UINT64_MAX);  // Tensor offset overflow.
    rejects(bytes);
    bytes = original;
    patch(bytes, 49, std::uint64_t{1});  // Unaligned offset.
    rejects(bytes);
  }
}

void TestVisionMetadataArrays() {
  GgufBuilder builder;
  builder.AddMetadataArray<float>("clip.vision.image_mean",
                                  gufo::core::GgufValueType::kFloat32,
                                  {0.5F, 0.5F, 0.5F});
  builder.AddMetadataArray<double>(
      "float64-array", gufo::core::GgufValueType::kFloat64, {1.25, -0.25});
  builder.AddMetadataArray<std::uint8_t>("clip.vision.is_deepstack_layers",
                                         gufo::core::GgufValueType::kBool,
                                         {0, 1, 0});
  auto bytes = builder.Build();
  auto reader = gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size());
  Expect(reader != nullptr, "vision metadata parses");
  Expect(std::get<std::vector<double>>(
             reader->FindMetadata("clip.vision.image_mean")->value) ==
             std::vector<double>({0.5, 0.5, 0.5}),
         "vision normalization metadata is retained");
  Expect(std::get<std::vector<double>>(
             reader->FindMetadata("float64-array")->value) ==
             std::vector<double>({1.25, -0.25}),
         "float64 array precision is retained");
  Expect(std::get<std::vector<std::uint64_t>>(
             reader->FindMetadata("clip.vision.is_deepstack_layers")->value) ==
             std::vector<std::uint64_t>({0, 1, 0}),
         "deepstack flags are retained");
}

void TestNarrowIntegerArrays() {
  // Writers store small integer lists in the narrowest type. Each width must
  // decode, and an array must never read back as a scalar.
  using gufo::core::GgufValueType;
  GgufBuilder builder;
  builder.AddMetadataArray<std::uint8_t>("u8", GgufValueType::kUint8,
                                         {0, 255, 7});
  builder.AddMetadataArray<std::uint16_t>("u16", GgufValueType::kUint16,
                                          {65535, 2});
  builder.AddMetadataArray<std::int8_t>("i8", GgufValueType::kInt8, {-128, 5});
  builder.AddMetadataArray<std::int16_t>("i16", GgufValueType::kInt16,
                                         {-32768, 32767});
  auto bytes = builder.Build();
  auto reader = gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size());
  Expect(reader != nullptr, "narrow integer arrays parse");
  Expect(
      std::get<std::vector<std::uint64_t>>(reader->FindMetadata("u8")->value) ==
          std::vector<std::uint64_t>({0, 255, 7}),
      "uint8 array is decoded");
  Expect(std::get<std::vector<std::uint64_t>>(
             reader->FindMetadata("u16")->value) ==
             std::vector<std::uint64_t>({65535, 2}),
         "uint16 array is decoded");
  Expect(
      std::get<std::vector<std::int64_t>>(reader->FindMetadata("i8")->value) ==
          std::vector<std::int64_t>({-128, 5}),
      "int8 array is decoded with its sign");
  Expect(
      std::get<std::vector<std::int64_t>>(reader->FindMetadata("i16")->value) ==
          std::vector<std::int64_t>({-32768, 32767}),
      "int16 array is decoded with its sign");
  Expect(!reader->GetMetadataUint32("u8") && !reader->GetMetadataUint64("i16"),
         "an integer array is not a scalar");
}

void TestIntegerRoutingTensor() {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "test");
  // Token-to-expert routing tables are dense int32 rows, not quantized ones.
  builder.AddTensor("blk.0.ffn_gate_tid2eid.weight", {6, 64},
                    gufo::core::GgmlType::kI32, 0);
  auto bytes = builder.Build(6 * 64 * sizeof(std::int32_t));
  std::string error;
  auto reader =
      gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  Expect(reader != nullptr, "integer expert routing table loads: " + error);
  const auto* table = reader->FindTensor("blk.0.ffn_gate_tid2eid.weight");
  Expect(table && table->type == gufo::core::GgmlType::kI32 &&
             table->size_bytes == 6 * 64 * sizeof(std::int32_t),
         "integer routing payload retains its storage type and exact extent");
  bytes.pop_back();
  Expect(
      !gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error),
      "truncated integer routing table is rejected");
  Expect(gufo::core::EncodedSizeBytes(
             gufo::core::GgmlType::kI32,
             std::numeric_limits<std::size_t>::max() / 4 + 1) == 0,
         "integer routing extent overflow is rejected");
}

// Padding past the second dimension is dropped. Every other 1 is a real size.
void TestTrailingSingletonDimsStripped() {
  using Dims = std::vector<std::uint64_t>;
  struct Case {
    std::string_view name;
    Dims stored, read;
  };
  const std::vector<Case> cases{
      {"padded_matrix", {8, 4, 1, 1}, {8, 4}},
      {"padded_experts", {8, 4, 2, 1}, {8, 4, 2}},
      {"padded_vector", {8, 1, 1, 1}, {8, 1}},
      {"rank1_lora_a", {8, 1}, {8, 1}},
      {"rank1_lora_b", {1, 8}, {1, 8}},
      {"inner_ones", {8, 1, 1, 2}, {8, 1, 1, 2}},
      {"vector", {8}, {8}},
      {"scalar", {1}, {1}},
  };
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "test");
  std::uint64_t offset = 0;
  for (const auto& c : cases) {
    builder.AddTensor(c.name, c.stored, gufo::core::GgmlType::kF32, offset);
    offset += 256;
  }
  const auto bytes = builder.Build(offset);
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  Expect(reader != nullptr, "padded shapes load: " + error);
  for (const auto& c : cases) {
    const auto* tensor = reader->FindTensor(c.name);
    std::uint64_t count = 1;
    for (const auto d : c.stored)
      count *= d;
    Expect(tensor && tensor->dimensions == c.read &&
               tensor->size_bytes == count * sizeof(float),
           "shape and size of " + std::string(c.name));
  }
}

// A layout core cannot size opens only on request, with each such tensor
// spanning the bytes the file reserves for it.
void TestUnsizedTensors() {
  using gufo::core::GgmlType;
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "custom");
  // Q4_K rows must be whole 256-element blocks; 100 columns are not.
  builder.AddTensor("odd_shape.weight", {100, 2}, GgmlType::kQ4_K, 0);
  builder.AddTensor("plain.weight", {8}, GgmlType::kF32, 256);
  builder.AddTensor("unknown_type.weight", {64}, static_cast<GgmlType>(200),
                    288);
  const auto bytes = builder.Build(288 + 96);
  std::string error;
  Expect(
      !gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error) &&
          error ==
              "Invalid GGUF tensor shape or unsupported storage type: "
              "odd_shape.weight",
      "unsized tensors are rejected by default");
  auto reader = gufo::core::GgufReader::OpenMemory(
      bytes.data(), bytes.size(), &error, {.allow_unsized_tensors = true});
  Expect(reader != nullptr, "unsized tensors open on request: " + error);
  const auto* odd = reader->FindTensor("odd_shape.weight");
  const auto* plain = reader->FindTensor("plain.weight");
  const auto* unknown = reader->FindTensor("unknown_type.weight");
  Expect(odd && !odd->sized && odd->size_bytes == 256 && odd->data != nullptr,
         "an unsized tensor reaches the next tensor's offset");
  Expect(plain && plain->sized && plain->size_bytes == 8 * sizeof(float),
         "sized tensors keep their exact extent");
  Expect(unknown && !unknown->sized && unknown->size_bytes == 96,
         "the last unsized tensor reaches the end of the data");
  Expect(reader->FirstUnsizedTensor() == odd &&
             reader->UnsizedTensorError() ==
                 "Invalid GGUF tensor shape or unsupported storage type: "
                 "odd_shape.weight",
         "the reader names the first unsized tensor");

  GgufBuilder sized;
  sized.AddMetadataString("general.architecture", "custom");
  sized.AddTensor("plain.weight", {8}, GgmlType::kF32, 0);
  const auto sized_bytes = sized.Build(32);
  const auto plain_reader = gufo::core::GgufReader::OpenMemory(
      sized_bytes.data(), sized_bytes.size(), &error,
      {.allow_unsized_tensors = true});
  Expect(plain_reader && plain_reader->FirstUnsizedTensor() == nullptr &&
             plain_reader->UnsizedTensorError().empty(),
         "a fully sized file reports no unsized tensor");
}

// The truncated-mapping failure needs POSIX file semantics and lives in
// gguf_reader_posix_test.cpp.
void TestMappedPrefetch() {
  TemporaryDirectory temp("gufo-prefetch");
  const auto path = temp.path() / "fixture.bin";
  constexpr std::size_t bytes = (17U << 20) + 7;
  const char marker = 'Q';
  {
    std::ofstream out(path, std::ios::binary);
    Expect(out.good(), "create prefetch fixture");
  }
  std::filesystem::resize_file(path, bytes);
  {
    std::fstream out(path, std::ios::in | std::ios::out | std::ios::binary);
    out.seekp(static_cast<std::streamoff>(bytes - 1));
    out.put(marker);
    Expect(out.good(), "write tail marker");
  }
  std::string error;
  auto mapping = gufo::platform::ReadOnlyMappedFile::Open(path, &error);
  Expect(mapping.valid() && mapping.size() == bytes,
         "map prefetch fixture: " + error);
  const auto* data = reinterpret_cast<const char*>(mapping.data());
  gufo::core::PrefaultMappedRange(data + 13, bytes - 13);
  Expect(data[13] == 0 && data[bytes - 1] == marker,
         "parallel unaligned prefetch preserves the complete readable range");
  gufo::core::PrefaultMappedRange(nullptr, 0);
  // Unmapped before the directory is removed.
  mapping.Close();
}

}  // namespace

int main() {
  TestMappedPrefetch();
  TestIntegerRoutingTensor();
  TestTrailingSingletonDimsStripped();
  TestUnsizedTensors();
  TestVisionMetadataArrays();
  TestNarrowIntegerArrays();
  std::cout << "Running GgufReader unit tests...\n";
  TestBasicGgufParsing();
  TestSplitGgufDiscovery();
  TestZeroSplitCountIsSingleFile();
  TestRejectedSingleFileKeepsAllowance();
  TestTensorlessFirstShard();
  TestQuantizationLabel();
  TestMalformedGgufRejection();
  TestHostileHeaders();
  std::cout << "All GgufReader tests passed successfully!\n";
  return 0;
}
