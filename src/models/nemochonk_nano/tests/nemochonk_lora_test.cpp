// NemoChonk LoRA site table and GGUF registration checks. No GPU or model
// files: the adapter fixture uses synthetic tensors with the real names and
// shapes.
#include "src/models/nemochonk_nano/nemochonk_lora.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gufo/ext/experimental/lora_adapter.hpp>
#include <gufo/ext/experimental/text_lora.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_batch.hpp"
#include "src/models/nemochonk_nano/nemochonk_lora_adapter.hpp"
#include "src/models/nemochonk_nano/tests/nemochonk_gguf_builder.hpp"
#include "tests/support/doctest.hpp"

namespace {

using namespace gufo::models::nemochonk;
using gufo::lora::TextLayout;
using gufo::lora::TextSite;
using nemochonk_test::Kv;
using nemochonk_test::TensorSpec;
using nemochonk_test::Value;

const TextSite* Find(const std::vector<TextSite>& sites,
                     std::string_view name) {
  for (const auto& site : sites)
    if (site.name == name)
      return &site;
  return nullptr;
}

Config TestConfig() {
  Config c;
  c.n_layers = 3;
  c.blocks = {{Mixer::kGdp, Ffn::kMoe},
              {Mixer::kMqa, Ffn::kMoe},
              {Mixer::kGdp, Ffn::kDense}};
  return c;
}

TEST_CASE("NemoChonk LoRA sites match the trunk tensor shapes") {
  const Config c = TestConfig();
  const auto sites = LoraSites(c);
  CHECK(sites.size() == 34);
  CHECK(LoraSiteCount(c.n_layers) == 3 * kLoraSlots + 2);

  const auto* gdp_out = Find(sites, "blk.0.attn_output.weight");
  CHECK(gdp_out != nullptr);
  if (gdp_out) {
    CHECK(gdp_out->id == LoraSite(0, LoraSlot::kMixerOut));
    CHECK(gdp_out->layout == TextLayout::Dense);
    CHECK(gdp_out->inputs == Config::kGdpInner);
    CHECK(gdp_out->outputs == Config::kEmbd);
  }
  const auto expect_site = [&](std::string_view name, std::uint32_t layer,
                               LoraSlot slot, std::uint64_t inputs,
                               std::uint64_t outputs) {
    const auto* site = Find(sites, name);
    CHECK(site != nullptr);
    if (site) {
      CHECK(site->id == LoraSite(layer, slot));
      CHECK(site->layout == TextLayout::Dense);
      CHECK(site->inputs == inputs);
      CHECK(site->outputs == outputs);
    }
  };
  expect_site("blk.0.attn_q.weight", 0, LoraSlot::kAttnQ, Config::kEmbd,
              Config::kGdpQ);
  expect_site("blk.0.attn_k.weight", 0, LoraSlot::kAttnK, Config::kEmbd,
              Config::kGdpK);
  expect_site("blk.0.attn_v.weight", 0, LoraSlot::kAttnV, Config::kEmbd,
              Config::kGdpV);
  expect_site("blk.0.attn_gate.weight", 0, LoraSlot::kAttnGate, Config::kEmbd,
              Config::kGdpInner);
  expect_site("blk.0.ssm_alpha.weight", 0, LoraSlot::kSsmAlpha, Config::kEmbd,
              Config::kGdpHeads);
  expect_site("blk.0.ssm_beta.weight", 0, LoraSlot::kSsmBeta, Config::kEmbd,
              Config::kGdpBeta);
  CHECK(Find(sites, "blk.1.ssm_alpha.weight") == nullptr);
  CHECK(Find(sites, "blk.2.ffn_up_exps.weight") == nullptr);
  const auto* experts = Find(sites, "blk.1.ffn_down_exps.weight");
  REQUIRE(experts != nullptr);
  CHECK(experts->layout == TextLayout::ExpertStack);
  CHECK(experts->experts == Config::kExperts);
  CHECK(experts->inputs == Config::kExpertFf);
  CHECK(experts->outputs == Config::kLatent);
  expect_site("blk.0.ffn_up_shexp.weight", 0, LoraSlot::kFfnUpShexp,
              Config::kEmbd, Config::kExpertFf);
  expect_site("blk.0.ffn_down_shexp.weight", 0, LoraSlot::kFfnDownShexp,
              Config::kExpertFf, Config::kEmbd);
  expect_site("blk.0.ffn_latent_down.weight", 0, LoraSlot::kLatentDown,
              Config::kEmbd, Config::kLatent);
  expect_site("blk.0.ffn_latent_up.weight", 0, LoraSlot::kLatentUp,
              Config::kLatent, Config::kEmbd);
  expect_site("blk.1.attn_output.weight", 1, LoraSlot::kMixerOut, Config::kQ,
              Config::kEmbd);
  expect_site("blk.1.attn_q.weight", 1, LoraSlot::kAttnQ, Config::kEmbd,
              Config::kQ);
  expect_site("blk.1.attn_k.weight", 1, LoraSlot::kAttnK, Config::kEmbd,
              Config::kHeadDim);
  expect_site("blk.1.attn_v.weight", 1, LoraSlot::kAttnV, Config::kEmbd,
              Config::kHeadDim);
  expect_site("blk.1.ffn_up_shexp.weight", 1, LoraSlot::kFfnUpShexp,
              Config::kEmbd, Config::kExpertFf);
  expect_site("blk.2.ffn_up.weight", 2, LoraSlot::kFfnUp, Config::kEmbd,
              Config::kDenseFf);
  expect_site("blk.2.ffn_down.weight", 2, LoraSlot::kFfnDown, Config::kDenseFf,
              Config::kEmbd);
  CHECK(Find(sites, "blk.1.attn_gate.weight") == nullptr);
  CHECK(Find(sites, "blk.1.ffn_down.weight") == nullptr);
  CHECK(Find(sites, "blk.2.ffn_down_shexp.weight") == nullptr);
  const auto* output = Find(sites, "output.weight");
  CHECK(output != nullptr);
  if (output) {
    CHECK(output->id == LoraOutputSite(c.n_layers));
    CHECK(output->layout == TextLayout::Dense);
    CHECK(output->inputs == Config::kEmbd);
    CHECK(output->outputs == Config::kVocab);
  }
  const auto* embedding = Find(sites, "token_embd.weight");
  CHECK(embedding != nullptr);
  if (embedding) {
    CHECK(embedding->id == LoraEmbeddingSite(c.n_layers));
    CHECK(embedding->layout == TextLayout::Embedding);
    CHECK(embedding->inputs == Config::kVocab);
    CHECK(embedding->outputs == Config::kEmbd);
  }

  std::set<std::uint32_t> ids;
  for (const auto& site : sites) {
    CHECK(ids.insert(site.id).second);
    CHECK(site.id < LoraSiteCount(c.n_layers));
  }
}

class TempDirectory {
public:
  TempDirectory() {
    std::random_device random;
    for (int attempt = 0; attempt < 64; ++attempt) {
      const auto candidate =
          std::filesystem::temp_directory_path() /
          ("nemochonk-lora-test-" + std::to_string(random()));
      std::error_code error;
      if (std::filesystem::create_directory(candidate, error)) {
        path_ = candidate;
        return;
      }
    }
    throw std::runtime_error("cannot create test directory");
  }
  ~TempDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }
  [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
  std::filesystem::path path_;
};

std::vector<TensorSpec> PrefixFactors() {
  const auto f32 = static_cast<std::uint32_t>(gufo::core::GgmlType::kF32);
  const auto bytes = [](const std::vector<std::uint64_t>& dims) {
    std::uint64_t count = 1;
    for (const auto d : dims)
      count *= d;
    return count * sizeof(float);
  };
  const auto tensor = [&](std::string name, std::vector<std::uint64_t> dims) {
    const auto size = bytes(dims);
    return TensorSpec{std::move(name), std::move(dims), f32, size};
  };
  // The GGUF writer keeps trailing unit dimensions, as the released
  // hierophant Q4_K_XL adapter does.
  return {
      tensor("blk.0.attn_q.weight.lora_a", {Config::kEmbd, 2, 1, 1}),
      tensor("blk.0.attn_q.weight.lora_b", {2, Config::kGdpQ, 1, 1}),
      tensor("blk.0.attn_k.weight.lora_a", {Config::kEmbd, 2, 1, 1}),
      tensor("blk.0.attn_k.weight.lora_b", {2, Config::kGdpK, 1, 1}),
      tensor("blk.0.attn_v.weight.lora_a", {Config::kEmbd, 2, 1, 1}),
      tensor("blk.0.attn_v.weight.lora_b", {2, Config::kGdpV, 1, 1}),
      tensor("blk.0.attn_gate.weight.lora_a", {Config::kEmbd, 2, 1, 1}),
      tensor("blk.0.attn_gate.weight.lora_b", {2, Config::kGdpInner, 1, 1}),
      tensor("blk.0.attn_output.weight.lora_a", {Config::kGdpInner, 2, 1, 1}),
      tensor("blk.0.attn_output.weight.lora_b", {2, Config::kEmbd, 1, 1}),
      tensor("blk.0.ffn_up_shexp.weight.lora_a", {Config::kEmbd, 2, 1, 1}),
      tensor("blk.0.ffn_up_shexp.weight.lora_b", {2, Config::kExpertFf, 1, 1}),
      tensor("blk.0.ffn_down_shexp.weight.lora_a",
             {Config::kExpertFf, 2, 1, 1}),
      tensor("blk.0.ffn_down_shexp.weight.lora_b", {2, Config::kEmbd, 1, 1}),
      tensor("blk.0.ffn_latent_down.weight.lora_a", {Config::kEmbd, 2, 1, 1}),
      tensor("blk.0.ffn_latent_down.weight.lora_b", {2, Config::kLatent, 1, 1}),
      tensor("blk.0.ffn_latent_up.weight.lora_a", {Config::kLatent, 2, 1, 1}),
      tensor("blk.0.ffn_latent_up.weight.lora_b", {2, Config::kEmbd, 1, 1}),
      tensor("blk.1.attn_q.weight.lora_a", {Config::kEmbd, 2, 1, 1}),
      tensor("blk.1.attn_q.weight.lora_b", {2, Config::kQ, 1, 1}),
      tensor("blk.1.attn_k.weight.lora_a", {Config::kEmbd, 2, 1, 1}),
      tensor("blk.1.attn_k.weight.lora_b", {2, Config::kHeadDim, 1, 1}),
      tensor("blk.1.attn_v.weight.lora_a", {Config::kEmbd, 2, 1, 1}),
      tensor("blk.1.attn_v.weight.lora_b", {2, Config::kHeadDim, 1, 1}),
      tensor("blk.1.attn_output.weight.lora_a", {Config::kQ, 2, 1, 1}),
      tensor("blk.1.attn_output.weight.lora_b", {2, Config::kEmbd, 1, 1}),
      tensor("blk.2.attn_output.weight.lora_a", {Config::kGdpInner, 2, 1, 1}),
      tensor("blk.2.attn_output.weight.lora_b", {2, Config::kEmbd, 1, 1}),
      tensor("blk.2.ffn_up.weight.lora_a", {Config::kEmbd, 2, 1, 1}),
      tensor("blk.2.ffn_up.weight.lora_b", {2, Config::kDenseFf, 1, 1}),
      tensor("blk.2.ffn_down.weight.lora_a", {Config::kDenseFf, 2, 1, 1}),
      tensor("blk.2.ffn_down.weight.lora_b", {2, Config::kEmbd, 1, 1}),
      tensor("output.weight.lora_a", {Config::kEmbd, 2, 1, 1}),
      tensor("output.weight.lora_b", {2, Config::kVocab, 1, 1}),
      tensor("token_embd.weight.lora_a", {2, Config::kVocab, 1, 1}),
      tensor("token_embd.weight.lora_b", {2, Config::kEmbd, 1, 1}),
  };
}

void WriteAdapter(const std::filesystem::path& path, const std::string& arch,
                  const std::vector<TensorSpec>& tensors,
                  const std::string& base = {}, float alpha = 2.0F) {
  std::vector<Kv> meta{
      {"general.type", std::string("adapter")},
      {"general.architecture", arch},
      {"adapter.type", std::string("lora")},
      {"adapter.lora.alpha", alpha},
  };
  if (!base.empty())
    meta.push_back({"adapter.nemochonk.gguf_sha256_v1", base});
  const auto image = nemochonk_test::BuildGguf(meta, tensors);
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file.write(image.data(), static_cast<std::streamsize>(image.size()));
}

TEST_CASE("NemoChonk LoRA binds complete pairs and rejects invalid GGUFs") {
  const Config c = TestConfig();
  const auto sites = LoraSites(c);
  TempDirectory directory;
  const auto path = directory.path() / "synthetic.gguf";

  auto read = [&] { return ReadLoraAdapter(path, "nemochonk", sites); };
  auto rejects = [&](const std::string& arch,
                     const std::vector<TensorSpec>& tensors,
                     std::string_view why) {
    WriteAdapter(path, arch, tensors);
    try {
      (void)read();
    } catch (const std::invalid_argument& e) {
      const std::string_view message = e.what();
      if (message.find(path.string()) != std::string_view::npos &&
          message.find(why) != std::string_view::npos)
        return;
      FAIL_CHECK("expected ", why, " in error for ", path.string(), ", got ",
                 e.what());
      return;
    }
    FAIL_CHECK("accepted invalid fixture: ", why);
  };

  const auto good = PrefixFactors();
  WriteAdapter(path, "nemochonk", good);
  auto adapter = read();
  CHECK(adapter.pairs.size() == good.size() / 2);
  CHECK(adapter.alpha == 2.0F);
  CHECK(adapter.fingerprint.size() == 64);
  std::set<std::string> names;
  for (const auto& pair : adapter.pairs) {
    CHECK(pair.declaration < sites.size());
    if (pair.declaration < sites.size())
      names.insert(sites[pair.declaration].name);
    CHECK(pair.rank == 2);
    CHECK(pair.a.size() % 2 == 0);
    CHECK(pair.b.size() % 2 == 0);
  }
  CHECK(names ==
        (std::set<std::string>{
            "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
            "blk.0.attn_gate.weight", "blk.0.attn_output.weight",
            "blk.0.ffn_up_shexp.weight", "blk.0.ffn_down_shexp.weight",
            "blk.0.ffn_latent_down.weight", "blk.0.ffn_latent_up.weight",
            "blk.1.attn_q.weight", "blk.1.attn_k.weight", "blk.1.attn_v.weight",
            "blk.1.attn_output.weight", "blk.2.attn_output.weight",
            "blk.2.ffn_up.weight", "blk.2.ffn_down.weight", "output.weight",
            "token_embd.weight"}));
  // Older GGML writers drop the trailing 1 of a rank-1 lora_a.
  std::vector<TensorSpec> rank1{good[0], good[1]};
  rank1[0].dims = {Config::kEmbd};
  rank1[0].bytes = Config::kEmbd * sizeof(float);
  rank1[1].dims = {1, Config::kGdpQ};
  rank1[1].bytes = Config::kGdpQ * sizeof(float);
  WriteAdapter(path, "nemochonk", rank1);
  adapter = read();
  REQUIRE(adapter.pairs.size() == 1);
  CHECK(adapter.pairs[0].rank == 1);
  CHECK(adapter.pairs[0].a.size() == Config::kEmbd);
  rank1[0].dims = {Config::kGdpInner};
  rejects("nemochonk", rank1, "dimensions disagree with declared site");
  // MQA blocks have no gate; dense blocks have no MoE sites.
  auto undeclared = good;
  undeclared[0].name = "blk.1.attn_gate.weight.lora_a";
  undeclared[1].name = "blk.1.attn_gate.weight.lora_b";
  rejects("nemochonk", undeclared, "has no declared site");
  rejects("other", good, "general.architecture");

  auto wrong_inputs = good;
  wrong_inputs[0].dims[0] = Config::kGdpInner;  // GDP attn_q input is kEmbd.
  rejects("nemochonk", wrong_inputs, "dimensions disagree with declared site");

  auto wrong_outputs = good;
  wrong_outputs[1].dims[1] = 1024;
  rejects("nemochonk", wrong_outputs,
          "dimensions disagree with rank or declared site");

  auto wrong_trailing = good;
  wrong_trailing[0].dims.back() = 2;  // Only trailing ones are ignored.
  wrong_trailing[0].bytes *= 2;  // Keep the fixture free of overlapping data.
  rejects("nemochonk", wrong_trailing,
          "dimensions disagree with declared site");

  auto wrong_embedding = good;
  for (auto& t : wrong_embedding)
    if (t.name == "token_embd.weight.lora_a")
      t.dims[1] = Config::kEmbd;
  rejects("nemochonk", wrong_embedding,
          "dimensions disagree with declared site");

  auto missing_b = good;
  const auto missing_at =
      std::find_if(missing_b.begin(), missing_b.end(), [](const TensorSpec& t) {
        return t.name == "blk.2.ffn_down.weight.lora_b";
      });
  REQUIRE(missing_at != missing_b.end());
  if (missing_at != missing_b.end())
    missing_b.erase(missing_at);
  rejects("nemochonk", missing_b, "blk.2.ffn_down.weight.lora_b is missing");
}

TEST_CASE("NemoChonk expert LoRA covers every slot within the group scan") {
  // Five 32-bit ballots. A 32-row chunk used to leave slots 160..319
  // unwritten. Include a partial final chunk, as in the 110-row prompt.
  constexpr int kScanSlots = 5 * 32;
  for (int rows : {1, 16, 17, 32, 33, 110}) {
    CAPTURE(rows);
    int next = 0;
    ForEachExpertChunk(rows, [&](int first, int n) {
      CHECK(first == next);
      CHECK(n > 0);
      CHECK(n * Config::kExpertsUsed <= kScanSlots);
      next += n;
    });
    CHECK(next == rows);
  }
}

TEST_CASE("NemoChonk verification failures preserve other lane offsets") {
  // Three sessions with unequal verification lengths. Check every possible
  // set of bad rows, including a failed last row and all lanes failing.
  int a, b, c;
  using Lane = BatchLane<int>;
  const Lane lanes[] = {{&a, 0, 2, 80}, {&b, 2, 1, 41}, {&c, 3, 5, 92}};
  const std::span<const Lane> batch(lanes);
  std::array<bool, 3> failed{};
  for (unsigned mask = 0; mask < 256; ++mask) {
    std::array<std::uint32_t, 8> flags{};
    for (unsigned r = 0; r < flags.size(); ++r)
      if (mask & (1u << r))
        flags[r] = UINT32_MAX;
    CHECK(CollectLaneFailures(batch, flags, failed) == (mask != 0));
    CHECK(CollectLaneFailures(batch, flags, {}) == (mask != 0));
    CHECK(failed[0] == ((mask & 3) != 0));
    CHECK(failed[1] == ((mask & 4) != 0));
    CHECK(failed[2] == ((mask & 248) != 0));
  }
  CHECK(!CollectLaneFailures(batch, {}, failed));
  CHECK((!failed[0] && !failed[1] && !failed[2]));

  // A failure while picking b must not leave the engine expecting its
  // Accept, or shift the surviving c's rows in the device log.
  std::vector<Lane> pending(batch.begin(), batch.end());
  CHECK(TakeVerification(pending, b).has_value());
  CHECK(!TakeVerification(pending, b));
  const auto last = TakeVerification(pending, c);
  REQUIRE(last.has_value());
  CHECK(last->row0 == 3);
  CHECK(last->rows == 5);
  CHECK(last->pos0 == 92);
  CHECK(TakeVerification(pending, a).has_value());
  CHECK(pending.empty());
}

TEST_CASE("NemoChonk LoRA checks the optional base identity") {
  const auto image = nemochonk_test::BuildGguf(
      {{"general.architecture", std::string("nemochonk")}},
      {{"test", {8}, 0, 32}});
  auto base = gufo::core::GgufReader::OpenMemory(image.data(), image.size());
  CHECK(base != nullptr);
  if (!base)
    return;
  const auto id = gufo::core::GgufIdentityHex(*base);
  const auto sites = LoraSites(TestConfig());
  TempDirectory directory;
  auto path = directory.path() / "rank3.gguf";
  const std::vector<TensorSpec> pair{
      {"blk.0.ffn_latent_up.weight.lora_a", {768, 3}, 0, 768 * 3 * 4},
      {"blk.0.ffn_latent_up.weight.lora_b", {3, 3072}, 0, 3072 * 3 * 4}};
  WriteAdapter(path, "nemochonk", pair, id, 3.0F);
  auto a = ReadLoraAdapter(path, "nemochonk", sites, base.get());
  CHECK(a.alpha == 3);
  REQUIRE(a.pairs.size() == 1);
  CHECK(a.pairs[0].rank == 3);
  for (auto dimension :
       {&TextSite::inputs, &TextSite::outputs, &TextSite::experts}) {
    auto invalid = sites;
    invalid.front().*dimension = std::uint64_t{1} << 32;
    try {
      (void)ReadLoraAdapter(path, "nemochonk", invalid, base.get());
      CHECK(false);
    } catch (const std::invalid_argument& e) {
      CHECK(std::string_view(e.what()).find("HIP factor dimensions") !=
            std::string_view::npos);
    }
  }
  for (const auto& pin :
       {std::string(64, '0'), std::string("not-a-hash"), id}) {
    WriteAdapter(path, "nemochonk", pair, pin, 3.0F);
    try {
      (void)ReadLoraAdapter(path, "nemochonk", sites,
                            pin == id ? nullptr : base.get());
      CHECK(false);
    } catch (const std::invalid_argument& e) {
      CHECK(std::string_view(e.what()).find("base") != std::string_view::npos);
    }
  }
}

}  // namespace
