#include "tests/fixtures/text_lora.hpp"

#include <array>
#include <cassert>
#include <iostream>
#include <limits>

#include "src/runtime/lora/lora_leases.hpp"
#include "src/runtime/lora/text_adapter.hpp"
#include "tests/support/temporary_directory.hpp"

using namespace gufo;
using namespace gufo::test_fixture;
using core::GgmlType;

namespace {
void CheckLeaseInstallation() {
  struct Lease {
    explicit Lease(bool fail) {
      if (fail)
        throw std::bad_alloc();
    }
  };
  hip::LoraLeases<Lease> leases;
  std::shared_ptr<const void> active;
  std::shared_ptr<const ext::TextLoraSelection> installed;
  int installs = 0;
  auto install = [&](auto next) {
    ++installs;
    installed = std::move(next);
    return true;
  };
  leases.Install(active, nullptr, install, true);
  assert(installs == 1 && !installed && !active && !leases.Active());
  auto selected = std::make_shared<ext::TextLoraSelection>(1);
  try {
    leases.Install(active, selected, install, true);
    assert(false && "first lease allocation should fail");
  } catch (const std::bad_alloc&) {
    assert(installs == 1 && !installed && !active && !leases.Active());
  }
  leases.Install(active, selected, install, false);
  assert(installs == 2 && installed == selected && active && leases.Active());
  leases.Install(active, nullptr, install, true);
  assert(installs == 3 && !installed && !active && !leases.Active());
}

// Feedback one selection taught never reaches another: B after A starts as
// B with its own feedback does, keeps what B itself learns, and ignores what
// a cycle of A still holding its feedback writes afterwards.
void CheckSelectionFeedback() {
  const std::vector<std::uint8_t> a{1}, b{2};
  hip::SelectionFeedback<std::vector<int>> shared(std::size_t{2}, 7),
      own(std::size_t{2}, 7);
  const auto held = shared.For(a);
  held->push_back(1);
  assert(*shared.For(b) == *own.For(b));
  shared.For(b)->push_back(2);
  own.For(b)->push_back(2);
  held->push_back(3);
  assert(*shared.For(b) == (std::vector{7, 7, 2}));
  assert(*shared.For(b) == *own.For(b));
  assert(shared.For(a) == held);
  assert(*held == (std::vector{7, 7, 1, 3}));

  const std::uint8_t c[]{3}, d[]{4}, e[]{5};
  shared.For(c);
  shared.For(d);
  shared.For(a);  // Keep A while E evicts B, the least recently used.
  shared.For(e);
  assert(shared.For(a) == held);
  assert(*shared.For(b) == (std::vector{7, 7}));
}
}  // namespace

int main(int argc, char** argv) {
  std::vector<FactorFixture> factors{
      {"dense.lora_a", {3, 2}},
      {"dense.lora_b", {2, 5}, GgmlType::kF16},
      {"expert.lora_a", {7, 2, 3}, GgmlType::kBF16},
      {"expert.lora_b", {2, 5, 3}},
      {"embed.lora_a", {2, 19}},
      {"embed.lora_b", {2, 7}}};
  std::vector<lora::TextSite> sites{
      {"dense", 0, lora::TextLayout::Dense, 3, 5},
      {"expert", 1, lora::TextLayout::ExpertStack, 7, 5, 3},
      {"embed", 2, lora::TextLayout::Embedding, 19, 7}};
  auto meta = TextLoraMetadata();
  meta.AddMetadataFloat32("adapter.lora_alpha", 2);
  meta.AddMetadataString("adapter.lora.task_name", "test");
  if (argc == 2) {
    WriteTextLora(argv[1], meta, factors);
    return 0;
  }
  CheckLeaseInstallation();
  CheckSelectionFeedback();
  TemporaryDirectory directory("gufo-text-lora");
  const auto path = directory.path() / "adapter.gguf";
  auto write = [&](const auto& data, const auto& tensors) {
    WriteTextLora(path, data, tensors);
  };
  auto budget = std::numeric_limits<std::size_t>::max();
  auto read = [&] {
    return lora::ReadTextAdapter(path, "fixture", sites, budget);
  };
  auto reject = [&](std::string_view why) {
    try {
      (void)read();
    } catch (const std::invalid_argument& e) {
      if (std::string_view(e.what()).find(path.string()) !=
              std::string_view::npos &&
          std::string_view(e.what()).find(why) != std::string_view::npos)
        return;
      throw;
    }
    throw std::runtime_error("accepted invalid fixture: " + std::string(why));
  };
  {
    const std::array bf16{
        FactorFixture{"dense.lora_a",
                      {3, 1},
                      GgmlType::kBF16,
                      {},
                      {1.5F, -0x1p-133F, 0x1p-25F}},
        FactorFixture{"dense.lora_b", {1, 5}, GgmlType::kBF16, {}, {-2.25F}}};
    write(meta, bf16);
    assert(read().pairs.size() == 1);
    auto file = core::GgufReader::OpenFile(path);
    assert(file);
    assert(ReadFloatFactor(*file->FindTensor("dense.lora_a")) ==
           (std::vector<double>{1.5, -0x1p-133, 0x1p-25}));
    assert(ReadFloatFactor(*file->FindTensor("dense.lora_b")) ==
           std::vector<double>(5, -2.25));
  }
  write(meta, factors);
  budget = std::filesystem::file_size(path) - 1;
  reject("file exceeds available registration staging memory");
  budget += 1;
  reject("header limit");
  auto rich = meta;
  rich.AddMetadataString("adapter.lora.prompt_prefix", std::string(16384, 'x'));
  rich.AddMetadataInt32Array("fixture.table",
                             std::vector<std::int32_t>(1024, 17));
  rich.AddMetadataUint32("prism.hadamard.version", 1);
  write(rich, factors);
  const auto snapshot = std::filesystem::file_size(path);
  budget = snapshot + 512;
  reject("header limit");
  budget = snapshot + 32768;
  reject("adapter.lora.prompt_prefix");
  budget = snapshot + 65536;
  assert(read().prompt_prefix.size() == 16384);
  constexpr std::string_view excluded[] = {"prism.hadamard.version"};
  try {
    (void)lora::ReadTextAdapter(path, "fixture", sites, budget, excluded);
    throw std::runtime_error("ignored provider metadata constraint");
  } catch (const std::invalid_argument& e) {
    assert(std::string_view(e.what()).find(excluded[0]) !=
           std::string_view::npos);
  }
  std::vector<FactorFixture> large(factors.begin(), factors.begin() + 2);
  large.front().dims[0] = sites.front().inputs = 4096;
  write(meta, large);
  budget = std::filesystem::file_size(path) + 8192;
  reject("dense.lora_a exceeds available FP32 staging memory");
  // A pair at the largest rank passes the rank check and is then refused for
  // memory, before any staging.
  large[0].dims = {sites.front().inputs = 64, lora::kTextLoraMaxRank};
  large[1].dims = {lora::kTextLoraMaxRank, 5};
  write(meta, large);
  budget = std::filesystem::file_size(path) + 8192;
  reject("dense.lora_a exceeds available FP32 staging memory");
  sites.front().inputs = 3;
  write(meta, factors);
  budget = std::numeric_limits<std::size_t>::max();
  auto good = read();
  assert(good.pairs.size() == 3 && good.alpha == 2 &&
         good.task_name == "test" && good.fingerprint.size() == 64);
  assert(good.pairs[0].a.size() == 6 && good.pairs[2].a.size() == 42);
  sites.insert(sites.begin(), {"other-name", 0, lora::TextLayout::Dense, 4, 8});
  write(meta, std::vector<FactorFixture>(factors.begin(), factors.begin() + 2));
  assert(read().pairs.front().declaration == 1);
  sites.erase(sites.begin());
  auto dtype = factors;
  for (auto& f : dtype)
    f.type = GgmlType::kF32;
  write(meta, dtype);
  auto f32 = read();
  for (std::size_t i = 0; i < 3; ++i)
    assert(good.pairs[i].a == f32.pairs[i].a &&
           good.pairs[i].b == f32.pairs[i].b);
  assert(good.fingerprint != f32.fingerprint);
  {
    std::vector<FactorFixture> rank1{{"dense.lora_a", {3, 1}},
                                     {"dense.lora_b", {1, 5}}};
    write(meta, rank1);
    const auto full = read();
    rank1[0].dims = {3};
    write(meta, rank1);
    const auto dropped = read();
    assert(dropped.pairs.size() == 1 && dropped.pairs[0].rank == 1);
    assert(dropped.pairs[0].a == full.pairs[0].a &&
           dropped.pairs[0].b == full.pairs[0].b);
    using Dims = std::vector<std::uint64_t>;
    auto refuse = [&](std::string site, Dims a, Dims b, std::string_view why) {
      write(meta, std::vector<FactorFixture>{{site + ".lora_a", a},
                                             {site + ".lora_b", b}});
      reject(why);
    };
    refuse("dense", {4}, {1, 5}, "dense.lora_a dimensions");
    refuse("dense", {5}, {1, 3}, "dense.lora_a dimensions");
    refuse("dense", {3}, {1, 4}, "dense.lora_b dimensions");
    refuse("dense", {3}, {2, 5}, "dense.lora_b dimensions");
    refuse("dense", {3}, {5}, "dense.lora_b dimensions");
    refuse("expert", {7}, {1, 5, 3}, "expert.lora_a dimensions");
    refuse("expert", {7, 1}, {1, 5, 3}, "expert.lora_a dimensions");
    refuse("embed", {19}, {1, 7}, "embed.lora_a dimensions");
  }
  auto corrupt = [&](auto change, std::string_view why) {
    auto f = factors;
    change(f);
    write(meta, f);
    reject(why);
  };
  corrupt([](auto& f) { f.pop_back(); }, "embed.lora_b");
  corrupt([](auto& f) { f[0].dims[1] = f[1].dims[0] = 513; },
          "dense.lora_a rank must be 1..512");
  corrupt([](auto& f) { f[1].dims[0] = 1; }, "dense.lora_b");
  corrupt([](auto& f) { f[3].dims[2] = 1; }, "expert.lora_b");
  corrupt([](auto& f) { std::swap(f[4].dims[0], f[4].dims[1]); },
          "embed.lora_a");
  corrupt([](auto& f) { f[1].offset = 0; }, "overlap");
  corrupt([](auto& f) { f[1].name = f[0].name; }, "Duplicate");
  corrupt([](auto& f) { f[0].name = "dora_magnitude"; }, "dora_magnitude");
  corrupt(
      [](auto& f) {
        f[0].name = "layer.dense.lora_a";
        f[1].name = "layer.dense.lora_b";
      },
      "layer.dense has no declared site (this model accepts factors only for "
      "dense, expert and embed)");
  {
    auto declared = sites;
    declared[0].name = "blk.0.attn_output.weight";
    declared[1].name = "blk.1.attn_output.weight";
    declared[2].name = "token_embd.weight";
    try {
      (void)lora::ReadTextAdapter(path, "fixture", declared, budget);
      throw std::runtime_error("registered an undeclared projection");
    } catch (const std::invalid_argument& e) {
      assert(std::string_view(e.what()).ends_with(
          "embed has no declared site (this model accepts factors only for "
          "attn_output and token_embd)"));
    }
  }
  sites.front().inputs = 32;
  corrupt(
      [](auto& f) {
        f[0].dims = {32, 2};
        f[0].type = GgmlType::kQ8_0;
      },
      "requires F32");
  sites.front().inputs = 3;
  auto max_rank = factors;
  max_rank[0].dims[1] = max_rank[1].dims[0] = lora::kTextLoraMaxRank;
  write(meta, max_rank);
  assert(read().pairs.front().rank == lora::kTextLoraMaxRank);
  auto wrong = TextLoraMetadata("other");
  write(wrong, factors);
  reject("architecture");
  for (auto alpha : {1.f, std::numeric_limits<float>::infinity()}) {
    auto m = meta;
    m.AddMetadataFloat32("adapter.lora.alpha", alpha);
    write(m, factors);
    reject("alpha");
  }
  auto split = meta;
  split.AddMetadataUint32("split.count", 2);
  write(split, factors);
  reject("expected one GGUF file");
  auto activated = meta;
  activated.AddMetadataInt32Array("adapter.alora.invocation_tokens", {1, 2});
  write(activated, factors);
  reject("alora");
  write(meta, factors);
  sites.back().id = 0;
  reject("overlaps");
  sites.back().id = 2;
  auto canonical = meta;
  canonical.AddMetadataFloat32("adapter.lora.alpha", 2);
  write(canonical, factors);
  assert(read().alpha == 2);
  auto missing = TextLoraMetadata();
  write(missing, factors);
  assert(read().alpha == 0);
  missing.AddMetadataFloat32("adapter.lora.alpha", 0);
  write(missing, factors);
  assert(read().alpha == 0);
  {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(-4, std::ios::end);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    file.write(reinterpret_cast<const char*>(&nan), sizeof(nan));
  }
  reject("nonfinite");
}
