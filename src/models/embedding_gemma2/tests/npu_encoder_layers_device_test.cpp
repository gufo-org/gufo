// The layers in one dispatch and in two on the NPU, with weights and inputs
// from a random generator: the same bits, also after a first dispatch whose
// second never came, and where the driver has no room for every length's
// instructions. Skips (77) without the NPU.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <random>
#include <vector>

#include "src/models/embedding_gemma2/npu/encoder_layers.hpp"
#include "src/models/embedding_gemma2/tests/instruction_space.hpp"

using gufo::models::embedding_gemma2::npu::EncoderLayers;
using Bf16s = std::vector<std::uint16_t>;

namespace {

constexpr int kHidden = EncoderLayers::kHidden;

Bf16s Random(std::mt19937& random, std::size_t count, float mean, float range) {
  std::uniform_real_distribution<float> value(mean - range, mean + range);
  Bf16s out(count);
  for (std::uint16_t& x : out) {
    const float f = value(random);
    std::uint32_t bits;
    std::memcpy(&bits, &f, 4);
    x = std::uint16_t(bits >> 16);
  }
  return out;
}

void SetLayers(EncoderLayers& layers, std::mt19937& random) {
  constexpr std::size_t kIn = kHidden, kInner = EncoderLayers::kInner;
  for (int l = 0; l < EncoderLayers::kLayers; ++l) {
    const bool full = l % EncoderLayers::kPeriod == EncoderLayers::kPeriod - 1;
    const std::size_t head = full ? 512 : 256, queries = 4 * head,
                      keys = full ? head : 2 * head;
    const auto matrix = [&](std::size_t count) {
      return Random(random, count, 0, 0.05F);
    };
    const auto norm = [&](std::size_t count) {
      return Random(random, count, 1, 0.5F);
    };
    // Scores of a few units, as the model's.
    const auto head_norm = [&] { return Random(random, head, 0.25F, 0.1F); };
    const Bf16s q = matrix(queries * kIn), k = matrix(keys * kIn),
                v = matrix(keys * kIn), out = matrix(kIn * queries),
                gate = matrix(kInner * kIn), up = matrix(kInner * kIn),
                down = matrix(kIn * kInner), own_gate = matrix(kIn * kIn),
                own_out = matrix(kIn * kIn);
    const Bf16s n[] = {norm(kIn), norm(kIn),   norm(kIn),  norm(kIn),
                       norm(kIn), head_norm(), head_norm()};
    layers.SetLayer(l, {q.data(), k.data(), v.data(), out.data(), gate.data(),
                        up.data(), down.data(), own_gate.data(), own_out.data(),
                        n[0].data(), n[1].data(), n[2].data(), n[3].data(),
                        n[4].data(), n[5].data(), n[6].data(), 1.0F});
  }
}

// A text: the first layer's input, then each layer's own.
struct Text {
  int rows;
  std::vector<Bf16s> inputs;
  Text(int rows, unsigned seed) : rows(rows) {
    std::mt19937 random(seed);
    for (int i = 0; i <= EncoderLayers::kLayers; ++i) {
      Bf16s& x = inputs.emplace_back(
          Random(random, std::size_t(Blocks()) * 8 * kHidden, 0, 1));
      std::fill(x.begin() + rows * kHidden, x.end(), 0);
    }
  }
  [[nodiscard]] int Blocks() const { return (rows + 7) / 8; }
};

enum class How { kWhole, kInParts, kOnlyFirst };

// `between` runs before the inputs of the later layers are written.
Bf16s Run(EncoderLayers& layers, int set, const Text& text, How how,
          const std::function<void()>& between = {}) {
  const EncoderLayers::Text texts[] = {{0, text.rows}};
  const auto own = [&](int first, int last) {
    for (int l = first; l < last; ++l)
      for (int b = 0; b < text.Blocks(); ++b)
        layers.SetOwnInput(set, l, b * 8,
                           &text.inputs[std::size_t(l) + 1][b * 8 * kHidden]);
  };
  const int first = layers.Begin(set, texts, how != How::kWhole);
  for (int b = 0; b < text.Blocks(); ++b)
    layers.SetInput(set, b * 8, &text.inputs[0][b * 8 * kHidden]);
  own(0, first);
  layers.Start(set);
  if (how == How::kOnlyFirst)
    return {};
  if (between)
    between();
  own(first, EncoderLayers::kLayers);
  layers.Finish(set);
  Bf16s out(std::size_t(text.Blocks()) * 8 * kHidden);
  for (int b = 0; b < text.Blocks(); ++b)
    layers.Output(set, b * 8, &out[b * 8 * kHidden]);
  out.resize(std::size_t(text.rows) * kHidden);
  return out;
}

bool Numbers(const Bf16s& rows) {
  bool other = false;
  for (const std::uint16_t x : rows) {
    if ((x & 0x7f80) == 0x7f80)
      return false;
    other = other || x != rows[0];
  }
  return other;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::printf("usage: %s <design-dir>\n", argv[0]);
    return 2;
  }
  gufo::npu::Device device;
  EncoderLayers layers;
  try {
    device = gufo::npu::Device::Open();
  } catch (const gufo::npu::Error& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  const auto open = [&] {
    layers = EncoderLayers::Open(device, argv[1], 10000.0F, 1000000.0F);
    std::mt19937 random(7);
    SetLayers(layers, random);
  };
  open();
  bool ok = true;
  const auto check = [&](bool right, int rows, const char* what) {
    if (!right)
      std::printf("%d rows: %s\n", rows, what);
    ok = ok && right;
  };
  const Text large(1000, 1), small(200, 2);
  const Bf16s small_whole = Run(layers, 1, small, How::kWhole);
  const auto large_rows = [&] {
    std::vector<Bf16s> out;
    for (const int rows : {8192, 2000, 5000})
      out.push_back(Run(layers, 0, Text(rows, unsigned(rows)), How::kWhole));
    return out;
  };
  const std::vector<Bf16s> larger = large_rows();
  std::vector<std::pair<Text, Bf16s>> results;
  // A length for each program with parts, and one without.
  for (const int rows : {136, 300, 512, 700, 1024, 1100}) {
    const Text text(rows, unsigned(rows));
    const Bf16s whole = Run(layers, 0, text, How::kWhole);
    check(Numbers(whole), rows, "no numbers");
    check(Run(layers, 0, text, How::kInParts) == whole, rows,
          "other bits in two dispatches");
    // Others that use the NPU between the two, though the encoder's lock does
    // not let them.
    Bf16s beside;
    const Bf16s together = Run(layers, 0, text, How::kInParts, [&] {
      layers.Enter();
      beside = Run(layers, 1, small, How::kWhole);
    });
    check(together == whole && beside == small_whole, rows,
          "other bits with another text between two dispatches");
    // After another text that was given up between them, on either set.
    for (const int set : {0, 1})
      for (const Text* other : {&large, &small})
        for (const How how : {How::kWhole, How::kInParts}) {
          Run(layers, set, *other, How::kOnlyFirst);
          check(Run(layers, 0, text, how) == whole, rows,
                "other bits after half of another text");
        }
    results.emplace_back(text, whole);
  }

  layers = {};
  // A stream that no driver takes, whatever room it has, is another error.
  try {
    const auto program = gufo::npu::Program::Load(
        device, std::filesystem::path(argv[1]) / "gemma2enc_8192.xclbin");
    (void)program.AllocateInstructions((std::size_t{1} << 30) / 4);
    check(false, 0, "a stream of 1 GiB");
  } catch (const gufo::npu::InstructionSpaceError&) {
    check(false, 0, "an impossible stream taken for a lack of room");
  } catch (const gufo::npu::Error& e) {
    std::printf("a stream of 1 GiB: %s\n", e.what());
  }
  const gufo::testing::LittleInstructionSpace little(
      device, std::filesystem::path(argv[1]) / "gemma2enc_8192.xclbin");
  open();
  check(layers.shares_streams(), 0, "room for every length's instructions");
  auto counting = gufo::npu::Device::Counting();
  const auto counted =
      EncoderLayers::Open(counting, argv[1], 10000.0F, 1000000.0F, true);
  check(layers.host_bytes() > 0 && counted.host_bytes() == layers.host_bytes(),
        0, "another size of the instructions in host memory than counted");
  check(large_rows() == larger, 8192, "other bits with shared streams");
  for (std::size_t i = 0; i < results.size(); ++i) {
    const auto& [text, whole] = results[i * 5 % results.size()];
    for (const How how : {How::kInParts, How::kWhole})
      for (const int set : {0, 1}) {
        if (text.rows > layers.max_rows(set))
          continue;
        // The other set gets other instructions between the two dispatches.
        Bf16s beside;
        const Bf16s rows = Run(layers, set, text, how, [&] {
          beside = Run(layers, !set, small, How::kWhole);
        });
        check(rows == whole && beside == small_whole, text.rows,
              "other bits with shared streams");
      }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return !ok;
}
