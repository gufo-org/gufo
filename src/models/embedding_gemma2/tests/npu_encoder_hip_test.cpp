// The encoder of `--npu` against the GPU's: texts of every length that takes a
// path or a variant of its own, and images. An embedding must also be the same
// alone and beside others, and where the driver has little room for
// instructions. Then the way of hosts without AVX-512 BF16. Skips
// (77) without the model, the GPU or the NPU.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "src/models/embedding_gemma2/audio_processor.hpp"
#include "src/models/embedding_gemma2/hip/encoder_runtime.hpp"
#include "src/models/embedding_gemma2/npu/encoder_npu.hpp"
#include "src/models/embedding_gemma2/tests/instruction_space.hpp"
#include "src/models/embedding_gemma2/tokenizer.hpp"
#include "tests/support/model_path.hpp"

namespace embedding_gemma2 = gufo::models::embedding_gemma2;
using embedding_gemma2::EncoderSequence;
using Embeddings = std::vector<std::vector<float>>;

namespace {

// 1 - the cosine to the GPU's, with room for the noise of bfp16: rounding
// anything differently moves a text's by a third. Images and sounds are more
// sensitive.
constexpr double kWorstText = 7e-4, kWorstImage = 2.5e-3, kWorstAudio = 5e-3;
// A dispatch per product rounds every one's input and output to bf16.
constexpr double kWorstPerProduct = 1.5e-3;

double Loss(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * b[i];
    na += double(a[i]) * a[i];
    nb += double(b[i]) * b[i];
  }
  return 1 - dot / std::sqrt(na * nb);
}

// An image of blocks and gradients, as rows x columns patches in a text.
EncoderSequence ImageText(const embedding_gemma2::Tokenizer& tokenizer,
                          std::uint32_t rows, std::uint32_t columns) {
  embedding_gemma2::ImagePatches patches{.rows = rows, .columns = columns};
  for (std::uint32_t patch = 0; patch < rows * columns; ++patch)
    for (std::uint32_t pixel = 0; pixel < 256; ++pixel) {
      const std::uint32_t y = patch / columns * 16 + pixel / 16;
      const std::uint32_t x = patch % columns * 16 + pixel % 16;
      const bool block = (x / 80 + y / 48) % 3 == 0;
      patches.pixels.push_back(float(x) / float(columns * 16));
      patches.pixels.push_back(block ? 0.9F : float(y) / float(rows * 16));
      patches.pixels.push_back(block ? 0.1F : 0.6F);
    }
  EncoderSequence sequence{.tokens = tokenizer.Encode("a sign: "),
                           .images = {},
                           .audio = {},
                           .is_cancelled = {}};
  const std::uint32_t end = sequence.tokens.back();
  sequence.tokens.back() = embedding_gemma2::kImageTokenId;
  const std::size_t offset = sequence.tokens.size() - 1;
  sequence.tokens.resize(offset + patches.soft_tokens(),
                         embedding_gemma2::kImageTokenId);
  sequence.tokens.push_back(end);
  sequence.images.push_back({.offset = offset, .patches = std::move(patches)});
  return sequence;
}

// Tones that come and go, as a clip of `samples` in a text.
EncoderSequence AudioText(const embedding_gemma2::Tokenizer& tokenizer,
                          std::size_t samples) {
  std::vector<float> waveform(samples);
  for (std::size_t i = 0; i < samples; ++i) {
    const float t = float(i) / 16000.0F;
    waveform[i] = 0.3F * std::sin(1380.0F * t) * std::sin(9.0F * t) +
                  0.2F * std::sin(5200.0F * t * (1.0F + 0.1F * t));
  }
  auto features = embedding_gemma2::ProcessAudio(waveform);
  EncoderSequence sequence{.tokens = tokenizer.Encode("a sound: "),
                           .images = {},
                           .audio = {},
                           .is_cancelled = {}};
  const std::uint32_t end = sequence.tokens.back();
  const std::size_t offset = sequence.tokens.size() - 1;
  sequence.tokens.resize(offset);
  sequence.tokens.resize(offset + features.soft_tokens(),
                         embedding_gemma2::kAudioTokenId);
  sequence.tokens.push_back(end);
  sequence.audio.push_back({.offset = offset, .features = std::move(features)});
  return sequence;
}

}  // namespace

int main() {
  const std::string model =
      gufo::testing::ModelPath("embeddinggemma-2",
                               "EMBEDDING_GEMMA2_MODEL_ROOT")
          .string();
  if (model.empty()) {
    std::printf("SKIP: no GUFO_MODELS_DIR and EMBEDDING_GEMMA2_MODEL_ROOT\n");
    return 77;
  }
  std::string error;
  const auto tokenizer = embedding_gemma2::Tokenizer::Load(model, &error);
  const auto gpu = embedding_gemma2::hip::EncoderRuntime::Create(model, &error);
  auto npu =
      gpu ? embedding_gemma2::npu::Encoder::Create(model, &error) : nullptr;
  if (!tokenizer || !gpu || !npu) {
    std::printf("SKIP: %s\n", error.c_str());
    return 77;
  }

  const std::vector<std::uint32_t> words = tokenizer->Encode(
      "The harbour master logged every ship that came in before dawn: its "
      "flag, "
      "its cargo and the name of its captain. On the third of March two of "
      "them "
      "had no papers. He wrote \"unknown\" twice, closed the book and went to "
      "the lighthouse, where the keeper was still counting the hours of fog. ");
  std::vector<EncoderSequence> sequences;
  // Up to 128 tokens on the CPU, then every variant of the layers' design.
  for (const std::size_t tokens :
       {8,    60,   128,  129,  256,  300,  384,  500,  512,  513,  570,
        600,  640,  768,  900,  1024, 1300, 1536, 1900, 2048, 2300, 2560,
        2561, 3072, 3400, 3900, 4097, 5000, 6144, 7000, 7168, 8192}) {
    EncoderSequence& s = sequences.emplace_back();
    s.tokens.push_back(words.front());
    // Each text starts elsewhere in the paragraph.
    for (std::size_t i = tokens; s.tokens.size() + 1 < tokens; ++i)
      s.tokens.push_back(words[1 + i % (words.size() - 2)]);
    s.tokens.push_back(words.back());
  }
  sequences.push_back(ImageText(*tokenizer, 48, 48));
  sequences.push_back(ImageText(*tokenizer, 12, 21));

  const std::size_t image = sequences.size() - 2;
  // A frame, some, more than a band of the NPU's rows, and lengths that leave
  // padded frames at the end.
  for (const std::size_t samples : {161, 16000, 57000, 351234})
    sequences.push_back(AudioText(*tokenizer, samples));

  Embeddings expected, together;
  if (!gpu->EmbedMultimodal(sequences, &expected, &error) ||
      !npu->EmbedMultimodal(sequences, &together, &error)) {
    std::printf("FAIL: %s\n", error.c_str());
    return 1;
  }
  bool ok = true;
  double total = 0;
  for (std::size_t step = 0; step < sequences.size(); ++step) {
    // Long ones before short ones too: what a variant leaves in the buffers
    // must not matter to another.
    const std::size_t i = step * 11 % sequences.size();
    Embeddings alone;
    if (!npu->EmbedMultimodal({sequences[i]}, &alone, &error)) {
      std::printf("FAIL: %s\n", error.c_str());
      return 1;
    }
    const double loss = Loss(together[i], expected[i]);
    const bool same = alone[0] == together[i];
    std::printf("%5zu tokens%s: 1 - cosine %.6f%s\n",
                sequences[i].tokens.size(),
                !sequences[i].images.empty()  ? " with an image"
                : !sequences[i].audio.empty() ? " with a sound"
                                              : "",
                loss, same ? "" : ", another embedding alone");
    ok = ok && same &&
         loss < (!sequences[i].images.empty()  ? kWorstImage
                 : !sequences[i].audio.empty() ? kWorstAudio
                                               : kWorstText);
    total += loss;
  }
  std::printf("mean %.6f\n", total / double(sequences.size()));

  // An image that is given up between two layers leaves nothing behind for the
  // next one.
  EncoderSequence stopped = sequences[image];
  int layers = 5;
  stopped.is_cancelled = [&] { return --layers < 0; };
  Embeddings none, after;
  if (npu->EmbedMultimodal({stopped}, &none, &error) || layers >= 0 ||
      !npu->EmbedMultimodal({sequences[image]}, &after, &error) ||
      after[0] != together[image]) {
    std::printf("an image after a cancelled one: another embedding\n");
    ok = false;
  }

  // Texts, which begin with some layers when the NPU is idle, an image and a
  // sound at the same time.
  std::vector<std::thread> clients;
  std::atomic<int> wrong{};
  for (const std::size_t i :
       {std::size_t{3}, std::size_t{7}, std::size_t{15}, image + 1, image + 2})
    clients.emplace_back([&, i] {
      for (int round = 0; round < 8; ++round) {
        Embeddings one;
        std::string failure;
        if (!npu->EmbedMultimodal({sequences[i]}, &one, &failure) ||
            one[0] != together[i])
          ++wrong;
        std::this_thread::sleep_for(std::chrono::milliseconds(i % 5 * 4));
      }
    });
  for (std::thread& client : clients)
    client.join();
  if (wrong > 0) {
    std::printf("%d other embeddings beside other requests\n", wrong.load());
    ok = false;
  }

  // Without shorter ones, which would take their places, three of these share a
  // dispatch.
  std::vector<std::size_t> which;
  std::vector<EncoderSequence> thirds;
  for (std::size_t i = 0; i < sequences.size(); ++i)
    if (sequences[i].images.empty() && sequences[i].audio.empty() &&
        sequences[i].tokens.size() > 512 && sequences[i].tokens.size() <= 640) {
      which.push_back(i);
      thirds.push_back(sequences[i]);
    }
  Embeddings shared;
  if (!npu->EmbedMultimodal(thirds, &shared, &error)) {
    std::printf("FAIL: %s\n", error.c_str());
    return 1;
  }
  for (std::size_t i = 0; i < which.size(); ++i)
    if (shared[i] != together[which[i]]) {
      std::printf("%zu tokens: another embedding among three\n",
                  thirds[i].tokens.size());
      ok = false;
    }

  // Texts take turns with the towers, whose program needs room as well.
  npu.reset();
  {
    auto device = gufo::npu::Device::Open();
    const gufo::testing::LittleInstructionSpace little(
        device, gufo::npu::FindDesign("gemma2enc") / "gemma2enc_8192.xclbin");
    npu = embedding_gemma2::npu::Encoder::Create(model, &error);
    Embeddings again;
    if (!npu || !npu->EmbedMultimodal(sequences, &again, &error)) {
      std::printf("FAIL: %s\n", error.c_str());
      return 1;
    }
    for (std::size_t step = 0; step < sequences.size(); ++step) {
      const std::size_t i = step * 11 % sequences.size();
      Embeddings alone;
      if (again[i] != together[i] ||
          !npu->EmbedMultimodal({sequences[i]}, &alone, &error) ||
          alone[0] != together[i]) {
        std::printf("%zu tokens: another embedding with shared streams %s\n",
                    sequences[i].tokens.size(), error.c_str());
        ok = false;
      }
    }
    npu.reset();
  }

  npu = embedding_gemma2::npu::Encoder::Create(model, &error,
                                               /*per_product=*/true);
  if (!npu || !npu->EmbedMultimodal(sequences, &together, &error)) {
    std::printf("FAIL: %s\n", error.c_str());
    return 1;
  }
  double worst = 0;
  for (std::size_t i = 0; i < sequences.size(); ++i)
    if (sequences[i].images.empty() && sequences[i].audio.empty())
      worst = std::max(worst, Loss(together[i], expected[i]));
  std::printf("a dispatch per product: 1 - cosine up to %.6f\n%s\n", worst,
              ok && worst < kWorstPerProduct ? "PASS" : "FAIL");
  ok = ok && worst < kWorstPerProduct;
  return !ok;
}
