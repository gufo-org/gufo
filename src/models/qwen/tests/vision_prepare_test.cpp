// `gufo serve llm` uploads the vision sidecar while loading through
// PrepareForServing: the weights upload once, ResidentBytes accounts for
// exactly them, and a later Encode reuses them instead of uploading again.
// Encode submits its work in bounded pieces, between which it can be cancelled,
// and images encoded together get the embeddings they have alone.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/vision/encoder.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/formats/image/image.hpp"

namespace {
bool observe_upload{};
bool pageable_upload{};
std::size_t uploaded_bytes{};
}  // namespace

extern "C" hipError_t __real_hipMemcpyAsync(void*, const void*, std::size_t,
                                            hipMemcpyKind, hipStream_t);
extern "C" hipError_t __wrap_hipMemcpyAsync(void* destination,
                                            const void* source,
                                            std::size_t bytes,
                                            hipMemcpyKind kind,
                                            hipStream_t stream) {
  if (observe_upload && kind == hipMemcpyHostToDevice) {
    hipPointerAttribute_t attributes{};
    const auto status = hipPointerGetAttributes(&attributes, source);
    pageable_upload |=
        status != hipSuccess || attributes.type != hipMemoryTypeHost;
    if (status != hipSuccess)
      (void)hipGetLastError();
    uploaded_bytes += bytes;
  }
  return __real_hipMemcpyAsync(destination, source, bytes, kind, stream);
}

namespace {
using gufo::models::qwen::vision::Encoder;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

// On Strix Halo the device heap is system memory, so the free figure also
// moves with unrelated host allocations; compare it within this slack.
constexpr std::size_t kSlackBytes = std::size_t{64} << 20;

std::size_t FreeDeviceBytes() {
  std::size_t free = 0, total = 0;
  Require(hipMemGetInfo(&free, &total) == hipSuccess, "hipMemGetInfo failed");
  return free;
}
std::vector<float> Read(const Encoder::Embedding& embedding) {
  std::vector<float> values(std::size_t{embedding.rows()} * embedding.width());
  Require(
      hipMemcpy(values.data(), embedding.data(), values.size() * sizeof(float),
                hipMemcpyDeviceToHost) == hipSuccess,
      "cannot read an embedding");
  return values;
}

gufo::core::Image Texture(std::uint32_t width, std::uint32_t height) {
  gufo::core::Image image{
      width, height,
      std::vector<std::uint8_t>(std::size_t{width} * height * 3)};
  for (std::size_t i = 0; i < image.pixels.size(); ++i)
    image.pixels[i] = static_cast<std::uint8_t>(i * 137 + i / 3072 * 53);
  return image;
}

void TestCancellation(Encoder& encoder) {
  const auto image = Texture(1920, 1088);
  const auto expected = Read(*encoder.Encode(image));
  const auto count_checks = [&](const gufo::core::Image& image) {
    int checks = 0;
    (void)encoder.Encode(image, {}, [&] {
      ++checks;
      return false;
    });
    return checks;
  };
  // Every image checks at each of its 27 layers, a large one also after each
  // of its submissions.
  const int small = count_checks(Texture(256, 256));
  Require(small >= 27, "encoding does not check for a cancellation");
  Require(count_checks(image) >= small + 2,
          "a large image is not split into bounded submissions");
  int calls = 0;
  bool cancelled = false;
  try {
    (void)encoder.Encode(image, {}, [&] { return ++calls == 20; });
  } catch (const std::runtime_error&) {
    cancelled = true;
  }
  Require(cancelled && calls == 20, "encoding continued after a cancellation");
  Require(Read(*encoder.Encode(image)) == expected,
          "a cancelled encoding changed the next one");
}

void TestBatch(Encoder& encoder) {
  // Sizes that end inside a tile of rows, and one that fills a batch.
  const std::vector<gufo::core::Image> images{
      Texture(256, 256), Texture(608, 416), Texture(96, 1088),
      Texture(1920, 1088), Texture(288, 256)};
  std::vector<const gufo::core::Image*> batch;
  for (const auto& image : images)
    batch.push_back(&image);
  const auto together = encoder.Encode(batch);
  Require(together.size() == images.size(), "a batch lost an image");
  for (std::size_t i = 0; i < images.size(); ++i)
    Require(Read(*together[i]) == Read(*encoder.Encode(images[i])),
            "a batch changed the embedding of image " + std::to_string(i));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cout << "usage: qwen_vision_prepare_test MMPROJ_BF16_GGUF\n";
    return 77;
  }
  try {
    std::string error;
    const auto reader = gufo::core::GgufReader::OpenFile(argv[1], &error);
    Require(reader != nullptr, error);
    // Every tensor except the two F32 patch embeddings, which upload as their
    // F32 sum and stay resident in FP16.
    constexpr std::size_t kPatchWeights = std::size_t{1152} * 3 * 16 * 16;
    // The 4304 channels of the feed-forward layers are padded to 4352.
    constexpr std::size_t kPadding = std::size_t{27} * 48 * (1152 * 2 + 4);
    std::size_t expected = kPatchWeights * 2 + kPadding;
    for (const auto& tensor : reader->GetTensors()) {
      if (tensor.name != "v.patch_embd.weight" &&
          tensor.name != "v.patch_embd.weight.1") {
        expected += tensor.ElementCount() *
                    (tensor.type == gufo::core::GgmlType::kF32 ? 4 : 2);
      }
    }
    const auto width = static_cast<std::uint32_t>(
        reader->GetMetadataUint64("clip.vision.projection_dim").value_or(0));
    const auto uploads = expected - kPadding + kPatchWeights * 2;
    auto encoder = Encoder::Open({}, argv[1], width);
    Require(encoder != nullptr && encoder->ResidentBytes() == 0,
            "opening the sidecar uploaded weights");

    const auto before = FreeDeviceBytes();
    observe_upload = true;
    gufo::models::qwen::vision::PrepareForServing(encoder);
    observe_upload = false;
    Require(!pageable_upload && uploaded_bytes == uploads,
            "vision upload registered pageable source tensors with the GPU");
    const auto prepared = FreeDeviceBytes();
    Require(encoder->ResidentBytes() == expected,
            "resident bytes differ from the sidecar weights");
    Require(before > prepared && before - prepared + kSlackBytes >= expected,
            "Upload did not allocate the weights");

    encoder->Upload();
    Require(encoder->ResidentBytes() == expected &&
                FreeDeviceBytes() + kSlackBytes >= prepared,
            "a second Upload allocated the weights again");

    gufo::core::Image image{
        .width = 256,
        .height = 256,
        .pixels = std::vector<std::uint8_t>(std::size_t{256} * 256 * 3, 128)};
    {
      observe_upload = true;
      const auto embedding = encoder->Encode(image);
      observe_upload = false;
      // The pixels, and two 16-bit coordinates of each of the 256 patches.
      Require(!pageable_upload && uploaded_bytes == uploads +
                                                        image.pixels.size() +
                                                        std::size_t{256} * 4,
              "vision input upload registered pageable pixels with the GPU");
      Require(embedding->rows() == 64 && embedding->width() == width,
              "unexpected embedding shape");
    }
    const auto encoded = FreeDeviceBytes();
    Require(encoder->ResidentBytes() == expected &&
                encoded + kSlackBytes >= prepared,
            "Encode uploaded or retained weights after Upload");
    TestCancellation(*encoder);
    TestBatch(*encoder);
    std::cout << "vision prepare resident_bytes=" << expected
              << " upload_free_delta=" << before - prepared
              << " encode_free_delta="
              << static_cast<long long>(prepared) -
                     static_cast<long long>(encoded)
              << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "qwen_vision_prepare_test: " << e.what() << '\n';
    return 1;
  }
}
