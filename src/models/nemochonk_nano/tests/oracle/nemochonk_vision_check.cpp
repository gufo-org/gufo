// GPU check of NemoChonk Nano's vision path against the CPU reference
// (nemochonk_vision_reference.py, the official checkpoint and mistral-common):
//   nemochonk_nano_vision_check --mmproj MMPROJ --image IMAGE --ref DIR
//       [--repeat N] [--own-pixels]
// Compares the grid, the preprocessed pixels (Gufo's decode, PlanGrid and
// Preprocess against mistral-common's), then the encoder's rows on the
// reference's pixels (Gufo's own with --own-pixels) against DIR/embeds-bf16.f32
// and DIR/embeds-f32.f32 (per row cosine, relative L2). With --repeat, times N
// encodes.
//
// With --together, needs no reference: encodes all the --image files (repeat
// the option) one by one, then together in turning orders, with and without
// yielding, and after a cancelled encode. Every image must keep its bits.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/vision/nemochonk_vision_encoder.hpp"
#include "src/models/nemochonk_nano/vision/nemochonk_vision_image.hpp"

namespace v = gufo::models::nemochonk::vision;

namespace {

std::vector<char> ReadFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    return {};
  return {std::istreambuf_iterator<char>(f), {}};
}

template<class T>
std::vector<T> ReadArray(const std::string& path) {
  const auto raw = ReadFile(path);
  std::vector<T> out(raw.size() / sizeof(T));
  std::copy_n(raw.data(), out.size() * sizeof(T),
              reinterpret_cast<char*>(out.data()));
  return out;
}

int JsonInt(const std::string& json, const std::string& key) {
  const auto at = json.find("\"" + key + "\"");
  if (at == std::string::npos)
    return -1;
  return std::atoi(json.c_str() + json.find(':', at) + 1);
}

/// Worst and mean row cosine and the relative L2 error of `got` against
/// `want` ([rows][width]).
void Compare(const char* what, const std::vector<float>& got,
             const std::vector<float>& want, std::size_t width) {
  if (want.size() != got.size()) {
    std::printf("%s: reference has %zu values, Gufo %zu\n", what, want.size(),
                got.size());
    return;
  }
  const std::size_t rows = got.size() / width;
  double worst = 1.0, mean = 0.0, err = 0.0, norm = 0.0, max_abs = 0.0;
  for (std::size_t r = 0; r < rows; ++r) {
    double dot = 0.0, a = 0.0, b = 0.0;
    for (std::size_t j = 0; j < width; ++j) {
      const double x = got[r * width + j];
      const double y = want[r * width + j];
      dot += x * y;
      a += x * x;
      b += y * y;
      err += (x - y) * (x - y);
      max_abs = std::max(max_abs, std::abs(x - y));
    }
    norm += b;
    const double c = dot / std::sqrt(a * b);
    worst = std::min(worst, c);
    mean += c / static_cast<double>(rows);
  }
  std::printf(
      "%s: rows %zu, cosine min %.6f mean %.6f, rel L2 %.3e, max |d| %.3e\n",
      what, rows, worst, mean, std::sqrt(err / norm), max_abs);
}

struct Loaded {
  std::string path;
  v::ImageGrid grid;
  std::vector<float> pixels;
  std::vector<float> rows;
};

Loaded Load(const std::string& path) {
  const auto raw = ReadFile(path);
  const v::RgbImage rgb =
      v::DecodeImage(std::vector<std::uint8_t>(raw.begin(), raw.end()));
  Loaded image{path, v::PlanGrid(rgb.width, rgb.height), {}, {}};
  image.pixels.resize(v::VisionEncoder::PixelFloats(image.grid));
  v::Preprocess(rgb.rgb, rgb.width, rgb.height, image.grid, image.pixels);
  return image;
}

/// Encodes `images` in one call and returns their rows.
std::vector<std::vector<float>> Encode(v::VisionEncoder& encoder,
                                       const std::vector<const Loaded*>& images,
                                       hipStream_t stream,
                                       const v::VisionEncoder::Hooks& hooks,
                                       double* ms) {
  std::vector<v::VisionEncoder::Input> inputs;
  std::vector<std::vector<float>> rows;
  for (const auto* image : images) {
    rows.emplace_back(image->grid.embeddings() * v::kOutputWidth);
    float* out = nullptr;
    if (hipMalloc(&out, rows.back().size() * sizeof(float)) != hipSuccess)
      throw std::runtime_error("hipMalloc");
    inputs.push_back({image->grid, out, [image](std::span<float> to) {
                        std::ranges::copy(image->pixels, to.begin());
                      }});
  }
  const auto free = [&] {
    for (const auto& input : inputs)
      (void)hipFree(input.out);
  };
  const auto start = std::chrono::steady_clock::now();
  try {
    encoder.Encode(inputs, stream, hooks);
  } catch (...) {
    free();
    throw;
  }
  *ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start)
            .count();
  for (std::size_t i = 0; i < rows.size(); ++i)
    (void)hipMemcpy(rows[i].data(), inputs[i].out,
                    rows[i].size() * sizeof(float), hipMemcpyDeviceToHost);
  free();
  return rows;
}

int CheckTogether(v::VisionEncoder& encoder,
                  const std::vector<std::string>& paths, hipStream_t stream) {
  std::vector<Loaded> images;
  for (const auto& path : paths)
    images.push_back(Load(path));
  encoder.Upload();
  double sum = 0, ms = 0;
  for (auto& image : images) {
    image.rows = Encode(encoder, {&image}, stream, {}, &ms).front();
    sum += ms;
    if (!std::ranges::all_of(image.rows,
                             [](float x) { return std::isfinite(x); })) {
      std::printf("FAIL %s: not finite\n", image.path.c_str());
      return 1;
    }
  }
  std::printf("%zu images one by one: %.1f ms\n", images.size(), sum);
  int failures = 0;
  std::vector<const Loaded*> order;
  for (const auto& image : images)
    order.push_back(&image);
  for (std::size_t turn = 0; turn < images.size(); ++turn) {
    std::size_t yields = 0;
    v::VisionEncoder::Hooks hooks;
    if (turn % 2 == 1)
      hooks.yield = [&] { ++yields; };
    const auto rows = Encode(encoder, order, stream, hooks, &ms);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < rows.size(); ++i)
      differ += rows[i] != order[i]->rows ? 1 : 0;
    std::printf("%s together, %zu yields: %.1f ms, %zu images differ\n",
                differ == 0 ? "ok" : "FAIL", yields, ms, differ);
    failures += differ == 0 ? 0 : 1;
    std::ranges::rotate(order, order.begin() + 1);
  }
  struct Cancelled {};
  bool cancelled = false;
  try {
    (void)Encode(encoder, order, stream, {[] { throw Cancelled{}; }, {}}, &ms);
  } catch (const Cancelled&) {
    cancelled = true;
  }
  const bool same =
      Encode(encoder, {order[0]}, stream, {}, &ms).front() == order[0]->rows;
  std::printf(
      "%s %s\n", same ? "ok" : "FAIL",
      cancelled ? "after a cancelled encode" : "(too little work to cancel)");
  return failures + (same ? 0 : 1);
}

}  // namespace

int main(int argc, char** argv) {
  std::string mmproj, image, ref;
  std::vector<std::string> images;
  bool together = false;
  int repeat = 0;
  bool own_pixels = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--own-pixels") {
      own_pixels = true;
      continue;
    }
    if (a == "--together") {
      together = true;
      continue;
    }
    if (i + 1 >= argc)
      break;
    if (a == "--mmproj")
      mmproj = argv[i + 1];
    else if (a == "--image")
      images.push_back(image = argv[i + 1]);
    else if (a == "--ref")
      ref = argv[i + 1];
    else if (a == "--repeat")
      repeat = std::atoi(argv[i + 1]);
    ++i;
  }
  if (mmproj.empty() || image.empty()) {
    std::fprintf(stderr,
                 "usage: nemochonk_nano_vision_check --mmproj MMPROJ --image "
                 "IMAGE [--ref DIR] [--repeat N] [--own-pixels] | --together "
                 "--image IMAGE...\n");
    return 2;
  }
  if (together) {
    std::string error;
    const auto encoder = v::VisionEncoder::Open(mmproj, &error);
    hipStream_t stream{};
    if (!encoder || hipStreamCreate(&stream) != hipSuccess) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    return CheckTogether(*encoder, images, stream) == 0 ? 0 : 1;
  }
  int failures = 0;
  const auto bytes_raw = ReadFile(image);
  const std::vector<std::uint8_t> bytes(bytes_raw.begin(), bytes_raw.end());
  const v::RgbImage rgb = v::DecodeImage(bytes);
  const v::ImageGrid grid = v::PlanGrid(rgb.width, rgb.height);
  std::vector<float> pixels(v::VisionEncoder::PixelFloats(grid));
  v::Preprocess(rgb.rgb, rgb.width, rgb.height, grid, pixels);
  std::printf("image %dx%d, grid %dx%d (%zu tokens)\n", rgb.width, rgb.height,
              grid.cols, grid.rows, grid.tokens());
  if (!ref.empty()) {
    const auto json = ReadFile(ref + "/grid.json");
    const std::string js(json.begin(), json.end());
    if (JsonInt(js, "cols") != grid.cols || JsonInt(js, "rows") != grid.rows) {
      std::printf("FAIL grid: reference %dx%d\n", JsonInt(js, "cols"),
                  JsonInt(js, "rows"));
      ++failures;
    }
    const auto want = ReadArray<float>(ref + "/pixels.f32");
    std::size_t differ = 0;
    float max_abs = 0.0F;
    if (want.size() == pixels.size()) {
      for (std::size_t i = 0; i < want.size(); ++i) {
        if (want[i] != pixels[i])
          ++differ;
        max_abs = std::max(max_abs, std::abs(want[i] - pixels[i]));
      }
      std::printf("pixels: %zu of %zu differ, max |d| %.3e\n", differ,
                  want.size(), max_abs);
      // The encoder's own check reads the reference's pixels.
      if (!own_pixels)
        pixels = want;
    } else {
      std::printf("FAIL pixels: reference has %zu values, Gufo %zu\n",
                  want.size(), pixels.size());
      ++failures;
    }
  }
  std::string err;
  auto enc = v::VisionEncoder::Open(mmproj, &err);
  if (!enc) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  hipStream_t stream{};
  (void)hipStreamCreate(&stream);
  const auto t0 = std::chrono::steady_clock::now();
  enc->Upload();
  const auto t1 = std::chrono::steady_clock::now();
  std::printf(
      "weights %.2f GiB uploaded in %.2f s, scratch %.1f MiB\n",
      static_cast<double>(enc->weight_bytes()) / (1 << 30),
      std::chrono::duration<double>(t1 - t0).count(),
      static_cast<double>(v::VisionEncoder::ScratchBytes(grid)) / (1 << 20));
  const std::size_t n = grid.embeddings() * v::kOutputWidth;
  float* out = nullptr;
  (void)hipMalloc(&out, n * sizeof(float));
  const v::VisionEncoder::Input input{grid, out, [&](std::span<float> to) {
                                        std::ranges::copy(pixels, to.begin());
                                      }};
  enc->Encode({&input, 1}, stream);
  std::vector<float> rows(n);
  (void)hipMemcpy(rows.data(), out, n * sizeof(float), hipMemcpyDeviceToHost);
  if (!ref.empty()) {
    Compare("vs bf16 reference", rows,
            ReadArray<float>(ref + "/embeds-bf16.f32"), v::kOutputWidth);
    Compare("vs f32 reference", rows, ReadArray<float>(ref + "/embeds-f32.f32"),
            v::kOutputWidth);
    Compare("bf16 reference vs f32 reference",
            ReadArray<float>(ref + "/embeds-bf16.f32"),
            ReadArray<float>(ref + "/embeds-f32.f32"), v::kOutputWidth);
  }
  if (repeat > 0) {
    const auto a = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i)
      enc->Encode({&input, 1}, stream);
    const auto b = std::chrono::steady_clock::now();
    std::printf(
        "encode %.1f ms (mean of %d)\n",
        std::chrono::duration<double, std::milli>(b - a).count() / repeat,
        repeat);
  }
  (void)hipFree(out);
  return failures == 0 ? 0 : 1;
}
