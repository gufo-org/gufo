// GPU check of NemoChonk Nano's vision path against the CPU reference
// (nemochonk_vision_reference.py, the official checkpoint and mistral-common):
//   nemochonk_nano_vision_check --mmproj MMPROJ --image IMAGE --ref DIR
//       [--repeat N] [--own-pixels]
// Compares the grid, the preprocessed pixels (Gufo's decode, PlanGrid and
// Preprocess against mistral-common's), then the encoder's rows on the
// reference's pixels (Gufo's own with --own-pixels) against DIR/embeds-bf16.f32
// and DIR/embeds-f32.f32 (per row cosine, relative L2). With --repeat, times N
// encodes.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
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

}  // namespace

int main(int argc, char** argv) {
  std::string mmproj, image, ref;
  int repeat = 0;
  bool own_pixels = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--own-pixels") {
      own_pixels = true;
      continue;
    }
    if (i + 1 >= argc)
      break;
    if (a == "--mmproj")
      mmproj = argv[i + 1];
    else if (a == "--image")
      image = argv[i + 1];
    else if (a == "--ref")
      ref = argv[i + 1];
    else if (a == "--repeat")
      repeat = std::atoi(argv[i + 1]);
    ++i;
  }
  if (mmproj.empty() || image.empty()) {
    std::fprintf(stderr,
                 "usage: nemochonk_nano_vision_check --mmproj MMPROJ --image "
                 "IMAGE [--ref DIR] [--repeat N] [--own-pixels]\n");
    return 2;
  }
  int failures = 0;
  const auto bytes_raw = ReadFile(image);
  const std::vector<std::uint8_t> bytes(bytes_raw.begin(), bytes_raw.end());
  const v::RgbImage rgb = v::DecodeImage(bytes);
  const v::ImageGrid grid = v::PlanGrid(rgb.width, rgb.height);
  std::vector<float> pixels =
      v::Preprocess(rgb.rgb, rgb.width, rgb.height, grid);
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
  enc->Encode(pixels, grid, out, stream);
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
      enc->Encode(pixels, grid, out, stream);
    const auto b = std::chrono::steady_clock::now();
    std::printf(
        "encode %.1f ms (mean of %d)\n",
        std::chrono::duration<double, std::milli>(b - a).count() / repeat,
        repeat);
  }
  (void)hipFree(out);
  return failures == 0 ? 0 : 1;
}
