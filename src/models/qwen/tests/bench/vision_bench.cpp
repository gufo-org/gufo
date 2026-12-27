// Speed and output bench for the shared Qwen vision encoder.
//
//   qwen_vision_bench --mmproj GGUF [--sizes 640x480,256x256+256x256]
//                     [--reps 5] [--rgb FILE] [--dump DIR]
//
// For every size, a deterministic synthetic RGB image is encoded once to warm
// up, then --reps times. Sizes joined by + are encoded together, and must give
// the embeddings that each image has alone. Prints the median and minimum time,
// the token count and an FNV-1a hash of the embeddings' bytes, so that two
// builds can be compared for identical output. --rgb reads the pixels of one
// size from a packed RGB8 file instead. --dump writes WxH.rgb and WxH.f32,
// which tools/qwen27b/vision_reference.py compares with FP32 operators.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/vision/encoder.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace {
using gufo::models::qwen::vision::Encoder;

double Now() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

gufo::core::Image MakeImage(std::uint32_t width, std::uint32_t height,
                            std::uint32_t seed) {
  gufo::core::Image image{
      width, height,
      std::vector<std::uint8_t>(std::size_t{width} * height * 3)};
  std::uint32_t state = 0x9e3779b9U ^ (width * 131 + height + seed * 65537);
  auto* out = image.pixels.data();
  for (std::uint32_t y = 0; y < height; ++y)
    for (std::uint32_t x = 0; x < width; ++x)
      for (std::uint32_t c = 0; c < 3; ++c) {
        state = state * 1664525U + 1013904223U;
        const auto smooth = ((x * (c + 1) + y * (3 - c)) >> 2) & 255;
        *out++ = static_cast<std::uint8_t>((smooth * 3 + (state >> 24)) >> 2);
      }
  return image;
}

void Fnv(const std::vector<float>& values, std::uint64_t& hash) {
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(values.data());
  for (std::size_t i = 0; i < values.size() * sizeof(float); ++i)
    hash = (hash ^ bytes[i]) * 1099511628211ULL;
}

std::vector<float> Read(const Encoder::Embedding& embedding) {
  std::vector<float> values(std::size_t{embedding.rows()} * embedding.width());
  if (hipMemcpy(values.data(), embedding.data(), values.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess)
    throw std::runtime_error("cannot read the embedding");
  return values;
}

void Write(const std::filesystem::path& path, const void* data,
           std::size_t bytes) {
  std::ofstream out(path, std::ios::binary);
  out.write(static_cast<const char*>(data),
            static_cast<std::streamsize>(bytes));
  if (!out)
    throw std::runtime_error("cannot write " + path.string());
}

int Run(int argc, char** argv) {
  std::string mmproj, rgb, dump, sizes = "448x448,640x480,1280x960,1920x1088";
  int reps = 5;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string option = argv[i], value = argv[i + 1];
    if (option == "--mmproj")
      mmproj = value;
    else if (option == "--sizes")
      sizes = value;
    else if (option == "--reps")
      reps = std::max(1, std::atoi(value.c_str()));
    else if (option == "--rgb")
      rgb = value;
    else if (option == "--dump")
      dump = value;
    else
      throw std::invalid_argument("unknown option " + option);
  }
  if (mmproj.empty())
    throw std::invalid_argument("--mmproj is required");
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(mmproj, &error);
  if (!reader)
    throw std::invalid_argument(error);
  const auto width = reader->GetMetadataUint64("clip.vision.projection_dim");
  if (!width)
    throw std::invalid_argument("the sidecar has no projection width");
  Encoder encoder(mmproj, static_cast<std::uint32_t>(*width));
  encoder.Upload();
  for (std::size_t at = 0; at < sizes.size();) {
    const auto end = std::min(sizes.find(',', at), sizes.size());
    const auto name = sizes.substr(at, end - at);
    at = end + 1;
    std::vector<gufo::core::Image> images;
    for (std::size_t from = 0; from < name.size();) {
      unsigned w = 0, h = 0;
      if (std::sscanf(name.c_str() + from, "%ux%u", &w, &h) != 2)
        throw std::invalid_argument("invalid size " + name);
      images.push_back(
          MakeImage(w, h, static_cast<std::uint32_t>(images.size())));
      from = std::min(name.find('+', from), name.size() - 1) + 1;
    }
    if (!rgb.empty()) {
      std::ifstream in(rgb, std::ios::binary);
      images[0].pixels.assign(std::istreambuf_iterator<char>(in), {});
    }
    std::vector<const gufo::core::Image*> batch;
    std::vector<std::vector<float>> expected;
    for (const auto& image : images) {
      batch.push_back(&image);
      expected.push_back(Read(*encoder.Encode(image)));
    }
    std::vector<double> times;
    std::uint32_t rows = 0;
    for (int i = 0; i < reps; ++i) {
      const double start = Now();
      const auto embeddings = encoder.Encode(batch);
      times.push_back(Now() - start);
      rows = 0;
      for (std::size_t j = 0; j < embeddings.size(); ++j) {
        rows += embeddings[j]->rows();
        const auto values = Read(*embeddings[j]);
        if (std::memcmp(values.data(), expected[j].data(),
                        values.size() * sizeof(float)) != 0)
          throw std::runtime_error(name + ": the output differs between runs");
      }
    }
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto& values : expected)
      Fnv(values, hash);
    std::ranges::sort(times);
    std::printf(
        "%-10s tokens %5u  median %9.2f ms  min %9.2f ms  hash %016llx\n",
        name.c_str(), rows, times[times.size() / 2], times.front(),
        static_cast<unsigned long long>(hash));
    std::fflush(stdout);
    if (!dump.empty()) {
      const std::filesystem::path directory(dump);
      std::filesystem::create_directories(directory);
      Write(directory / (name + ".rgb"), images[0].pixels.data(),
            images[0].pixels.size());
      Write(directory / (name + ".f32"), expected[0].data(),
            expected[0].size() * sizeof(float));
    }
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
