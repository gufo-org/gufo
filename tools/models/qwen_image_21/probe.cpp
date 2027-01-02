#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "src/formats/image/image.hpp"
#include "src/models/qwen_image_21/model.hpp"

int main(int argc, char** argv) {
  using namespace gufo::models::qwen_image_21;
  if (argc < 3) {
    std::cerr << "usage: qwen_image_21_probe MODEL_DIR OUTPUT_DIR [PROMPT] "
                 "[SIZE] [STEPS] [IMAGE|-] [--trajectory] [--seed N] [--width "
                 "N] [--height N] [--image IMAGE ...] [--lora NAME=PATH]... "
                 "[--lora-default NAME:SCALE]... [--negative TEXT] "
                 "[--guidance-scale X] [--init IMAGE --strength S] [--mask IMAGE] "
                 "[--cache-threshold X] [--cache-max-skips N]\n";
    return 2;
  }
  try {
    const auto output = std::filesystem::path(argv[2]);
    std::filesystem::create_directories(output);
    Request request;
    request.prompt = argc > 3 ? argv[3] : "A red cube on a white table.";
    request.width = request.height = argc > 4 ? std::stoi(argv[4]) : 256;
    request.steps = argc > 5 ? std::stoi(argv[5]) : 2;
    request.seed = 42;
    if (argc > 6 && std::string_view(argv[6]) != "-")
      request.images.push_back(DecodeImage(gufo::core::ReadImageFile(argv[6])));
    bool trajectory = false;
    StepCacheConfig step_cache;
    std::vector<std::pair<std::string, std::string>> loras;
    std::map<std::string, float, std::less<>> scales;
    const auto split = [](std::string_view value) {
      const auto equals = value.find('=');
      if (equals == 0 || equals == std::string_view::npos ||
          equals + 1 == value.size())
        throw std::invalid_argument("--lora expects NAME=PATH");
      return std::pair{std::string(value.substr(0, equals)),
                       std::string(value.substr(equals + 1))};
    };
    for (int i = 7; i < argc; ++i) {
      const std::string_view option(argv[i]);
      if (option == "--trajectory") {
        trajectory = true;
      } else if ((option == "--width" || option == "--height") &&
                 i + 1 < argc) {
        const int value = std::stoi(argv[++i]);
        (option == "--width" ? request.width : request.height) = value;
      } else if (option == "--image" && i + 1 < argc) {
        request.images.push_back(
            DecodeImage(gufo::core::ReadImageFile(argv[++i])));
      } else if (option == "--negative" && i + 1 < argc) {
        request.negative_prompt = argv[++i];
      } else if (option == "--guidance-scale" && i + 1 < argc) {
        request.guidance_scale = std::stof(argv[++i]);
      } else if (option == "--strength" && i + 1 < argc) {
        request.strength = std::stod(argv[++i]);
      } else if (option == "--init" && i + 1 < argc) {
        request.init_image = DecodeImage(gufo::core::ReadImageFile(argv[++i]));
      } else if (option == "--mask" && i + 1 < argc) {
        // White repaints, by Pillow's integer luma, as on img2img.
        const auto image = DecodeImage(gufo::core::ReadImageFile(argv[++i]));
        Mask mask{image.width, image.height, {}};
        for (std::size_t p = 0; p < image.rgba.size(); p += 4)
          mask.values.push_back(static_cast<std::uint8_t>(
              (image.rgba[p] * 19595 + image.rgba[p + 1] * 38470 +
               image.rgba[p + 2] * 7471 + 0x8000) >>
              16));
        request.mask = std::move(mask);
      } else if (option == "--seed" && i + 1 < argc) {
        const std::string_view value(argv[++i]);
        const auto [end, error] = std::from_chars(
            value.data(), value.data() + value.size(), request.seed);
        if (error != std::errc{} || end != value.data() + value.size())
          throw std::invalid_argument("invalid probe seed");
      } else if (option == "--lora" && i + 1 < argc) {
        loras.push_back(split(argv[++i]));
      } else if (option == "--lora-default" && i + 1 < argc) {
        const std::string_view value(argv[++i]);
        const auto separator = value.rfind(':');
        const auto text = value.substr(
            separator == std::string_view::npos ? value.size() : separator + 1);
        float scale = 0;
        const auto [end, error] =
            std::from_chars(text.data(), text.data() + text.size(), scale);
        if (separator == std::string_view::npos || separator == 0 ||
            text.empty() || error != std::errc{} ||
            end != text.data() + text.size())
          throw std::invalid_argument("--lora-default expects NAME:SCALE");
        const std::string name(value.substr(0, separator));
        if (!scales.emplace(name, scale).second)
          throw std::invalid_argument("duplicate --lora-default name: " + name);
      } else if (option == "--cache-threshold" && i + 1 < argc) {
        step_cache.threshold = std::stof(argv[++i]);
      } else if (option == "--cache-max-skips" && i + 1 < argc) {
        step_cache.max_consecutive_skips = std::stoi(argv[++i]);
      } else {
        throw std::invalid_argument("unknown probe option");
      }
    }
    ValidateStepCache(step_cache);
    Model model(argv[1], step_cache);
    for (const auto& [name, path] : loras) {
      const auto info = model.AddLora(name, path);
      std::cout << "lora " << name << " format=" << info.format
                << " targets=" << info.targets << " rank=" << info.min_rank
                << '-' << info.max_rank << '\n';
      const auto scale = scales.find(name);
      request.loras.push_back(
          {name, scale == scales.end() ? 1.0F : scale->second});
      if (scale != scales.end())
        scales.erase(scale);
    }
    if (!scales.empty())
      throw std::invalid_argument("--lora-default names no --lora: " +
                                  scales.begin()->first);
    std::ofstream ids(output / "tokens.txt");
    for (auto id : model.Tokenize(request.prompt))
      ids << id << '\n';
    Observer observer;
    observer.include = [trajectory](std::string_view name) {
      return !trajectory || name == "noise" || name == "sigmas" ||
             name == "vae.decoded" || name.starts_with("latent.") ||
             name == "init.latent" || name == "init.vae.encoded" ||
             name == "mask" ||
             name.ends_with(".guided") || name == "dit.0.output" ||
             name == "negative.dit.0.output";
    };
    observer.write = [&](std::string_view name, std::span<const float> values,
                         int rows, int cols) {
      const auto path = output / (std::string(name) + ".f32");
      std::ofstream stream(path, std::ios::binary);
      stream.write(reinterpret_cast<const char*>(values.data()),
                   values.size_bytes());
      std::cout << name << ' ' << rows << 'x' << cols << '\n' << std::flush;
    };
    const auto result = model.Generate(request, {}, observer);
    const auto png = EncodePng(result.image);
    std::ofstream image(output / "image.png", std::ios::binary);
    image.write(reinterpret_cast<const char*>(png.data()), png.size());
    std::cout << "total_ms=" << result.metrics.total_ms
              << " prompt_ms=" << result.metrics.prompt_ms
              << " denoise_ms=" << result.metrics.denoise_ms
              << " vae_ms=" << result.metrics.vae_ms
              << " lora_ms=" << result.metrics.lora_ms << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
