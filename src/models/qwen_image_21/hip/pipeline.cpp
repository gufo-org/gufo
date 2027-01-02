#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <gufo/ext/device_probe.hpp>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/families/qwen/control_tokens/control_tokens.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/memory_need.hpp>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>

#include "src/models/qwen_image_21/hip/memory.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"
#include "src/models/qwen_image_21/tokenizer.hpp"

namespace gufo::models::qwen_image_21 {
namespace {

using hip::Activation;
using hip::Matrix;
using hip::Norm;
using hip::RotaryPairs;
using hip::Runtime;
using Clock = std::chrono::steady_clock;

float Bf16(float x) {
  auto bits = std::bit_cast<std::uint32_t>(x);
  bits = (bits + 0x7fffU + ((bits >> 16) & 1)) & 0xffff0000U;
  return std::bit_cast<float>(bits);
}

double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void Cancel(const CancellationCheck& cancelled) {
  if (cancelled && cancelled())
    throw std::runtime_error("image request cancelled");
}

/// Observe a second pass (negative prompt, init image) under its own names.
Observer Prefixed(const Observer& observer, std::string prefix) {
  if (!observer.write)
    return {};
  Observer result;
  result.write = [observer, prefix](std::string_view name,
                                    std::span<const float> values, int rows,
                                    int cols) {
    observer.write(prefix + std::string(name), values, rows, cols);
  };
  result.include = [observer, prefix](std::string_view name) {
    return observer.Wants(prefix + std::string(name));
  };
  return result;
}

struct Visual {
  Matrix embedded;
  std::array<Matrix, 3> deep;
};

Matrix VisionMerge(Runtime& rt, const Matrix& x, const std::string& name,
                   bool postshuffle) {
  auto norm = rt.Normalize(postshuffle ? x.Reshape(x.rows / 4, x.cols * 4) : x,
                           Norm::kLayer, name + ".norm");
  auto flat = norm.Reshape(x.rows / 4, x.cols * 4);
  return rt.Linear(
      rt.Activate(rt.Linear(flat, name + ".linear_fc1"), Activation::kGelu),
      name + ".linear_fc2");
}

Visual EncodeVision(Runtime& rt, const Image& image,
                    const CancellationCheck& cancelled,
                    const Observer& observer) {
  const int height = image.height / 16, width = image.width / 16;
  if (height < 2 || width < 2 || height % 2 || width % 2)
    throw std::invalid_argument("vision input must be aligned to 32 pixels");
  constexpr int patch_width = 3 * 2 * 16 * 16;
  std::vector<float> patches(static_cast<std::size_t>(height) * width *
                             patch_width);
  std::vector<float> frequencies(static_cast<std::size_t>(height) * width * 72);
  for (int token = 0; token < height * width; ++token) {
    const int py = (token / 4 / (width / 2)) * 2 + (token / 2) % 2;
    const int px = ((token / 4) % (width / 2)) * 2 + token % 2;
    for (int c = 0; c < 3; ++c)
      for (int t = 0; t < 2; ++t)
        for (int y = 0; y < 16; ++y)
          for (int x = 0; x < 16; ++x) {
            const auto pixel =
                (static_cast<std::size_t>(py * 16 + y) * image.width + px * 16 +
                 x) *
                4;
            const int alpha = image.rgba[pixel + 3];
            // PIL's paste over white uses DIV255 rounded integer arithmetic.
            const int product =
                image.rgba[pixel + c] * alpha + 255 * (255 - alpha) + 128;
            const int color = (product + (product >> 8)) >> 8;
            patches[static_cast<std::size_t>(token) * patch_width +
                    ((c * 2 + t) * 16 + y) * 16 + x] =
                (static_cast<float>(color) / 255.0F - 0.5F) / 0.5F;
          }
    for (int pair = 0; pair < 36; ++pair) {
      const int position = pair < 18 ? py : px;
      const float angle = position / std::pow(10000.0F, (pair % 18) / 18.0F);
      frequencies[(static_cast<std::size_t>(token) * 36 + pair) * 2] =
          std::cos(angle);
      frequencies[(static_cast<std::size_t>(token) * 36 + pair) * 2 + 1] =
          std::sin(angle);
    }
  }
  const std::string prefix = "text_encoder.model.visual.";
  auto x = rt.Linear(rt.Upload(patches, height * width, patch_width),
                     prefix + "patch_embed.proj");
  x = rt.VisionPosition(x, height, width);
  rt.Observe(observer, "vision.embedding", x);
  const auto rope = rt.UploadFloat(frequencies, height * width, 72);
  Visual output;
  for (int layer = 0; layer < 27; ++layer) {
    Cancel(cancelled);
    const auto p = prefix + "blocks." + std::to_string(layer);
    const auto norm = rt.Normalize(x, Norm::kLayer, p + ".norm1");
    const auto qkv = rt.Linear(norm, p + ".attn.qkv");
    x = rt.Add(x, rt.Linear(rt.VisionAttention(qkv, rope), p + ".attn.proj"));
    x = rt.Add(x, rt.Linear(rt.Activate(rt.Linear(rt.Normalize(x, Norm::kLayer,
                                                               p + ".norm2"),
                                                  p + ".mlp.linear_fc1"),
                                        Activation::kGeluTanh),
                            p + ".mlp.linear_fc2"));
    rt.Observe(observer, "vision.block." + std::to_string(layer), x);
    if (layer == 8 || layer == 16 || layer == 24) {
      const int index = layer / 8 - 1;
      output.deep[index] = VisionMerge(
          rt, x, prefix + "deepstack_merger_list." + std::to_string(index),
          true);
    }
  }
  output.embedded = VisionMerge(rt, x, prefix + "merger", false);
  rt.Observe(observer, "vision.output", output.embedded);
  return output;
}

constexpr std::string_view kSystemText =
    "system\nComprehend and analyze the provided prompt.";
constexpr std::string_view kNewline = "\n";
constexpr auto kSystemStorage =
    tokenization::ConcatControlText<tokenization::kImStart, kSystemText,
                                    tokenization::kImEnd, kNewline>();
constexpr std::string_view kSystem(kSystemStorage.data(),
                                   kSystemStorage.size());

struct EncodedPrompt {
  Matrix hidden;
  std::vector<std::uint32_t> ids;
  std::vector<Image> images;
  std::size_t drop{0};
};

/// Leading encoder tokens that two prompts share. Only whole, equal reference
/// images count.
std::size_t CommonTokens(const EncodedPrompt& a, const EncodedPrompt& b) {
  const std::size_t length = std::min(a.ids.size(), b.ids.size());
  std::size_t common = 0, image = 0;
  while (common < length && a.ids[common] == b.ids[common]) {
    if (a.ids[common] != 151655) {
      ++common;
      continue;
    }
    const auto &x = a.images.at(image), &y = b.images.at(image);
    if (x.width != y.width || x.height != y.height || x.rgba != y.rgba)
      break;
    common += static_cast<std::size_t>(x.height / 32) * (x.width / 32);
    ++image;
  }
  return common;
}

// Spare rows in the caches of a prompt with reference images, for longer
// prompts about the same images.
constexpr int kSpareRows = 256;

/// The text encoder's caches after its last prompt. No row sees a later one,
/// so the next prompt continues after the tokens they share.
struct EncoderCache {
  EncodedPrompt prompt;
  std::vector<Visual> visuals;
  Matrix hidden;  // Includes the rows that the prompt drops.
  std::array<Matrix, 36> keys;
};

EncodedPrompt EncodePrompt(Runtime& rt, const Tokenizer& tokenizer,
                           const Request& request, EncoderCache& cache,
                           const CancellationCheck& cancelled,
                           const Observer& observer) {
  EncodedPrompt output;
  std::string text(kSystem);
  text.append(tokenization::kImStart).append("user\n");
  for (std::size_t i = 0; i < request.images.size(); ++i) {
    if (i)
      text += ' ';
    text += "<image" + std::to_string(i + 1) + ">";
    text.append(tokenization::kVisionStart)
        .append(tokenization::kImagePad)
        .append(tokenization::kVisionEnd);
    const auto& image = request.images[i];
    const double ratio = static_cast<double>(image.width) / image.height;
    const double width = std::sqrt(1024.0 * 1024 * ratio);
    const double height = width / ratio;
    const int rw = static_cast<int>(std::nearbyint(width / 32)) * 32;
    const int rh = static_cast<int>(std::nearbyint(height / 32)) * 32;
    if (rw < 32 || rh < 32 || rw > 8192 || rh > 8192)
      throw std::invalid_argument(
          "reference image aspect ratio exceeds limits");
    output.images.push_back(ResizeImage(image, rw, rh));
  }
  text += request.prompt.empty() ? " " : request.prompt;
  text.append(tokenization::kImEnd).append("\n");
  text.append(tokenization::kImStart).append("assistant\n");
  const auto raw_ids = tokenizer.Encode(text);
  std::vector<int> image_positions;
  std::vector<std::array<int, 3>> positions;
  std::size_t image_index = 0;
  int position = 0;
  for (const auto id : raw_ids) {
    if (id != 151655) {
      output.ids.push_back(id);
      positions.push_back({position, position, position});
      ++position;
      continue;
    }
    if (image_index >= output.images.size())
      throw std::invalid_argument("prompt contains an unmatched image token");
    const auto& image = output.images[image_index++];
    const int h = image.height / 32, w = image.width / 32;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        image_positions.push_back(static_cast<int>(output.ids.size()));
        output.ids.push_back(151655);
        positions.push_back({position, position + y, position + x});
      }
    position += std::max(h, w);
  }
  if (image_index != output.images.size())
    throw std::logic_error("image prompt layout mismatch");
  if (output.ids.size() > 16384)
    throw std::invalid_argument("image prompt exceeds 16384 encoder tokens");
  output.drop = tokenizer.Encode(kSystem).size();
  const int rows = static_cast<int>(output.ids.size());
  const int common = static_cast<int>(CommonTokens(cache.prompt, output));
  if (common == rows && cache.prompt.ids.size() == output.ids.size())
    return cache.prompt;
  std::vector<Visual> visuals;
  std::size_t image_rows = 0;
  for (std::size_t i = 0; i < output.images.size(); ++i) {
    visuals.push_back(
        image_positions[image_rows] < common
            ? cache.visuals[i]
            : EncodeVision(rt, output.images[i], cancelled, observer));
    image_rows += visuals.back().embedded.rows;
  }
  // Continue at a whole block of the packed caches.
  const int first =
      cache.keys[0].rows < rows ? 0 : std::min(common, rows - 1) / 16 * 16;
  const int count = rows - first;
  const std::string prefix = "text_encoder.model.language_model.";
  auto x = rt.Embed(prefix + "embed_tokens.weight",
                    std::span(output.ids).subspan(first));
  std::erase_if(image_positions, [&](int row) { return row < first; });
  for (int& row : image_positions)
    row -= first;
  std::array<Matrix, 3> deep;
  if (!image_positions.empty()) {
    // The remaining rows are the last ones of all images.
    const auto gather = [&](auto part) {
      std::vector<Matrix> parts;
      for (const auto& v : visuals)
        parts.push_back(part(v));
      const auto all = rt.Concat(parts);
      const int wanted = static_cast<int>(image_positions.size());
      return all.Slice(all.rows - wanted, wanted);
    };
    x = rt.ReplaceRows(x, gather([](const Visual& v) { return v.embedded; }),
                       image_positions, false);
    for (int i = 0; i < 3; ++i)
      deep[i] = gather([i](const Visual& v) { return v.deep[i]; });
  }
  std::vector<float> frequencies(static_cast<std::size_t>(count) * 128);
  for (int pair = 0; pair < 64; ++pair) {
    const int axis = pair < 60 ? pair % 3 : 0;
    const float period = std::pow(5000000.0F, pair / 64.0F);
    for (int row = 0; row < count; ++row) {
      const float angle = positions[first + row][axis] / period;
      auto* out = &frequencies[(static_cast<std::size_t>(row) * 64 + pair) * 2];
      out[0] = std::cos(angle);
      out[1] = std::sin(angle);
    }
  }
  const auto rope = rt.UploadFloat(frequencies, count, 128);
  std::vector<int> seen(rows);
  std::iota(seen.begin(), seen.end(), 1);
  const auto limits = rt.UploadLimits(seen);
  if (first == 0)
    for (auto& keys : cache.keys)
      keys =
          rt.NewPacked(rows + (visuals.empty() ? 0 : kSpareRows), 2 * 8 * 128);
  const auto queries = rt.NewPacked(cache.keys[0].rows, 32 * 128);
  rt.Observe(observer, "text.embedding", x);
  for (int layer = 0; layer < 36; ++layer) {
    Cancel(cancelled);
    const auto p = prefix + "layers." + std::to_string(layer);
    const auto attention = p + ".self_attn.";
    rt.ProjectHeads(
        rt.Normalize(x, Norm::kRms, p + ".input_layernorm"),
        {attention + "q_proj", attention + "k_proj", attention + "v_proj",
         attention + "q_norm", attention + "k_norm"},
        rope, RotaryPairs::kSplit, queries, cache.keys[layer], first);
    const Runtime::KeyRows context{cache.keys[layer], rows};
    x = rt.Add(x, rt.Linear(rt.HeadAttention(queries, first, count,
                                             {&context, 1}, limits),
                            attention + "o_proj"));
    x = rt.Add(x, rt.Linear(rt.GatedLinear(
                                rt.Normalize(x, Norm::kRms,
                                             p + ".post_attention_layernorm"),
                                p + ".mlp.gate_proj", p + ".mlp.up_proj"),
                            p + ".mlp.down_proj"));
    if (layer < 3 && !image_positions.empty())
      x = rt.ReplaceRows(x, deep[layer], image_positions, true);
    rt.Observe(observer, "text.block." + std::to_string(layer), x);
  }
  // The diffusion checkpoint expects pre-final-norm hidden states.
  cache.hidden =
      first ? rt.Concat(std::array{cache.hidden.Slice(0, first), x}) : x;
  output.hidden = cache.hidden.Slice(static_cast<int>(output.drop),
                                     rows - static_cast<int>(output.drop));
  rt.Observe(observer, "text.output", output.hidden);
  cache.prompt = output;
  cache.visuals = std::move(visuals);
  return output;
}

Matrix VaeResidual(Runtime& rt, const Matrix& x, int height, int width,
                   const std::string& name, const Weights& weights) {
  Matrix shortcut = x;
  if (weights.Contains(name + ".conv_shortcut.weight"))
    shortcut = rt.Conv(x, height, width, name + ".conv_shortcut");
  const auto h =
      rt.Conv(x, height, width, name + ".conv1", {.norm = name + ".norm1"});
  return rt.Conv(h, height, width, name + ".conv2",
                 {.norm = name + ".norm2", .residual = shortcut});
}

Matrix VaeMid(Runtime& rt, const Matrix& x, int height, int width,
              const std::string& p, const Weights& weights) {
  auto h = VaeResidual(rt, x, height, width, p + ".resnets.0", weights);
  const int channels = h.cols;
  auto qkv = rt.Conv(rt.Normalize(h, Norm::kVae, p + ".attentions.0.norm"),
                     height, width, p + ".attentions.0.to_qkv");
  auto attention = rt.Attention(rt.Columns(qkv, 0, channels),
                                rt.Columns(qkv, channels, channels),
                                rt.Columns(qkv, channels * 2, channels));
  h = rt.Conv(attention, height, width, p + ".attentions.0.proj",
              {.residual = h});
  return VaeResidual(rt, h, height, width, p + ".resnets.1", weights);
}

std::array<float, 64> VaeConstants(const Weights& weights, const char* key) {
  std::array<float, 64> values;
  const auto& items = weights.VaeConfig().find(key)->items();
  for (int i = 0; i < 64; ++i)
    values[i] = static_cast<float>(items[i].as_double());
  return values;
}

Matrix EncodeVae(Runtime& rt, const Weights& weights, const Image& image,
                 const CancellationCheck& cancelled, const Observer& observer) {
  int height = image.height, width = image.width;
  auto x = rt.Conv(rt.UploadPixels(image.rgba), height, width,
                   "vae.encoder.conv_in");
  rt.Observe(observer, "vae.encoder.input", x);
  constexpr std::array<int, 5> channels{96, 192, 384, 768, 768};
  for (int block = 0; block < 5; ++block) {
    Cancel(cancelled);
    const auto p = "vae.encoder.down_blocks." + std::to_string(block);
    const auto skip =
        rt.DownShortcut(x, height, width, channels[block],
                        block > 0 && block < 4 ? 2 : 1, block < 4 ? 2 : 1);
    for (int layer = 0; layer < 2; ++layer)
      x = VaeResidual(rt, x, height, width,
                      p + ".resnets." + std::to_string(layer), weights);
    if (block < 4) {
      // ZeroPad2d((0,1,0,1)) followed by valid stride-2 convolution.
      // The output has H/2 by W/2, unlike symmetric padding.
      x = rt.Conv(x, height, width, p + ".downsampler.resample.1",
                  {.residual = skip, .sampling = hip::Sampling::kHalf});
      height /= 2;
      width /= 2;
    } else {
      x = rt.Add(x, skip);
    }
    rt.Observe(observer, "vae.encoder.block." + std::to_string(block), x);
  }
  x = VaeMid(rt, x, height, width, "vae.encoder.mid_block", weights);
  x = rt.Conv(x, height, width, "vae.encoder.conv_out",
              {.norm = "vae.encoder.norm_out"});
  x = rt.Conv(x, height, width, "vae.quant_conv");
  x = rt.Columns(x, 0, 64);
  x = rt.LatentScale(x, VaeConstants(weights, "latents_mean"),
                     VaeConstants(weights, "latents_std"), true);
  rt.Observe(observer, "vae.encoded", x);
  return x;
}

Image DecodeVae(Runtime& rt, const Weights& weights, const Matrix& latent,
                int height, int width, const CancellationCheck& cancelled,
                const Observer& observer) {
  auto x = rt.LatentScale(latent, VaeConstants(weights, "latents_mean"),
                          VaeConstants(weights, "latents_std"), false);
  x = rt.Conv(x, height, width, "vae.post_quant_conv");
  x = rt.Conv(x, height, width, "vae.decoder.conv_in");
  x = VaeMid(rt, x, height, width, "vae.decoder.mid_block", weights);
  rt.Observe(observer, "vae.decoder.mid", x);
  constexpr std::array<int, 5> channels{1152, 1152, 576, 288, 144};
  for (int block = 0; block < 5; ++block) {
    Cancel(cancelled);
    const auto p = "vae.decoder.up_blocks." + std::to_string(block);
    Matrix skip;
    if (block < 4)
      skip =
          rt.UpShortcut(x, height, width, channels[block], block < 3 ? 2 : 1);
    for (int layer = 0; layer < 3; ++layer)
      x = VaeResidual(rt, x, height, width,
                      p + ".resnets." + std::to_string(layer), weights);
    if (block < 4) {
      // The first and only image frame skips all temporal convolutions.
      x = rt.Conv(x, height, width, p + ".upsampler.resample.1",
                  {.residual = skip, .sampling = hip::Sampling::kDouble});
      height *= 2;
      width *= 2;
    }
    rt.Observe(observer, "vae.decoder.block." + std::to_string(block), x);
  }
  x = rt.Conv(x, height, width, "vae.decoder.conv_out",
              {.norm = "vae.decoder.norm_out"});
  rt.Observe(observer, "vae.decoded", x);
  if (x.cols != 4)
    throw std::runtime_error("expected RGBA VAE output");
  return {width, height, rt.DownloadPixels(x)};
}

/// Text tokens and reference patches ahead of the target. Block-causal
/// condition rows never attend to the target and use the timestep-zero
/// modulation, so one pass caches their keys and values for every step.
struct DiffusionContext {
  EncodedPrompt prompt;
  Matrix prefix;
  int rows{0};
  Matrix rope;              // Condition rows, then target rows.
  std::vector<int> limits;  // Keys seen by every condition row.
  std::array<Matrix, 32> keys;
  // Leading rows whose keys and values an earlier request left in `keys`.
  int filled_rows{0};
  // Leading condition rows taken from `base`'s caches instead of `prefix`.
  // Block-causal rows never see later tokens, so a prefix that is identical
  // in both prompts (the reference images before the prompt text) has
  // identical K/V for the negative pass. `rows`, `rope` and `limits` cover
  // only the own rows; limits count keys in the full sequence.
  const DiffusionContext* base{nullptr};
  int shared_rows{0};
};

/// Leading encoder tokens shared by two prompts with the same references,
/// ending after the last shared reference image; 0 without one. The
/// template's text after the images keeps the remaining tail non-empty.
int SharedConditionTokens(const EncodedPrompt& a, const EncodedPrompt& b) {
  const std::size_t common = CommonTokens(a, b) - a.drop;
  std::size_t shared = 0;
  for (std::size_t i = 0; i < common; ++i)
    if (a.ids[a.drop + i] == 151655 &&
        (i + 1 == common || a.ids[a.drop + i + 1] != 151655))
      shared = i + 1;
  return static_cast<int>(shared);
}

/// The transformer's text rows of a prompt, in passes of one size. BLAS picks
/// its kernel by the number of rows, whose sums round differently, and rows
/// that two prompts share must not depend on the rest of either prompt.
Matrix ProjectText(Runtime& rt, const Matrix& hidden) {
  constexpr int kRows = 256;
  const auto rows =
      rt.Normalize(hidden, Norm::kZeroRms, "transformer.txt_in.text_norm");
  std::vector<Matrix> parts;
  for (int start = 0; start < rows.rows; start += kRows) {
    const int count = std::min(kRows, rows.rows - start);
    parts.push_back(
        rt.Linear(rt.Activate(rt.Linear(rt.Pad(rows.Slice(start, count), kRows),
                                        "transformer.txt_in.in_layer"),
                              Activation::kGeluTanh),
                  "transformer.txt_in.out_layer")
            .Slice(0, count));
  }
  return parts.size() == 1 ? parts[0] : rt.Concat(parts);
}

/// Continues the context of an earlier prompt, or `base` for the negative
/// prompt, after the condition tokens they share.
DiffusionContext PrepareDiffusion(Runtime& rt, const Weights& weights,
                                  const EncodedPrompt& prompt, int height,
                                  int width, const CancellationCheck& cancelled,
                                  const Observer& observer,
                                  DiffusionContext earlier,
                                  const DiffusionContext* base = nullptr) {
  const int length = prompt.hidden.rows;
  int shared_tokens = 0;
  if (base)
    shared_tokens = SharedConditionTokens(base->prompt, prompt);
  else if (!earlier.prompt.ids.empty())
    shared_tokens =
        static_cast<int>(CommonTokens(earlier.prompt, prompt) - prompt.drop);
  if (!base && shared_tokens < 16) {
    // Not even one block of the packed caches.
    earlier = {};
    shared_tokens = 0;
  }
  DiffusionContext context;
  context.prompt = prompt;
  context.base = shared_tokens ? base : nullptr;
  Matrix text;
  if (shared_tokens < length)
    text = ProjectText(rt, prompt.hidden);
  std::vector<Matrix> parts;
  std::vector<std::array<int, 3>> positions;
  int position = 0;
  int cursor = 0;
  int shared_rows = 0;
  std::size_t image_index = 0;
  while (cursor < length) {
    const bool shared = cursor < shared_tokens;
    if (prompt.ids[prompt.drop + cursor] == 151655) {
      const auto& image = prompt.images.at(image_index++);
      const int slots = (image.height / 32) * (image.width / 32);
      const int h = image.height / 16, w = image.width / 16;
      if (shared && cursor + slots > shared_tokens)
        throw std::logic_error("shared condition ends inside an image");
      if (!shared)
        parts.push_back(
            rt.Linear(EncodeVae(rt, weights, image, cancelled, observer),
                      "transformer.img_in"));
      const int end = static_cast<int>(positions.size()) + h * w;
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
          positions.push_back({position, y - (h - h / 2), x - (w - w / 2)});
          context.limits.push_back(end);
        }
      position += std::max(h, w);
      cursor += slots;
    } else {
      const int start = cursor;
      const int stop = shared ? shared_tokens : length;
      while (cursor < stop && prompt.ids[prompt.drop + cursor] != 151655) {
        positions.push_back({position, position, position});
        context.limits.push_back(static_cast<int>(positions.size()));
        ++position;
        ++cursor;
      }
      if (!shared)
        parts.push_back(text.Slice(start, cursor - start));
    }
    if (shared)
      shared_rows = static_cast<int>(positions.size());
  }
  if (base) {
    context.shared_rows = shared_rows;
    if (shared_tokens >= length || shared_rows > base->rows)
      throw std::logic_error("invalid shared condition prefix");
  } else if (shared_rows) {
    parts.insert(parts.begin(), earlier.prefix.Slice(0, shared_rows));
  }
  context.prefix = parts.size() == 1 ? parts[0] : rt.Concat(parts);
  context.rows = context.prefix.rows;
  if (!base && earlier.keys[0].rows >= context.rows) {
    context.keys = std::move(earlier.keys);
    // The end of a longer prompt must not stay behind the last row.
    context.filled_rows = earlier.rows == context.rows
                              ? shared_rows
                              : std::min(shared_rows, context.rows - 1);
  }
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      positions.push_back(
          {position, y - (height - height / 2), x - (width - width / 2)});
  if (context.shared_rows) {
    positions.erase(positions.begin(), positions.begin() + context.shared_rows);
    context.limits.erase(context.limits.begin(),
                         context.limits.begin() + context.shared_rows);
  }
  std::array<int, 64> axes;
  std::array<float, 64> periods;
  for (int pair = 0; pair < 64; ++pair) {
    const int axis = pair < 8 ? 0 : (pair < 36 ? 1 : 2);
    const int first = axis == 0 ? 0 : (axis == 1 ? 8 : 36);
    const int count = axis == 0 ? 8 : 28;
    axes[pair] = axis;
    periods[pair] =
        std::pow(10000.0F, static_cast<float>(pair - first) / count);
  }
  std::vector<float> rope(positions.size() * 128);
  for (std::size_t row = 0; row < positions.size(); ++row)
    for (int pair = 0; pair < 64; ++pair) {
      const float angle = positions[row][axes[pair]] / periods[pair];
      rope[(row * 64 + pair) * 2] = std::cos(angle);
      rope[(row * 64 + pair) * 2 + 1] = std::sin(angle);
    }
  context.rope = rt.UploadFloat(rope, static_cast<int>(positions.size()), 128);
  return context;
}

/// DiT condition rows of a prompt: text tokens plus 4 rows per image token.
int ConditionRows(const EncodedPrompt& prompt) {
  int rows = static_cast<int>(prompt.ids.size() - prompt.drop);
  for (const auto& image : prompt.images)
    rows += 3 * (image.height / 32) * (image.width / 32);
  return rows;
}

// About one 1 MP reference: 0-1 references keep every weight resident.
constexpr int kReleaseEncoderRows = 6144;
// Host RAM left to Windows and other processes when shared GPU memory grows.
constexpr std::uint64_t kHostReserveBytes = 3ULL << 30;
constexpr std::uint64_t kMinimumFreeBytes = 512ULL << 20;

/// DiT rows of encoder tokens [begin, end): 4 per image token, 1 otherwise.
int RowsOf(const EncodedPrompt& prompt, std::size_t begin, std::size_t end) {
  int rows = 0;
  for (std::size_t i = prompt.drop + begin; i < prompt.drop + end; ++i)
    rows += prompt.ids[i] == 151655 ? 4 : 1;
  return rows;
}

/// GPU memory a large request still needs after its prompts are encoded:
/// missing DiT/VAE weights, both condition caches, the larger of the prefill
/// and per-step working sets, the bounded pool cache and a margin.
std::uint64_t LargeRequestBytes(const Runtime& rt, const EncodedPrompt& prompt,
                                const EncodedPrompt* negative,
                                int target_rows) {
  constexpr std::uint64_t kCacheRow = 32ULL * 2 * 4096 * 2;
  // Activations of one row through a DiT block (about 19 row-sized
  // 4096-wide BF16 tensors including the 12288-wide MLP).
  constexpr std::uint64_t kWorkRow = 19ULL * 4096 * 2;
  const std::uint64_t rows = ConditionRows(prompt);
  std::uint64_t cache = rows;
  if (negative) {
    const auto shared = SharedConditionTokens(prompt, *negative);
    cache += RowsOf(*negative, shared, negative->ids.size() - negative->drop);
  }
  const std::uint64_t prefill = 3 * rows * 4096 * 2 + 4096 * kWorkRow;
  const std::uint64_t step = static_cast<std::uint64_t>(target_rows) * kWorkRow;
  return rt.MissingBytes("transformer.") + rt.MissingBytes("vae.") +
         cache * kCacheRow + std::max(prefill, step) + (2ULL << 30) +
         (1ULL << 30);
}
// Between requests this also covers the conditioning kept for the next one.
constexpr std::size_t kDefaultCacheBytes = 8ULL << 30;
constexpr std::size_t kLargeRequestCacheBytes = 2ULL << 30;

/// Whether the conditioning can stay beside the temporaries of a request and
/// the transformer weights that a change of adapters dropped.
bool RoomForConditioning(const Runtime& rt) {
  return hip::QueryDeviceMemory().Spare(kHostReserveBytes) + rt.CachedBytes() >=
         2 * kDefaultCacheBytes + rt.MissingBytes("transformer.");
}

/// Modulation of one step: row 0 for the timestep, which the target uses, and
/// row 1 for timestep zero, which the condition uses.
struct StepModulation {
  Matrix linear;
  Matrix factors;
  Matrix output;
};

StepModulation Modulation(Runtime& rt, float sigma) {
  const float timestep = Bf16(Bf16(sigma * 1000.0F) / 1000.0F);
  std::vector<float> time(512);
  for (int row = 0; row < 2; ++row)
    for (int i = 0; i < 128; ++i) {
      const float angle = (row == 0 ? timestep * 1000 : 0) *
                          std::exp(-std::log(10000.0F) * i / 128.0F);
      time[row * 256 + i] = std::cos(angle);
      time[row * 256 + 128 + i] = std::sin(angle);
    }
  const auto temb = rt.Linear(
      rt.Activate(
          rt.Linear(rt.Upload(time, 2, 256),
                    "transformer.time_text_embed.timestep_embedder.linear_1"),
          Activation::kSilu),
      "transformer.time_text_embed.timestep_embedder.linear_2");
  const auto activated = rt.Activate(temb, Activation::kSilu);
  auto linear = rt.Linear(activated, "transformer.modulation.1");
  auto factors = rt.ModulationFactors(linear, true);
  return {std::move(linear), std::move(factors),
          rt.ModulationFactors(
              rt.Linear(activated, "transformer.norm_out.linear"), false)};
}

std::string BlockName(int layer) {
  return "transformer.transformer_blocks." + std::to_string(layer);
}

Runtime::HeadNames BlockHeads(const std::string& block) {
  const auto name = block + ".attn.";
  return {name + "to_q", name + "to_k", name + "to_v", name + "norm_q",
          name + "norm_k"};
}

/// The rest of a transformer block after its attention. `next` modulates the
/// input of what follows the block.
Runtime::Hidden FinishBlock(Runtime& rt, const std::string& block,
                            const Matrix& x, const Matrix& attention,
                            const Matrix& factors, const Matrix& next) {
  const auto hidden =
      rt.AddModulated(rt.Linear(attention, block + ".attn.to_out.0"), factors,
                      1, x, factors, 2);
  const auto mlp =
      rt.Linear(rt.GatedLinear(hidden.input, block + ".img_mlp.gate_layer",
                               block + ".img_mlp.proj"),
                block + ".img_mlp.out");
  return rt.AddModulated(mlp, factors, 3, hidden.values, next, 0);
}

/// Fills the condition K/V caches, except the rows of an earlier request.
/// Chunks bound the temporaries of multi-reference prompts.
class Prefill {
public:
  Prefill(Runtime& rt, DiffusionContext& context,
          const StepModulation& modulation, const Observer& observer)
      : rt_(rt),
        context_(context),
        observer_(observer),
        first_(context.filled_rows / 16 * 16) {
    constexpr int kRemainder = 512;
    const int rows = context.rows;
    if (rows < 1 || !context.prefix.data ||
        (context.shared_rows && !context.base->keys.back().data))
      throw std::logic_error("invalid condition prefill");
    rt.Observe(observer, "condition.input", context.prefix);
    if (context.filled_rows == rows)
      return;
    // Every chunk reads all weights, so a short remainder joins the last one.
    factors_ = modulation.factors.Slice(1, 1);
    for (int start = first_; start < rows;
         start += chunks_.back().values.rows) {
      const auto chunk = context.prefix.Slice(
          start, rows - start <= kChunk + kRemainder ? rows - start : kChunk);
      chunks_.push_back({chunk, rt.NormalizeModulate(chunk, factors_, 0)});
    }
    if (first_ == 0)
      for (auto& keys : context.keys)
        keys = rt.NewPacked(
            rows + (context.base || context.prompt.images.empty() ? 0
                                                                  : kSpareRows),
            8192);
    limits_ = rt.UploadLimits(context.limits);
    queries_ = rt.NewPacked(context.keys[0].rows, 4096);
  }

  /// The caches of one transformer block, in order from the first.
  void Block(int layer) {
    if (chunks_.empty())
      return;
    const auto block = BlockName(layer);
    const auto& keys = context_.keys[layer];
    // Image rows attend to their whole image block, which can extend past a
    // chunk: first project every chunk, then attend.
    for (std::size_t i = 0; i < chunks_.size(); ++i) {
      const int start = first_ + static_cast<int>(i) * kChunk;
      const auto input = std::exchange(chunks_[i].input, {});
      rt_.ProjectHeads(input, BlockHeads(block),
                       context_.rope.Slice(start, input.rows),
                       RotaryPairs::kAdjacent, queries_, keys, start);
    }
    // The last layer's condition outputs are never read.
    if (layer == 31)
      return;
    std::vector<Runtime::KeyRows> spans;
    if (context_.shared_rows)
      spans.push_back({context_.base->keys[layer], context_.shared_rows});
    spans.push_back({keys, context_.rows});
    for (std::size_t i = 0; i < chunks_.size(); ++i) {
      const auto& x = chunks_[i].values;
      chunks_[i] = FinishBlock(
          rt_, block, x,
          rt_.HeadAttention(queries_, first_ + static_cast<int>(i) * kChunk,
                            x.rows, spans, limits_),
          factors_, factors_);
    }
    if (const auto name = "condition.block." + std::to_string(layer);
        observer_.Wants(name)) {
      std::vector<Matrix> rows;
      for (const auto& chunk : chunks_)
        rows.push_back(chunk.values);
      rt_.Observe(observer_, name, rt_.Concat(rows));
    }
  }

private:
  static constexpr int kChunk = 4096;
  Runtime& rt_;
  DiffusionContext& context_;
  const Observer& observer_;
  int first_;
  std::vector<Runtime::Hidden> chunks_;
  Matrix factors_, limits_, queries_;
};

/// Per-branch state for First-Block Cache (FBCache). Kept local to one request
/// so seeded replay stays independent of prior requests.
struct StepCacheState {
  StepCacheConfig config;
  Matrix prev_first_residual;
  Matrix cached_tail_residual;
  int consecutive_skips{0};
  int skipped_steps{0};
  int computed_steps{0};
};

/// `prefill` fills the condition caches of every block right before their use.
Matrix Denoise(Runtime& rt, const DiffusionContext& context,
               const Matrix& latent, const StepModulation& modulation, int step,
               const CancellationCheck& cancelled, const Observer& observer,
               Prefill* prefill, StepCacheState* cache = nullptr,
               int run_steps = 0) {
  const auto name = "dit." + std::to_string(step);
  const auto factors = modulation.factors.Slice(0, 1);
  const auto output = modulation.output.Slice(0, 1);
  Runtime::Hidden x{rt.Linear(latent, "transformer.img_in"), {}};
  x.input = rt.NormalizeModulate(x.values, factors, 0);
  rt.Observe(observer, name + ".input", x.values);
  rt.Observe(observer, name + ".modulation", modulation.linear);
  const auto rope = context.rope.Slice(context.rows, latent.rows);
  const auto queries = rt.NewPacked(latent.rows, 4096);
  const auto keys = rt.NewPacked(latent.rows, 8192);
  const auto run_block = [&](int layer) {
    Cancel(cancelled);
    if (prefill)
      prefill->Block(layer);
    const auto block = BlockName(layer);
    rt.ProjectHeads(std::exchange(x.input, {}), BlockHeads(block), rope,
                    RotaryPairs::kAdjacent, queries, keys, 0);
    // Shared reference rows, own condition rows, then the target rows.
    std::vector<Runtime::KeyRows> spans;
    if (context.shared_rows)
      spans.push_back({context.base->keys[layer], context.shared_rows});
    spans.push_back({context.keys[layer], context.rows});
    spans.push_back({keys, latent.rows});
    x = FinishBlock(rt, block, x.values,
                    rt.HeadAttention(queries, 0, latent.rows, spans), factors,
                    layer == 31 ? output : factors);
    rt.Observe(observer, name + ".block." + std::to_string(layer), x.values);
  };
  const bool use_cache =
      cache != nullptr && cache->config.Enabled() &&
      run_steps > cache->config.warmup_steps + cache->config.cooldown_steps;
  if (!use_cache) {
    for (int layer = 0; layer < 32; ++layer)
      run_block(layer);
    const auto velocity = rt.Linear(x.input, "transformer.proj_out");
    rt.Observe(observer, name + ".output", velocity);
    return velocity;
  }
  const Matrix input_hidden = x.values;
  run_block(0);
  const Matrix after_block0 = x.values;
  const Matrix first_residual = rt.Subtract(after_block0, input_hidden);
  const bool in_window = step >= cache->config.warmup_steps &&
                         step < run_steps - cache->config.cooldown_steps;
  const bool under_cap =
      cache->config.max_consecutive_skips == 0 ||
      cache->consecutive_skips < cache->config.max_consecutive_skips;
  if (in_window && under_cap && !prefill && cache->prev_first_residual.data &&
      cache->cached_tail_residual.data) {
    const float rel_l1 =
        rt.RelativeL1Distance(first_residual, cache->prev_first_residual);
    if (rel_l1 < cache->config.threshold) {
      ++cache->skipped_steps;
      ++cache->consecutive_skips;
      const auto skipped_final =
          rt.Add(after_block0, cache->cached_tail_residual);
      const auto final_input = rt.NormalizeModulate(skipped_final, output, 0);
      const auto velocity = rt.Linear(final_input, "transformer.proj_out");
      rt.Observe(observer, name + ".output", velocity);
      return velocity;
    }
  }
  for (int layer = 1; layer < 32; ++layer)
    run_block(layer);
  if (step < run_steps - cache->config.cooldown_steps) {
    cache->prev_first_residual = first_residual;
    cache->cached_tail_residual = rt.Subtract(x.values, after_block0);
  }
  cache->consecutive_skips = 0;
  ++cache->computed_steps;
  const auto velocity = rt.Linear(x.input, "transformer.proj_out");
  rt.Observe(observer, name + ".output", velocity);
  return velocity;
}

/// GPU memory the process holds at ready: the runtime's queues, kernel code
/// and pools, measured.
constexpr std::uint64_t kRuntimeBytes = std::uint64_t{291} << 20;
/// What the default request, text to image at 1024x1024, holds at its peak
/// beside the weights: activations, the freed blocks the pool keeps, and what
/// the kernels bring with their first use. Measured with the Turbo checkpoint,
/// as nothing counts the activations; the VAE decoder's are the most. It grows
/// with the pixels, and with a second prompt for guidance, not with the steps.
/// A change to the pipeline can make it wrong:
/// tests/functional/model_services.py compares the announced peak with the held
/// one.
constexpr std::uint64_t kDefaultRequestBytes = std::uint64_t{4623} << 20;

/// Reports what a request takes, as nothing is loaded before the first one.
/// Text to image needs neither image encoder.
const Weights& AnnounceNeed(const Weights& weights) {
  gufo::hip::CountingSink count;
  for (const std::string_view prefix :
       {"transformer.", "text_encoder.model.language_model.layers.",
        "vae.decoder."})
    for (const auto& [name, weight] : weights.Group(prefix)) {
      void* none = nullptr;
      (void)count.Loose(&none, weight->DeviceBytes(), "weight");
    }
  ext::AnnounceNeed({.buffer_bytes = kRuntimeBytes,
                     .later_bytes = count.bytes() + kDefaultRequestBytes,
                     .error_bytes = ext::kCountedNeedErrorBytes});
  return weights;
}

}  // namespace

struct Model::Impl {
  /// The conditioning of a request. The next one often repeats its prompt or
  /// its reference images.
  struct Conditioning {
    EncoderCache encoder;
    DiffusionContext context;
    std::size_t Bytes() const {
      std::size_t values = 0;
      for (const auto& keys : encoder.keys)
        values += static_cast<std::size_t>(keys.rows) * keys.cols;
      for (const auto& keys : context.keys)
        values += static_cast<std::size_t>(keys.rows) * keys.cols;
      return values * 2;
    }
  };
  Weights weights;
  Tokenizer tokenizer;
  StepCacheConfig step_cache;
  // The runtime's adapter terms point into these patches.
  std::map<std::string, LoraAdapter, std::less<>> loras;
  // By adapter name; fixed before serving.
  std::map<std::string, LoraSchedule, std::less<>> schedules;
  Runtime runtime;
  std::mutex mutex;
  // Under `mutex`: the set whose terms the runtime has; reset while a switch
  // is unfinished so the next request completes it.
  std::optional<std::vector<Lora>> installed{std::in_place};
  // Published by a completed switch.
  std::vector<Lora> active;
  mutable std::mutex active_mutex;
  Conditioning conditioning;  // Of the last request, under `mutex`.
  std::atomic<bool> lost{false};
#if defined(_WIN32)
  // The driver puts a Radeon 8060S into a deep sleep 0.2 to 1 s after its last
  // work, and a request that arrives then waits up to 0.5 s for its first
  // kernel. Small copies keep it awake until this time, for no measurable
  // power.
  Clock::time_point awake_until;  // Under `mutex`.
  std::condition_variable_any awake;
  ext::DeviceProbe probe;
  std::jthread keeper{[this](const std::stop_token& stop) { KeepAwake(stop); }};
  void KeepAwake(const std::stop_token& stop);
#endif
  explicit Impl(const std::filesystem::path& root, StepCacheConfig cache)
      : weights(root),
        tokenizer(root),
        step_cache(cache),
        runtime(AnnounceNeed(weights)) {}
  double SelectLoras(const std::vector<Lora>& requested);
  SamplingConfig Sampling(const std::vector<Lora>& requested) const;
};

#if defined(_WIN32)
void Model::Impl::KeepAwake(const std::stop_token& stop) {
  // A request holds the mutex, so this waits for its end.
  std::unique_lock lock(mutex);
  while (awake.wait(lock, stop, [&] {
    return !lost && Clock::now() < awake_until;
  }) && !stop.stop_requested()) {
    if (probe.Poll() == ext::DeviceProbeStatus::kLost)
      lost.store(true, std::memory_order_release);
    // Every second poll submits a copy; 200 ms between copies are enough.
    awake.wait_for(lock, stop, std::chrono::milliseconds(75),
                   [] { return false; });
  }
}
#endif

// The checkpoint's schedule, or that of the applied adapters.
SamplingConfig Model::Impl::Sampling(const std::vector<Lora>& requested) const {
  auto sampling = weights.Sampling();
  const std::string* owner = nullptr;
  for (const auto& lora : requested) {
    const auto it = schedules.find(lora.name);
    if (lora.scale == 0 || it == schedules.end())
      continue;
    const auto& [sigmas, shift] = it->second;
    if (owner &&
        (sampling.lora.sigmas != sigmas || sampling.lora.shift != shift))
      throw std::invalid_argument("LoRAs " + *owner + " and " + lora.name +
                                  " need different schedules");
    owner = &it->first;
    sampling.lora = it->second;
  }
  return sampling;
}

// Called under `mutex`. Switched weights rebuild from the checkpoint originals,
// so returning to an earlier set reproduces its weights exactly. They stream
// in like those of the first request, while the model already runs.
double Model::Impl::SelectLoras(const std::vector<Lora>& requested) {
  std::vector<Lora> selected;
  for (const auto& lora : requested)
    if (lora.scale != 0)
      selected.push_back(lora);
  if (installed == selected)
    return 0;
  const auto start = Clock::now();
  std::map<std::string, std::vector<LoraTerm>, std::less<>> terms;
  for (const auto& lora : selected) {
    const auto it = loras.find(lora.name);
    if (it == loras.end())
      throw std::invalid_argument("unknown LoRA adapter " + lora.name);
    for (const auto& patch : it->second.patches())
      terms[patch.target].push_back({&patch, lora.scale});
  }
  {
    std::lock_guard active_lock(active_mutex);
    active.clear();
  }
  installed.reset();
  // Adapters leave the text encoder as it is.
  conditioning.context = {};
  runtime.SetLoras(std::move(terms));
  installed = selected;
  std::lock_guard active_lock(active_mutex);
  active = std::move(selected);
  return Milliseconds(start);
}

Model::Model(const std::filesystem::path& root, StepCacheConfig step_cache)
    : impl_((ValidateStepCache(step_cache),
             std::make_unique<Impl>(root, step_cache))) {}
Model::~Model() = default;

const SamplingConfig& Model::sampling() const {
  return impl_->weights.Sampling();
}

std::vector<std::uint32_t> Model::Tokenize(std::string_view text) const {
  return impl_->tokenizer.Encode(text);
}

LoraInfo Model::AddLora(const std::string& name,
                        const std::filesystem::path& path) {
  std::lock_guard lock(impl_->mutex);
  if (impl_->loras.contains(name))
    throw std::invalid_argument("duplicate LoRA adapter " + name);
  const auto& weights = impl_->weights;
  LoraAdapter adapter(path, [&](std::string_view tensor) {
    return weights.Contains(tensor) ? weights.Get(tensor).shape
                                    : std::vector<int>{};
  });
  LoraInfo info{adapter.format(), adapter.patches().size(), adapter.min_rank(),
                adapter.max_rank()};
  impl_->loras.emplace(name, std::move(adapter));
  return info;
}

void Model::SetLoraSchedule(const std::string& name,
                            const LoraSchedule& schedule) {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->loras.contains(name))
    throw std::invalid_argument("unknown LoRA adapter " + name);
  if (sampling().IsTurbo())
    throw std::invalid_argument(
        "Qwen-Image-2.1-Turbo keeps its own schedule; LoRA " + name +
        " cannot replace it");
  impl_->schedules.insert_or_assign(name, schedule);
}

std::vector<Lora> Model::ActiveLoras() const {
  std::lock_guard lock(impl_->active_mutex);
  return impl_->active;
}

Result Model::Generate(const Request& request,
                       const CancellationCheck& cancelled,
                       const Observer& observer) {
  ValidateRequest(request);
  const auto sampling = impl_->Sampling(request.loras);
  const int steps = sampling.ResolveSteps(request.steps);
  std::unique_lock lock(impl_->mutex);
  if (DeviceLost())
    throw std::runtime_error("Qwen-Image GPU context lost; restart the server");
#if defined(_WIN32)
  impl_->awake_until = Clock::now() + std::chrono::minutes(10);
  impl_->awake.notify_one();
#endif
  Cancel(cancelled);
  const auto total_start = Clock::now();
  auto& rt = impl_->runtime;
  rt.SetCacheLimit(kDefaultCacheBytes);
  const double lora_ms = impl_->SelectLoras(request.loras);
  const auto start = Clock::now();
  Result result;
  result.metrics.lora_ms = lora_ms;
  const auto Log = [](const std::string& line) {
    server::Logger::Info("image", line);
  };
  // Memory per phase (debug): device budget, pool cache, resident weights.
  const auto report = [&](std::string_view phase) {
    if (!server::Logger::Enabled(server::LogLevel::kDebug))
      return;
    rt.Synchronize();
    server::Logger::Debug(
        "image", "event=memory phase=" + std::string(phase) + " " +
                     hip::QueryDeviceMemory().Describe() + " pool_cached_mib=" +
                     std::to_string(rt.CachedBytes() >> 20) +
                     " weights_mib=" + std::to_string(rt.WeightBytes() >> 20));
  };
  // Large requests stop cleanly when the shared segment runs out anyway.
  const auto GuardMemory = [&](int step) {
    const auto memory = hip::QueryDeviceMemory();
    if (memory.Available(kHostReserveBytes) < kMinimumFreeBytes) {
      Log("event=memory_exhausted step=" + std::to_string(step) + " " +
          memory.Describe());
      throw InsufficientMemory("Qwen-Image ran out of GPU memory at step " +
                               std::to_string(step) +
                               "; use fewer or smaller reference images");
    }
  };
  // Failed requests leave no conditioning.
  auto conditioning = std::exchange(impl_->conditioning, {});
  if (observer.write || !RoomForConditioning(rt))
    conditioning = {};
  try {
    // After the start, the files are the slowest part of a request.
    std::vector<std::string_view> groups;
    if (!request.images.empty())
      groups.push_back("text_encoder.model.visual.");
    groups.push_back("text_encoder.model.language_model.layers.");
    if (!request.images.empty() || request.init_image)
      groups.push_back("vae.encoder.");
    groups.insert(groups.end(), {"transformer.", "vae.decoder."});
    rt.Stream(groups);
    const auto prompt = EncodePrompt(rt, impl_->tokenizer, request,
                                     conditioning.encoder, cancelled, observer);
    const int height = request.height / 16, width = request.width / 16;
    // True CFG: a second prompt; its boundaries are observed under
    // "negative.".
    const float guidance = ResolveGuidance(request);
    const bool guided = guidance > 1;
    const auto negative_observer = Prefixed(observer, "negative.");
    std::optional<EncodedPrompt> negative;
    if (guided) {
      Request text;
      text.prompt = request.negative_prompt;
      text.images = request.images;
      negative = EncodePrompt(rt, impl_->tokenizer, text, conditioning.encoder,
                              cancelled, negative_observer);
    }
    // Every DiT condition row keeps 32 layers of K and V (512 KiB per row).
    // With several references these caches can outgrow the memory beside all
    // weights; the text encoder (16 GB) then leaves until the next request.
    const int condition_rows = ConditionRows(prompt);
    report("encoded");
    const bool large = condition_rows > kReleaseEncoderRows;
    if (large) {
      // Refuse before the caches fill instead of failing inside a kernel:
      // an exhausted shared segment ends in a launch failure or a driver
      // reset, not in an allocation error.
      const auto need = LargeRequestBytes(
          rt, prompt, negative ? &*negative : nullptr, height * width);
      auto memory = hip::QueryDeviceMemory();
      auto available = memory.Available(kHostReserveBytes);
      if (memory.Spare(kHostReserveBytes) < need + kDefaultCacheBytes) {
        conditioning = {};
        rt.Evict("text_encoder.model.language_model.layers.");
        rt.Evict("text_encoder.model.visual.");
        // Freed temporaries stay cached up to this bound (8 GB otherwise).
        rt.SetCacheLimit(kLargeRequestCacheBytes);
        memory = hip::QueryDeviceMemory();
        available = memory.Available(kHostReserveBytes);
      }
      Log("event=memory_check need_mib=" + std::to_string(need >> 20) +
          " available_mib=" + std::to_string(available >> 20) + " " +
          memory.Describe());
      if (need > available)
        throw InsufficientMemory(
            "Qwen-Image needs about " + std::to_string(need >> 30) +
            " GiB of GPU memory for " + std::to_string(condition_rows) +
            " condition rows, but only " + std::to_string(available >> 30) +
            " GiB are free; use fewer or smaller reference images");
      report("released");
    }
    std::optional<DiffusionContext> context;
    context.emplace(PrepareDiffusion(rt, impl_->weights, prompt, height, width,
                                     cancelled, observer,
                                     std::exchange(conditioning.context, {})));
    std::optional<DiffusionContext> negative_context;
    if (guided) {
      // The references before the prompt text share their K/V with the
      // positive pass; only the negative text rows get their own cache.
      negative_context.emplace(
          PrepareDiffusion(rt, impl_->weights, *negative, height, width,
                           cancelled, negative_observer, {}, &*context));
      negative.reset();
    }
    const bool img2img = request.init_image && request.strength < 1;
    // Inpainting also encodes the start image at full strength: it supplies
    // the kept region after every step.
    const bool masked = request.init_image && request.mask;
    std::optional<Image> init_image;
    Matrix init_latent;
    if (img2img || masked) {
      init_image =
          ResizeImage(*request.init_image, request.width, request.height);
      init_latent = EncodeVae(rt, impl_->weights, *init_image, cancelled,
                              Prefixed(observer, "init."));
    }
    // Drop cached encoder and VAE-encoder temporaries before the caches fill.
    rt.Trim();
    result.metrics.prompt_ms = Milliseconds(start);
    report("prepared");
    // Generate independent full-precision normal draws; seed replay never
    // depends on admission order, wall time, or another request's RNG.
    // A generated reference can otherwise reuse exactly the same noise when
    // edited at the same size and seed. Bind edit noise to its reference
    // pixels, including later edits of an edit, without changing generation or
    // replay.
    std::mt19937_64 rng(InitialNoiseSeed(request.seed, prompt.images,
                                         init_image ? &*init_image : nullptr));
    std::normal_distribution<float> normal(0, 1);
    std::vector<float> noise(static_cast<std::size_t>(height) * width * 64);
    for (float& value : noise)
      value = normal(rng);
    auto latent = rt.Upload(noise, height * width, 64);
    rt.Observe(observer, "noise", latent);
    // Inpainting keeps the initial noise to re-noise the kept region.
    Matrix initial_noise, token_mask;
    if (masked) {
      initial_noise = latent;
      token_mask =
          rt.Upload(TokenMask(*request.mask, request.width, request.height),
                    height * width, 1);
      rt.Observe(observer, "mask", token_mask);
    }
    const auto denoise_start = Clock::now();
    const auto sigmas =
        sampling.DenoiseSigmas(steps, request.strength, height * width);
    if (observer.Wants("sigmas"))
      observer.write("sigmas", sigmas, 1, static_cast<int>(sigmas.size()));
    // Image to image runs the tail of the schedule (Diffusers strength).
    const int run_steps = static_cast<int>(sigmas.size()) - 1;
    if (img2img) {
      latent = rt.NoiseMix(latent, init_latent, sigmas[0]);
      rt.Observe(observer, "init.latent", latent);
    }
    auto modulation = Modulation(rt, sigmas[0]);
    std::optional<Prefill> prefill, negative_prefill;
    prefill.emplace(rt, *context, modulation, observer);
    if (negative_context)
      negative_prefill.emplace(rt, *negative_context, modulation,
                               negative_observer);
    // While the weights still arrive, the first step fills the caches block by
    // block and needs no second pass over all of them.
    if (large || !rt.Streaming()) {
      for (auto* pass : {&prefill, &negative_prefill}) {
        for (int layer = 0; *pass && layer < 32; ++layer) {
          Cancel(cancelled);
          (*pass)->Block(layer);
        }
        pass->reset();
      }
      report("prefilled");
    }
    std::optional<StepCacheState> pos_cache, neg_cache;
    if (impl_->step_cache.Enabled()) {
      pos_cache.emplace();
      pos_cache->config = impl_->step_cache;
      if (guided) {
        neg_cache.emplace();
        neg_cache->config = impl_->step_cache;
      }
    }
    for (int step = 0; step < run_steps; ++step) {
      if (large)
        GuardMemory(step);
      if (step)
        modulation = Modulation(rt, sigmas[step]);
      auto velocity = Denoise(rt, *context, latent, modulation, step, cancelled,
                              observer, prefill ? &*prefill : nullptr,
                              pos_cache ? &*pos_cache : nullptr, run_steps);
      prefill.reset();
      if (guided) {
        const auto negative = Denoise(
            rt, *negative_context, latent, modulation, step, cancelled,
            negative_observer, negative_prefill ? &*negative_prefill : nullptr,
            neg_cache ? &*neg_cache : nullptr, run_steps);
        negative_prefill.reset();
        velocity = rt.Guidance(velocity, negative, guidance);
        rt.Observe(observer, "dit." + std::to_string(step) + ".guided",
                   velocity);
      }
      latent = rt.Euler(latent, velocity, sigmas[step + 1] - sigmas[step]);
      // Diffusers' inpaint blend: the kept region follows the start latent
      // noised to the next sigma, clean after the last step.
      if (masked)
        latent = rt.MaskBlend(latent, initial_noise, init_latent, token_mask,
                              sigmas[step + 1]);
      rt.Synchronize();
      rt.Observe(observer, "latent." + std::to_string(step), latent);
      if (step == 0)
        report("step0");
      // The VAE decoder follows the transformer.
      if (step == std::min(1, run_steps - 1)) {
        rt.FinishUploads();
        rt.EndUploads();
      }
    }
    rt.Synchronize();
    if (pos_cache) {
      const int skipped =
          pos_cache->skipped_steps + (neg_cache ? neg_cache->skipped_steps : 0);
      const int computed = pos_cache->computed_steps +
                           (neg_cache ? neg_cache->computed_steps : 0);
      Log("event=step_cache threshold=" +
          std::to_string(impl_->step_cache.threshold) + " max_skips=" +
          std::to_string(impl_->step_cache.max_consecutive_skips) +
          " skipped_steps=" + std::to_string(skipped) +
          " computed_steps=" + std::to_string(computed) +
          " total_passes=" + std::to_string(skipped + computed));
      pos_cache.reset();
      neg_cache.reset();
    }
    result.metrics.denoise_ms = Milliseconds(denoise_start);
    // The DiT temporaries are done; give the VAE decoder their memory. The
    // condition caches stay when it has plenty.
    negative_context.reset();
    conditioning.context = std::move(*context);
    context.reset();
    const auto kept = conditioning.Bytes();
    if (observer.write || kept > kDefaultCacheBytes || !RoomForConditioning(rt))
      conditioning = {};
    rt.Trim();
    report("denoised");
    const auto vae_start = Clock::now();
    result.image = DecodeVae(rt, impl_->weights, latent, height, width,
                             cancelled, observer);
    result.metrics.vae_ms = Milliseconds(vae_start);
    result.metrics.total_ms = Milliseconds(total_start);
    result.metrics.resident_weight_bytes = rt.WeightBytes();
    result.metrics.steps = run_steps;
    result.metrics.guidance_scale = guidance;
    if (conditioning.context.rows) {
      rt.SetCacheLimit(kDefaultCacheBytes - kept);
      impl_->conditioning = std::move(conditioning);
    }
    return result;
  } catch (const std::exception& error) {
    // All launches on this request's stream must finish before temporary
    // buffers return to the pool and the next request starts.
    const auto status = hipStreamSynchronize(rt.stream());
    rt.EndUploads();
    // A failed HIP or hipBLAS(Lt) call leaves this process unable to run
    // later requests (they fail with "unspecified launch failure").
    const std::string_view what = error.what();
    if (status != hipSuccess || what.starts_with("Qwen-Image HIP") ||
        what.starts_with("Qwen-Image hipBLAS"))
      impl_->lost.store(true, std::memory_order_release);
    throw;
  } catch (...) {
    (void)hipStreamSynchronize(rt.stream());
    rt.EndUploads();
    throw;
  }
}

bool Model::DeviceLost() const {
  return impl_->lost.load(std::memory_order_acquire);
}

}  // namespace gufo::models::qwen_image_21
