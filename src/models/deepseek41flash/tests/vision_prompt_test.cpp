// DeepSeek V4.1 Flash image prompt: grid planning (official
// image_processor.plan_image_grid), padding and placeholder expansion.
#include <array>
#include <cstdint>
#include <cstdio>
#include <gufo/ext/image.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "vision/prompt.hpp"

namespace vision = gufo::models::deepseek_v41_flash::vision;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

std::uint32_t Crc32(const std::uint8_t* data, std::size_t size,
                    std::uint32_t crc = 0) {
  crc = ~crc;
  for (std::size_t i = 0; i < size; ++i) {
    crc ^= data[i];
    for (int bit = 0; bit < 8; ++bit)
      crc = (crc >> 1) ^ (0xEDB88320U & (0U - (crc & 1U)));
  }
  return ~crc;
}

void PutU32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8)
    out.push_back(static_cast<std::uint8_t>(value >> shift));
}

void Chunk(std::vector<std::uint8_t>& png, const char* type,
           const std::vector<std::uint8_t>& data) {
  PutU32(png, static_cast<std::uint32_t>(data.size()));
  const auto start = png.size();
  png.insert(png.end(), type, type + 4);
  png.insert(png.end(), data.begin(), data.end());
  PutU32(png, Crc32(png.data() + start, png.size() - start));
}

// An RGB8 PNG of a solid colour, with stored (uncompressed) deflate blocks.
std::shared_ptr<const std::vector<std::uint8_t>> SolidPng(
    std::uint32_t width, std::uint32_t height,
    std::array<std::uint8_t, 3> rgb) {
  std::vector<std::uint8_t> raw;
  for (std::uint32_t y = 0; y < height; ++y) {
    raw.push_back(0);  // filter: none
    for (std::uint32_t x = 0; x < width; ++x)
      raw.insert(raw.end(), rgb.begin(), rgb.end());
  }
  std::vector<std::uint8_t> z{0x78, 0x01};
  for (std::size_t at = 0; at < raw.size();) {
    const auto n = std::min<std::size_t>(65535, raw.size() - at);
    z.push_back(at + n == raw.size() ? 1 : 0);
    z.push_back(static_cast<std::uint8_t>(n));
    z.push_back(static_cast<std::uint8_t>(n >> 8));
    z.push_back(static_cast<std::uint8_t>(~n));
    z.push_back(static_cast<std::uint8_t>(~n >> 8));
    z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(at),
             raw.begin() + static_cast<std::ptrdiff_t>(at + n));
    at += n;
  }
  std::uint32_t a = 1, b = 0;
  for (const auto byte : raw) {
    a = (a + byte) % 65521;
    b = (b + a) % 65521;
  }
  PutU32(z, b << 16 | a);
  std::vector<std::uint8_t> png{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  std::vector<std::uint8_t> header;
  PutU32(header, width);
  PutU32(header, height);
  header.insert(header.end(), {8, 2, 0, 0, 0});
  Chunk(png, "IHDR", header);
  Chunk(png, "IDAT", z);
  Chunk(png, "IEND", {});
  return std::make_shared<const std::vector<std::uint8_t>>(std::move(png));
}

void TestGrids() {
  // Grids of the official image_processor
  // (tools/models/deepseek41flash/vision_reference.py): enlargement below 544^2
  // pixels, padding to 14-pixel patches, a merged grid rounded up, and the
  // 1024-token cap.
  struct Case {
    std::uint32_t width, height;
    vision::ImageGrid grid;
  } cases[] = {
      {2000, 300, {2002, 308, 143, 22, 48, 8}},
      {250, 1900, {252, 1904, 18, 136, 6, 46}},
      {97, 61, {686, 434, 49, 31, 17, 11}},
      {4000, 3000, {1512, 1134, 108, 81, 36, 27}},
  };
  for (const auto& c : cases) {
    const auto grid = vision::PlanGrid(c.width, c.height);
    Expect(grid == c.grid, "grid of " + std::to_string(c.width) + "x" +
                               std::to_string(c.height));
    Expect(grid.Tokens() <= vision::kMaxImageTokens, "token cap");
  }
  Expect(vision::PlanGrid(4000, 3000).Tokens() == 1001, "capped tokens");
}

void TestPad() {
  // A wide solid image keeps its colour and is centred on gray 127.
  const auto decoded =
      gufo::core::DecodeImage(*SolidPng(60, 20, {200, 10, 30}));
  const auto grid = vision::PlanGrid(60, 20);
  const auto padded = vision::PadImage(decoded, grid);
  Expect(padded.width == grid.width && padded.height == grid.height,
         "padded size");
  const auto at = [&](std::uint32_t x, std::uint32_t y, int c) {
    return padded.pixels[(std::size_t{y} * padded.width + x) * 3 + c];
  };
  Expect(at(0, 0, 0) == 127 && at(0, 0, 1) == 127 && at(0, 0, 2) == 127,
         "gray border");
  const auto cx = padded.width / 2, cy = padded.height / 2;
  Expect(at(cx, cy, 0) == 200 && at(cx, cy, 1) == 10 && at(cx, cy, 2) == 30,
         "colour kept");
}

void TestExpand() {
  const int image = vision::kImageToken;
  const std::vector<int> rendered{1, image, 2, 3, image, 4};
  const std::vector images{SolidPng(60, 20, {1, 2, 3}),
                           SolidPng(600, 40, {4, 5, 6})};
  const auto prompt = vision::Expand(rendered, images, "encoder", 1 << 20);
  Expect(prompt.images.size() == 2, "two images");
  const auto& first = prompt.images[0];
  const auto& second = prompt.images[1];
  Expect(first.offset == 1 && first.rendered_offset == 1, "first offset");
  Expect(second.rendered_offset == 4 &&
             second.offset == 1 + first.grid.Tokens() + 2,
         "second offset");
  Expect(prompt.tokens.size() ==
             rendered.size() - 2 + first.grid.Tokens() + second.grid.Tokens(),
         "expanded length");
  for (const auto* span : {&first, &second}) {
    for (std::uint32_t i = 0; i < span->grid.Tokens(); ++i)
      Expect(prompt.tokens[span->offset + i] == image, "span token");
  }
  Expect(prompt.tokens[first.offset + first.grid.Tokens()] == 2,
         "text after the first image");
  Expect(prompt.Expanded(0) == 0 && prompt.Expanded(1) == 1, "Expanded");
  Expect(prompt.Expanded(2) == first.offset + first.grid.Tokens(),
         "Expanded past an image");
  Expect(prompt.Expanded(5) == prompt.tokens.size() - 1, "Expanded end");
  // A prefix holds only the images that start inside it.
  Expect(prompt.IdentityForPrefix(first.offset).empty(), "no image prefix");
  const auto one = prompt.IdentityForPrefix(second.offset);
  Expect(std::equal(one.begin(), one.end(), first.prefix_identity.begin(),
                    first.prefix_identity.end()),
         "first-image prefix");
  Expect(first.prefix_identity != second.prefix_identity, "prefix identities");
  Expect(!prompt.cache_identity.empty(), "cache identity");

  // Identities follow the pixels and the encoder.
  const auto other = vision::Expand(
      rendered, std::vector{images[0], SolidPng(600, 40, {4, 5, 7})}, "encoder",
      1 << 20);
  Expect(other.images[0].prefix_identity == first.prefix_identity &&
             other.cache_identity != prompt.cache_identity,
         "pixel identity");
  const auto encoder = vision::Expand(rendered, images, "other", 1 << 20);
  Expect(encoder.cache_identity != prompt.cache_identity, "encoder identity");

  const auto throws = [](auto&& call) {
    try {
      call();
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  Expect(throws([&] {
           (void)vision::Expand(rendered, std::vector{images[0]}, "encoder",
                                1 << 20);
         }),
         "placeholder count");
  Expect(throws([&] { (void)vision::Expand(rendered, images, "", 1 << 20); }),
         "missing encoder");
  Expect(throws([&] {
           (void)vision::Expand(
               rendered, images, "encoder",
               static_cast<std::uint32_t>(prompt.tokens.size()));
         }),
         "context limit");
  Expect(
      vision::Expand(std::vector<int>{1, 2}, {}, "", 8).cache_identity.empty(),
      "text-only prompt");
}

// #1539: the cache rewrites a re-tokenized reply to the tokens the model
// generated, here 22 to 20 21, and the images move with it. Realign gives what
// Expand gives for the rewritten tokens.
void TestRealign() {
  const int image = vision::kImageToken;
  const auto first = SolidPng(60, 20, {1, 2, 3});
  const auto second = SolidPng(600, 40, {4, 5, 6});
  using Images = std::vector<std::shared_ptr<const std::vector<std::uint8_t>>>;
  const auto expand = [](const std::vector<int>& rendered,
                         const Images& images) {
    return vision::Expand(rendered, images, "encoder", 1 << 20);
  };
  const auto same = [](const vision::Prompt& a, const vision::Prompt& b) {
    if (a.tokens != b.tokens || a.cache_identity != b.cache_identity ||
        a.encoder_identity != b.encoder_identity ||
        a.images.size() != b.images.size())
      return false;
    for (std::size_t i = 0; i < a.images.size(); ++i) {
      const auto& x = a.images[i];
      const auto& y = b.images[i];
      if (!(x.grid == y.grid) || x.offset != y.offset ||
          x.rendered_offset != y.rendered_offset ||
          x.prefix_identity != y.prefix_identity ||
          x.pixels->pixels != y.pixels->pixels)
        return false;
    }
    return true;
  };
  // The prompt's tokens through `seam` replaced by `frontier`.
  const auto rewrite = [](const vision::Prompt& prompt,
                          std::vector<int> frontier, std::size_t seam) {
    frontier.insert(frontier.end(),
                    prompt.tokens.begin() + static_cast<std::ptrdiff_t>(seam),
                    prompt.tokens.end());
    return frontier;
  };

  // A session's first image, after the reply.
  const auto later = expand({1, 22, 50, image, 7}, {first});
  const auto moved =
      vision::Realign(later, rewrite(later, {1, 20, 21, 50}, 3), 1, 3, 4);
  Expect(moved && same(*moved, expand({1, 20, 21, 50, image, 7}, {first})),
         "image after the rewritten reply");

  // An image the frontier ran inside the rewritten tokens, and a later one.
  const auto both = expand({1, 22, image, 23, 50, image, 7}, {first, second});
  const std::size_t span = both.images[0].grid.Tokens();
  std::vector<int> frontier{1, 20, 21};
  frontier.insert(frontier.end(), span, image);
  frontier.insert(frontier.end(), {23, 50});
  const auto seam = span + 4;
  const auto inside = vision::Realign(both, rewrite(both, frontier, seam), 1,
                                      seam, frontier.size());
  Expect(inside && same(*inside, expand({1, 20, 21, image, 23, 50, image, 7},
                                        {first, second})),
         "images inside and after the rewritten reply");

  // Refused: an image straddling `common`, an image run the rewrite lost,
  // and a prompt without its encoder identity, as DecodePrompt gives.
  Expect(!vision::Realign(both, rewrite(both, frontier, seam), 3, seam,
                          frontier.size()),
         "image straddling common");
  auto short_run = frontier;
  short_run.erase(short_run.begin() + 3);
  Expect(!vision::Realign(both, rewrite(both, short_run, seam), 1, seam,
                          short_run.size()),
         "image run not found");
  auto decoded = later;
  decoded.encoder_identity.clear();
  Expect(!vision::Realign(decoded, rewrite(later, {1, 20, 21, 50}, 3), 1, 3, 4),
         "no encoder identity");

  // A text-only prompt takes the tokens.
  const auto text = expand({1, 22, 50, 7}, {});
  const auto retokenized =
      vision::Realign(text, rewrite(text, {1, 20, 21, 50}, 3), 1, 3, 4);
  Expect(retokenized &&
             retokenized->tokens == std::vector<int>({1, 20, 21, 50, 7}) &&
             retokenized->images.empty() && retokenized->cache_identity.empty(),
         "text-only realign");
}

}  // namespace

/// A TP2 peer rebuilds the expanded prompt from its bytes exactly, and
/// refuses bytes that do not describe one.
void TestPromptContext() {
  const int image = vision::kImageToken;
  const std::vector<int> rendered{1, image, 2, 3, image, 4};
  const std::vector images{SolidPng(60, 20, {1, 2, 3}),
                           SolidPng(600, 40, {4, 5, 6})};
  const auto prompt = vision::Expand(rendered, images, "encoder", 1 << 20);
  const auto bytes = vision::EncodePrompt(prompt);
  const auto back = vision::DecodePrompt(bytes, 1 << 20);
  Expect(back.tokens == prompt.tokens &&
             back.cache_identity == prompt.cache_identity &&
             back.images.size() == prompt.images.size(),
         "context round trip");
  for (std::size_t i = 0; i < prompt.images.size(); ++i) {
    const auto& a = prompt.images[i];
    const auto& b = back.images[i];
    Expect(a.grid == b.grid && a.offset == b.offset &&
               a.rendered_offset == b.rendered_offset &&
               a.prefix_identity == b.prefix_identity &&
               a.pixels->width == b.pixels->width &&
               a.pixels->height == b.pixels->height &&
               a.pixels->pixels == b.pixels->pixels,
           "context image round trip");
  }
  Expect(vision::EncodePrompt(back) == bytes, "context re-encodes the same");
  const auto refused = [](std::vector<std::uint8_t> value,
                          std::uint32_t max_context = 1 << 20) {
    try {
      (void)vision::DecodePrompt(value, max_context);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  Expect(refused({bytes.begin(), bytes.end() - 1}), "truncated context");
  auto trailing = bytes;
  trailing.push_back(0);
  Expect(refused(trailing), "trailing context bytes");
  auto format = bytes;
  format[0] = 2;
  Expect(refused(format), "unknown context format");
  Expect(refused(bytes, static_cast<std::uint32_t>(prompt.tokens.size())),
         "context beyond the context limit");
  // The first image's offset: format, identity length and bytes, token count
  // and tokens, image count.
  const std::size_t first = 4 + 4 + 32 + 4 + prompt.tokens.size() * 4 + 4;
  auto moved = bytes;
  moved[first] = 0;  // the span would start on a text token
  Expect(refused(moved), "image span over text tokens");
  auto grid = bytes;
  grid[first + 8] ^= 1;  // the padded width no longer matches its patches
  Expect(refused(grid), "inconsistent image grid");
  // A grid whose 32-bit products wrap: 2^31 patches wide is 0 pixels wide,
  // and its token count wraps to 10, so only bounds refuse it.
  vision::Prompt wrapped;
  wrapped.tokens.assign(12, image);
  wrapped.tokens.front() = 1;
  wrapped.tokens.back() = 2;
  wrapped.cache_identity.assign(32, 7);
  auto empty = std::make_shared<gufo::core::Image>();
  empty->height = 18 * vision::kPatchSize;
  wrapped.images.push_back({.pixels = std::move(empty),
                            .grid = {.width = 0,
                                     .height = 18 * vision::kPatchSize,
                                     .vit_width = 1U << 31,
                                     .vit_height = 18,
                                     .llm_width = ((1U << 31) + 2) / 3,
                                     .llm_height = 6},
                            .offset = 1,
                            .rendered_offset = 1});
  Expect(wrapped.images[0].grid.Tokens() == 10, "wrapped grid fixture");
  Expect(refused(vision::EncodePrompt(wrapped)), "grid whose sizes wrap");
}

int main() {
  try {
    TestGrids();
    TestPad();
    TestExpand();
    TestRealign();
    TestPromptContext();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
  if (failures == 0)
    std::printf("ds41 vision prompt: ok\n");
  return failures == 0 ? 0 : 1;
}
