#include <gufo/cache_manifest.h>
#include <gufo/tokenizer_json.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <string_view>
#include <vector>

#include "src/families/qwen/text/tokenizer.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/formats/gzip/cpp/gzip.hpp"
#include "src/formats/safetensors/cpp/safetensors.hpp"
#include "tools/fuzz/cpp/rejected.hpp"

namespace {

void ReadTokenizer(std::span<const std::uint8_t> bytes) {
  GufoTokenizerJson* tokenizer = nullptr;
  (void)gufo_tokenizer_json_parse(
      bytes.data(), bytes.size(), 1U << 20U, &tokenizer,
      [](void*, const uint8_t*, size_t) {}, nullptr);
  if (tokenizer == nullptr) {
    return;
  }
  GufoTokenizerJsonMeta meta{};
  (void)gufo_tokenizer_json_meta(tokenizer, &meta);
  GufoTokenizerJsonVocabEntry entry{};
  for (std::size_t i = 0; i < gufo_tokenizer_json_vocab_len(tokenizer); ++i) {
    (void)gufo_tokenizer_json_vocab_at(tokenizer, i, &entry);
  }
  gufo_tokenizer_json_free(tokenizer);
}

void ReadManifest(std::span<const std::uint8_t> bytes) {
  const GufoCacheManifestSink sink{
      .context = nullptr,
      .begin = [](void*, const GufoCacheManifest*) { return 0; },
      .tokens = [](void*, const uint32_t*, size_t) { return 0; },
      .component = [](void*, const GufoCacheComponent*) { return 0; },
      .chunks = [](void*, const GufoCachePayload*, size_t) { return 0; },
  };
  (void)gufo_cache_manifest_decode(bytes.data(), bytes.size(), &sink);
}

void ReadGzip(std::span<const std::uint8_t> bytes) {
  const auto size = gufo::core::GzipRecordedSize(std::as_bytes(bytes));
  std::vector<std::byte> out(std::min<std::size_t>(size.value_or(0), 1U << 24U));
  (void)gufo::core::DecodeGzip(std::as_bytes(bytes), out);
}

// A tokenizer that loads must also encode and decode any text.
void UseTokenizer(const gufo::tokenization::QwenTokenizer* tokenizer,
                  std::string_view text) {
  if (tokenizer == nullptr) {
    return;
  }
  (void)tokenizer->Decode(tokenizer->Encode(text.substr(0, 4096)));
}

}  // namespace

// Files a user downloads, and the cache's own manifest.
extern "C" void fuzz_files(std::uint8_t route, const std::uint8_t* data,
                           std::size_t len) {
  using gufo::tokenization::QwenTokenizer;
  const std::span bytes(data, len);
  const std::string_view text(reinterpret_cast<const char*>(data), len);
  try {
    switch (route % 6) {
      case 0:
        if (const auto reader = gufo::core::GgufReader::OpenMemory(data, len)) {
          UseTokenizer(QwenTokenizer::CreateFromGguf(*reader).get(), text);
        }
        break;
      case 1:
        (void)gufo::safetensors::Parse(std::as_bytes(bytes));
        break;
      case 2:
        ReadGzip(bytes);
        break;
      case 3:
        ReadTokenizer(bytes);
        break;
      case 4:
        ReadManifest(bytes);
        break;
      default:
        UseTokenizer(QwenTokenizer::CreateFromTokenizerJson(text, 0).get(),
                     text);
    }
  } catch (const std::exception& error) {
    Rejected(error);
  }
}
