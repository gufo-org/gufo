// Expected results through the C ABI and the production callers.
#include "src/formats/base64/cpp/base64.hpp"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/formats/image/image.hpp"
#include "src/formats/image/image_fetch.hpp"
#include "src/serving/audio/audio_buffer.hpp"
#include "src/serving/audio/audio_stream.hpp"

namespace core = gufo::core;
namespace server = gufo::server;

void Require(bool value) {
  if (!value)
    throw std::runtime_error("base64 expected-result check failed");
}

int main() {
  try {
    for (const auto& [plain, encoded] :
         std::array<std::pair<std::string, std::string>, 7>{
             {{"", ""},
              {"f", "Zg=="},
              {"fo", "Zm8="},
              {"foo", "Zm9v"},
              {"foob", "Zm9vYg=="},
              {"fooba", "Zm9vYmE="},
              {"foobar", "Zm9vYmFy"}}}) {
      Require(core::EncodeBase64(plain) == encoded);
      Require(server::EncodeAudioBase64(plain) == encoded);
      std::string decoded;
      Require(server::DecodeAudioBase64(encoded, plain.size(), &decoded) &&
              decoded == plain);
    }
    const auto check = [](std::string_view text, core::Base64Status expected,
                          core::Base64Options options = {}) {
      std::string bytes = "old";
      Require(core::DecodeBase64(text, options, bytes) == expected);
      if (expected != core::Base64Status::kOk)
        Require(bytes.empty());
    };
    check("a", core::Base64Status::kLength);
    check("=AAA", core::Base64Status::kPadding);
    check("AA=A", core::Base64Status::kAfterPadding);
    check("AA?A", core::Base64Status::kCharacter);
    check("Zh==", core::Base64Status::kNonCanonical);
    check("Zh==", core::Base64Status::kOk, {.canonical = false});
    check("Zm9v", core::Base64Status::kTooLong, {.max_decoded = 2});
    for (std::size_t size = 0; size <= 300; ++size) {
      std::string plain(size, '\0');
      for (std::size_t i = 0; i < size; ++i)
        plain[i] = static_cast<char>(i * 37);
      std::string decoded;
      const auto encoded = core::EncodeBase64(plain);
      Require(server::DecodeAudioBase64(encoded, size, &decoded) &&
              decoded == plain);
      if (size)
        Require(!server::DecodeAudioBase64(encoded, size - 1, &decoded));
    }
    const auto image = core::ReadImageUrl("data:image/png;base64,Zm9v");
    Require(image == std::vector<std::uint8_t>({'f', 'o', 'o'}));
    Require(core::RemoteMediaAllowed());
    Require(!core::IsRemoteMediaUrl("data:image/png;base64,Zm9v"));
    Require(core::IsRemoteMediaUrl("https://example.invalid/x.png"));
    Require(core::IsRemoteMediaUrl("HTTPS://example.invalid/x.png"));
    Require(core::IsRemoteMediaUrl("http://example.invalid/x.png"));
    Require(core::IsRemoteMediaUrl("file:///etc/passwd"));
    Require(!core::IsRemoteMediaUrl("data:audio/wav;base64,Zm9v", true));
    Require(!core::IsRemoteMediaUrl("Zm9v", true));
    // Raw-base64 MP3 audio (0xFF 0xFB sync) starts with "//" and must stay
    // accepted as inline data.
    Require(!core::IsRemoteMediaUrl("//uQAA==", true));
    Require(core::IsRemoteMediaUrl("https://example.invalid/x.wav", true));
    Require(core::IsRemoteMediaUrl("HTTPS://example.invalid/x.wav", true));
    Require(core::IsRemoteMediaUrl("HTTP://example.invalid/x.wav", true));
    Require(core::IsRemoteMediaUrl("FILE:///etc/passwd", true));
    Require(core::IsRemoteMediaUrl("ftp://example.invalid/x.wav", true));
    Require(core::IsRemoteMediaUrl(" https://example.invalid/x.wav", true));
    const auto expect_disabled = [](auto&& fn) {
      bool caught = false;
      try {
        (void)fn();
      } catch (const std::invalid_argument& err) {
        caught =
            std::string_view(err.what()) == core::kRemoteMediaDisabledError;
      }
      Require(caught);
    };
    const auto allow_all = [](std::span<const std::uint8_t>) noexcept {
      return true;
    };
    {
      const core::ScopedThreadRemoteMediaDisable outer;
      Require(!core::RemoteMediaAllowed());
      {
        const core::ScopedThreadRemoteMediaDisable nested;
        Require(!core::RemoteMediaAllowed());
      }
      Require(!core::RemoteMediaAllowed());
      bool other_thread_allowed = false;
      std::jthread([&] {
        other_thread_allowed = core::RemoteMediaAllowed();
      }).join();
      Require(other_thread_allowed);
      // Inline data URLs and raw base64 media remain accepted.
      core::ImageReadBudget budget;
      Require(core::ReadImageUrl("data:image/png;base64,Zm9v", budget) ==
              std::vector<std::uint8_t>({'f', 'o', 'o'}));
      Require(core::ReadAudioUrl("data:audio/wav;base64,Zm9v", budget) ==
              std::vector<std::uint8_t>({'f', 'o', 'o'}));
      Require(core::ReadAudioUrl("Zm9v", budget) ==
              std::vector<std::uint8_t>({'f', 'o', 'o'}));
      Require(core::ReadVideoUrl("data:video/mp4;base64,Zm9v", budget) ==
              std::vector<std::uint8_t>({'f', 'o', 'o'}));
      Require(core::ReadVideoUrl("Zm9v", budget) ==
              std::vector<std::uint8_t>({'f', 'o', 'o'}));
      // Remote URLs are rejected before DNS resolution or connecting.
      for (const auto* url :
           {"https://127.0.0.1:1/x.png",
            "https://remote-must-not-resolve.invalid/x.png",
            "http://example.invalid/x.png", "file:///etc/passwd"}) {
        expect_disabled([&] { return core::ReadImageUrl(url, budget); });
        expect_disabled([&] { return core::ReadAudioUrl(url, budget); });
        expect_disabled([&] { return core::ReadVideoUrl(url, budget); });
        expect_disabled(
            [&] { return core::FetchMediaUrl(url, budget, allow_all); });
      }
      // Text-only image rejection keeps precedence over remote-media policy.
      core::ImageReadBudget no_images{.accepts_images = false};
      bool caught_unsupported = false;
      try {
        (void)core::ReadImageUrl("https://example.invalid/x.png", no_images);
      } catch (const std::invalid_argument& err) {
        caught_unsupported =
            std::string_view(err.what()).find("does not support image input") !=
            std::string_view::npos;
      }
      Require(caught_unsupported);
    }
    Require(core::RemoteMediaAllowed());
    try {
      const core::ScopedThreadRemoteMediaDisable unwind_guard;
      Require(!core::RemoteMediaAllowed());
      throw std::runtime_error("unwind");
    } catch (const std::runtime_error&) {
    }
    Require(core::RemoteMediaAllowed());
    {
      const core::ScopedProcessRemoteMediaDisable process_guard;
      Require(!core::RemoteMediaAllowed());
      {
        const core::ScopedProcessRemoteMediaDisable nested_process;
        const core::ScopedThreadRemoteMediaDisable nested_thread;
        Require(!core::RemoteMediaAllowed());
      }
      Require(!core::RemoteMediaAllowed());
      bool other_thread_allowed = true;
      bool other_thread_blocked = false;
      std::jthread([&] {
        other_thread_allowed = core::RemoteMediaAllowed();
        try {
          core::ImageReadBudget budget;
          (void)core::FetchMediaUrl("https://127.0.0.1:1/x.png", budget,
                                    allow_all);
        } catch (const std::invalid_argument& err) {
          other_thread_blocked =
              std::string_view(err.what()) == core::kRemoteMediaDisabledError;
        }
      }).join();
      Require(!other_thread_allowed && other_thread_blocked);
    }
    Require(core::RemoteMediaAllowed());
    server::AudioBuffer audio;
    std::string error;
    Require(!server::DecodeBase64Wav("?", &audio, &error) && !error.empty());
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
