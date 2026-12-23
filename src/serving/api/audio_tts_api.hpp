#ifndef GUFO_SERVER_AUDIO_TTS_API_HPP_
#define GUFO_SERVER_AUDIO_TTS_API_HPP_

#include <optional>
#include <string_view>

#include "gufo/ext/tts.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"

namespace gufo::server {

inline constexpr std::string_view kAudioTtsApiSchema = "gufo.audio-tts-api.v1";

[[nodiscard]] bool IsAudioTtsApiPath(std::string_view path) noexcept;
[[nodiscard]] HttpResponse HandleAudioTtsApiRequest(const HttpRequest& request,
                                                    TtsService& service);
[[nodiscard]] HttpResponse ValidateAudioTtsRequest(const HttpRequest& request,
                                                   TtsService& service);
[[nodiscard]] std::optional<HttpResponse> DecodeAudioTtsRequest(
    const HttpRequest& request, TtsService& service,
    ext::SynthesisRequest* synthesis);

}  // namespace gufo::server

#endif  // GUFO_SERVER_AUDIO_TTS_API_HPP_
