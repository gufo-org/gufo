#ifndef GUFO_SERVER_AUDIO_ASR_API_HPP_
#define GUFO_SERVER_AUDIO_ASR_API_HPP_

#include <string_view>

#include "src/serving/api/api_routes.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"

namespace gufo::server {

inline constexpr std::string_view kAudioAsrApiSchema = "gufo.audio-asr-api.v1";

[[nodiscard]] bool IsAudioAsrApiPath(std::string_view path) noexcept;
[[nodiscard]] HttpResponse HandleAudioAsrApiRequest(const HttpRequest& request,
                                                    AsrService& service);

}  // namespace gufo::server

#endif  // GUFO_SERVER_AUDIO_ASR_API_HPP_
