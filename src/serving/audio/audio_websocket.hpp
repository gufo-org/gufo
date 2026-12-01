#ifndef GUFO_SERVER_AUDIO_WEBSOCKET_HPP_
#define GUFO_SERVER_AUDIO_WEBSOCKET_HPP_

#include "src/serving/api/http_server.hpp"

namespace gufo::server {
HttpResponse HandleTtsWebSocket(const HttpRequest& request,
                                TtsService& service);
HttpResponse HandleAsrWebSocket(const HttpRequest& request,
                                AsrService& service);
// A spoken conversation (OpenAI Realtime "realtime" sessions) with a model
// that hears and speaks; see docs/internal/server.md.
HttpResponse HandleVoiceWebSocket(const HttpRequest& request,
                                  AsrService& service);
// A browser client of the conversation WebSocket, served at /voice.
std::string_view VoicePage();
}  // namespace gufo::server

#endif  // GUFO_SERVER_AUDIO_WEBSOCKET_HPP_
