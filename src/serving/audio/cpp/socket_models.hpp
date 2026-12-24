#ifndef GUFO_SERVER_SOCKET_MODELS_HPP_
#define GUFO_SERVER_SOCKET_MODELS_HPP_

#include <gufo/audio.h>

#include <memory>
#include <string>

struct GufoWsSession;

namespace gufo::server {

class AsrService;

/// The model behind one socket of /v1/realtime, whose protocol is in Rust.
class SocketModel {
public:
  SocketModel() = default;
  virtual ~SocketModel() = default;
  SocketModel(const SocketModel&) = delete;
  SocketModel& operator=(const SocketModel&) = delete;
  /// Ends the model's part, and throws what one of its callbacks threw.
  virtual void Finish() = 0;
};

/// A model that transcribes. `callbacks` are valid while it lives, and so must
/// be `service` and `session`.
[[nodiscard]] std::unique_ptr<SocketModel> OpenTranscriber(
    AsrService& service, const GufoWsSession* session, std::string request_id,
    GufoAudioTranscriber* callbacks);

/// As `OpenTranscriber`, for a spoken conversation (OpenAI Realtime "realtime"
/// sessions) with a model that hears and speaks; see docs/internal/server.md.
[[nodiscard]] std::unique_ptr<SocketModel> OpenConversation(
    AsrService& service, std::string request_id,
    GufoAudioConversation* callbacks);

}  // namespace gufo::server

#endif  // GUFO_SERVER_SOCKET_MODELS_HPP_
