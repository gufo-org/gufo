#include <exception>
#include <memory>
#include <string>

#include "src/serving/api/model_service_host.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/socket_models.hpp"

namespace gufo::server {
namespace {

AsrService& Of(void* context) {
  return *static_cast<AsrService*>(context);
}

}  // namespace

GufoApiSocketModels SocketModelsHost(AsrService& service) {
  return {
      .context = &service,
      .converses = service.supports_voice(),
      .open_transcriber =
          [](void* context, const GufoWsSession* session, GufoHttpSliceView id,
             GufoAudioTranscriber* callbacks) noexcept -> void* {
        try {
          return OpenTranscriber(Of(context), session, std::string(Text(id)),
                                 callbacks)
              .release();
        } catch (...) {
          return nullptr;
        }
      },
      .open_conversation =
          [](void* context, GufoHttpSliceView id,
             GufoAudioConversation* callbacks) noexcept -> void* {
        try {
          return OpenConversation(Of(context), std::string(Text(id)), callbacks)
              .release();
        } catch (...) {
          return nullptr;
        }
      },
      .close = [](void* model, GufoHttpBytesSink error,
                  void* out) noexcept -> int {
        const std::unique_ptr<SocketModel> owned(
            static_cast<SocketModel*>(model));
        try {
          owned->Finish();
          return 1;
        } catch (const std::exception& raised) {
          if (error != nullptr)
            Pass(error, out, raised.what());
          return -1;
        } catch (...) {
          return -2;
        }
      },
  };
}

}  // namespace gufo::server
