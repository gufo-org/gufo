#include "src/serving/launch/loading_responder.hpp"

#include <cstdint>

namespace gufo::server {

LoadingResponder::LoadingResponder(const std::string& host, int port) {
  responder_ = gufo_loading_responder_start(
      reinterpret_cast<const std::uint8_t*>(host.data()), host.size(), port);
  listening_.store(responder_ != nullptr, std::memory_order_release);
}

LoadingResponder::~LoadingResponder() {
  stop();
  gufo_loading_responder_free(responder_);
  responder_ = nullptr;
}

void LoadingResponder::stop() {
  if (listening_.exchange(false, std::memory_order_acq_rel) &&
      responder_ != nullptr) {
    gufo_loading_responder_stop(responder_);
  }
}

void LoadingResponder::SetProgress(double progress, std::string_view message) {
  if (responder_ != nullptr) {
    gufo_loading_responder_set_progress(
        responder_, progress,
        reinterpret_cast<const std::uint8_t*>(message.data()), message.size());
  }
}

}  // namespace gufo::server
