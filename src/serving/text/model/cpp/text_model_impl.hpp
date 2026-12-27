#ifndef GUFO_SERVER_TEXT_MODEL_IMPL_HPP_
#define GUFO_SERVER_TEXT_MODEL_IMPL_HPP_

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "src/serving/text/model/cpp/text_model.hpp"
#include "src/serving/text/model/cpp/text_model_state.hpp"

namespace gufo::server {

struct TextModel::Impl : detail::TextModelHost {
  /// This rank's pair, from `set_tp_pair`, and the settings its handshake
  /// compares that the runner does not report.
  std::shared_ptr<TpServePair> tp_pair;
  std::uint32_t tp_max_draft_tokens{0};
  bool tp_yarn{false};
  std::string tp_provider_id;
  /// The requests, from the first load on, under `state_mutex`. A later load
  /// and the end of a pair change what it runs, not its address, which the
  /// routes keep. It is no part of the state, which a request may hold.
  /// Last: it ends before anything its callbacks use.
  std::shared_ptr<GufoTextBackend> backend;

  [[nodiscard]] std::shared_ptr<GufoTextBackend> Backend() const {
    const std::lock_guard<std::mutex> lock(state_mutex);
    return backend;
  }
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_TEXT_MODEL_IMPL_HPP_
