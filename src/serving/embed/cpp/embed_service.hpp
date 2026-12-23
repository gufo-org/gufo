#ifndef GUFO_SERVING_EMBED_EMBED_SERVICE_HPP_
#define GUFO_SERVING_EMBED_EMBED_SERVICE_HPP_

// What EmbeddingService and RerankService share: the Rust service behind
// them (include/gufo/embed.h) and the C++ side of one request.
#include <gufo/embed.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::server {

/// One request: its cancellation, its runner and where its results stay.
class EmbedCall {
public:
  EmbedCall(const std::function<bool()>& is_cancelled, std::string* error)
      : is_cancelled(is_cancelled), error(error) {}
  virtual ~EmbedCall() = default;
  EmbedCall(const EmbedCall&) = delete;
  EmbedCall& operator=(const EmbedCall&) = delete;

  /// Calls the runner; what `report` points to lives as long as this call.
  virtual void Run(GufoEmbedReport* report) = 0;

  const std::function<bool()>& is_cancelled;
  std::string* error;
  core::ffi::CallbackFailure failure;
};

/// Owns a Rust service.
class EmbedServiceHandle {
public:
  /// Takes a service from gufo_embed_service_new or gufo_embed_launch;
  /// throws when it is null.
  explicit EmbedServiceHandle(GufoEmbedService* service);

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] bool device_lost() const noexcept;
  [[nodiscard]] bool Serves(std::string_view name) const;
  [[nodiscard]] std::string Text(GufoEmbedText text) const;
  [[nodiscard]] std::vector<std::string> Aliases() const;
  /// The prefix of the prompt `name`, if any.
  [[nodiscard]] std::optional<std::string> Prompt(std::string_view name) const;

  /// Runs `call` with the counts in `request`, whose callbacks and context
  /// this sets. Rethrows what the call threw.
  GufoEmbedOutcome Run(GufoEmbedRequest request, EmbedCall& call) const;

private:
  struct Free {
    void operator()(GufoEmbedService* service) const noexcept {
      gufo_embed_service_free(service);
    }
  };
  std::unique_ptr<GufoEmbedService, Free> service_;
};

/// The served names, primary first, as the C interface takes them.
std::vector<GufoServeBytes> ServedNameBytes(
    const std::string& model_id, const std::vector<std::string>& aliases);

}  // namespace gufo::server

#endif  // GUFO_SERVING_EMBED_EMBED_SERVICE_HPP_
