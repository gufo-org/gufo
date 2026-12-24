#ifndef GUFO_SERVING_EMBED_EMBED_SERVICE_HPP_
#define GUFO_SERVING_EMBED_EMBED_SERVICE_HPP_

// What EmbeddingService and RerankService share: the Rust service behind
// them (include/gufo/embed.h) and the C++ side of one request.
#include <gufo/embed.h>

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::server {

/// Owns a Rust service.
class EmbedServiceHandle {
public:
  /// Takes a service from gufo_embed_service_new or gufo_embed_launch;
  /// throws when it is null.
  explicit EmbedServiceHandle(GufoEmbedService* service);

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] bool device_lost() const noexcept;
  [[nodiscard]] std::string Text(GufoEmbedText text) const;
  [[nodiscard]] std::vector<std::string> Aliases() const;

  [[nodiscard]] const GufoEmbedService* get() const noexcept {
    return service_.get();
  }

private:
  struct Free {
    void operator()(GufoEmbedService* service) const noexcept {
      gufo_embed_service_free(service);
    }
  };
  std::unique_ptr<GufoEmbedService, Free> service_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_EMBED_EMBED_SERVICE_HPP_
