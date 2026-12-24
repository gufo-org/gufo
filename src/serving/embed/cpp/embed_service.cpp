#include "src/serving/embed/cpp/embed_service.hpp"

#include <stdexcept>
#include <utility>

#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
EmbedServiceHandle::EmbedServiceHandle(GufoEmbedService* service)
    : service_(service) {
  if (!service_)
    throw std::logic_error("Rust embed service failed to start");
}

bool EmbedServiceHandle::ready() const noexcept {
  return gufo_embed_service_ready(service_.get());
}

bool EmbedServiceHandle::device_lost() const noexcept {
  return gufo_embed_service_device_lost(service_.get());
}

std::string EmbedServiceHandle::Text(GufoEmbedText text) const {
  ServeSink sink;
  sink.Check(
      gufo_embed_service_text(service_.get(), text, ServeSink::Write, &sink));
  return std::move(sink.items.at(0));
}

std::vector<std::string> EmbedServiceHandle::Aliases() const {
  ServeSink sink;
  sink.Check(
      gufo_embed_service_aliases(service_.get(), ServeSink::Write, &sink));
  return std::move(sink.items);
}

}  // namespace gufo::server
