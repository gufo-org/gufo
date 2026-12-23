#include "src/serving/embed/cpp/embed_service.hpp"

#include <stdexcept>
#include <utility>

#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

/// Collects what a service writes, one item per call.
struct Sink {
  std::vector<std::string> items;
  core::ffi::CallbackFailure failure;

  static void Write(void* context, const std::uint8_t* data,
                    std::size_t len) noexcept {
    core::ffi::Call<Sink>(context, [&](Sink& sink) {
      sink.items.emplace_back(ServeText({data, len}));
    });
  }

  void Check(bool written) const {
    failure.Rethrow();
    if (!written)
      throw std::logic_error("Rust embed service failed internally");
  }
};

}  // namespace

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

bool EmbedServiceHandle::Serves(std::string_view name) const {
  return gufo_embed_service_serves(service_.get(), ServeBytes(name));
}

std::string EmbedServiceHandle::Text(GufoEmbedText text) const {
  Sink sink;
  sink.Check(gufo_embed_service_text(service_.get(), text, Sink::Write, &sink));
  return std::move(sink.items.at(0));
}

std::vector<std::string> EmbedServiceHandle::Aliases() const {
  Sink sink;
  sink.Check(gufo_embed_service_aliases(service_.get(), Sink::Write, &sink));
  return std::move(sink.items);
}

std::optional<std::string> EmbedServiceHandle::Prompt(
    std::string_view name) const {
  Sink sink;
  const bool found = gufo_embed_service_prompt(service_.get(), ServeBytes(name),
                                               Sink::Write, &sink);
  sink.failure.Rethrow();
  if (!found)
    return std::nullopt;
  return std::move(sink.items.at(0));
}

GufoEmbedOutcome EmbedServiceHandle::Run(GufoEmbedRequest request,
                                         EmbedCall& call) const {
  request.context = &call;
  request.cancelled = [](void* context) noexcept -> int {
    return core::ffi::Call<EmbedCall>(context, -1, [](EmbedCall& call) {
      return call.is_cancelled && call.is_cancelled() ? 1 : 0;
    });
  };
  request.run = [](void* context, GufoEmbedReport* report) noexcept -> bool {
    return core::ffi::Call<EmbedCall>(context, false, [&](EmbedCall& call) {
      call.Run(report);
      return true;
    });
  };
  request.set_error = [](void* context, GufoServeBytes message) noexcept {
    core::ffi::Call<EmbedCall>(context, [&](EmbedCall& call) {
      if (call.error != nullptr)
        *call.error = ServeText(message);
    });
  };
  const auto outcome = gufo_embed_service_run(service_.get(), &request);
  call.failure.Rethrow();
  if (outcome == GUFO_EMBED_RAISED || outcome == GUFO_EMBED_INTERNAL)
    throw std::logic_error("Rust embed service failed internally");
  return outcome;
}

std::vector<GufoServeBytes> ServedNameBytes(
    const std::string& model_id, const std::vector<std::string>& aliases) {
  std::vector<GufoServeBytes> names{ServeBytes(model_id)};
  for (const auto& alias : aliases)
    names.push_back(ServeBytes(alias));
  return names;
}

}  // namespace gufo::server
