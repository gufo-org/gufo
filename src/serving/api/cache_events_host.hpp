#ifndef GUFO_SERVER_CACHE_EVENTS_HOST_HPP_
#define GUFO_SERVER_CACHE_EVENTS_HOST_HPP_

#include <gufo/api.h>

#include <cstddef>
#include <memory>

#include "src/runtime/cache/checkpoint_events.hpp"

namespace gufo::server {

/// The event log behind the Rust routes GET /cache and GET /cache/events.
class CacheEvents {
public:
  CacheEvents(std::shared_ptr<cache::CheckpointEventLog> log,
              std::size_t max_connections);

  /// Valid while this lives.
  [[nodiscard]] GufoApiCacheEvents Table() const;

  [[nodiscard]] const cache::CheckpointEventLog& log() const { return *log_; }
  /// How many streams may be open: one connection stays free.
  [[nodiscard]] std::size_t max_streams() const { return max_streams_; }

private:
  std::shared_ptr<cache::CheckpointEventLog> log_;
  std::size_t max_streams_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_CACHE_EVENTS_HOST_HPP_
