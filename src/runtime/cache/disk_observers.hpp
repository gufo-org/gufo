#pragma once

#include <functional>

#include "src/runtime/cache/checkpoint.hpp"
#include "src/runtime/cache/disk.hpp"

namespace gufo::cache {

// Disk-tier observers, for an adapter whose payloads are references to bytes
// kept elsewhere that must follow the disk tier's contents (a TP2 pair's
// adapter, whose peer mirrors this disk tier). Opened runs once after startup
// discovery, while Entries() is quiescent. Published runs once a checkpoint
// is durable, before its persistence sources (and so its payloads) are
// released, and not under cache locks. Removed is
// DiskStore::SetRemovalObserver's. Each may be empty.
struct DiskObservers {
  std::function<void(DiskStore&)> opened;
  std::function<void(DiskStore&, CheckpointId)> published;
  std::function<void(bool private_file, DiskFileId)> removed;
};

// An Adapter that also implements this has its observers installed on the
// disk tier. Internal to serving: it is not on the extension surface.
class DiskObserved {
public:
  virtual ~DiskObserved() = default;
  [[nodiscard]] virtual DiskObservers DiskTierObservers() const = 0;
};

}  // namespace gufo::cache
