#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <gufo/ext/text.hpp>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::hip {
// Only registered pairs determine which arithmetic a selection can use.
// Keep this part of the device handle visible to the HIP-free prompt cache.
enum class LoraNumerics { Factors, DenseTile, IndexedTile };
struct DeviceLoraHandle : ext::TextLoraHandle {
  LoraNumerics numerics = LoraNumerics::Factors;
};

struct LoraTags {
  std::string_view cache, snapshot;
};

inline LoraTags PlanTags(const ext::TextLoraSelection& terms) {
  // Steering terms have no multipliers. With no factors, keep the original
  // cache tag and the unprefixed snapshot digest.
  if (std::ranges::all_of(
          terms, [](const auto& term) { return term.multipliers.empty(); }))
    return {"gufo-text-lora-fp32-v1", ""};
  auto numerics = LoraNumerics::Factors;
  for (const auto& term : terms)
    if (const auto* handle =
            dynamic_cast<const DeviceLoraHandle*>(term.handle.get()))
      numerics = std::max(numerics, handle->numerics);
  if (numerics == LoraNumerics::IndexedTile)
    return {"gufo-text-lora-f16-v3", "gufo-device-lora-f16-v3"};
  if (numerics == LoraNumerics::DenseTile)
    return {"gufo-text-lora-f16-v2", "gufo-device-lora-f16-v2"};
  return {"gufo-text-lora-f16-v1", "gufo-device-lora-f16-v1"};
}

// A loaded model's identity for its adapter registrations. Each registration
// keeps it, so a model loaded later at the same address has another one.
class DeviceLoraModel {
public:
  DeviceLoraModel() = default;
  DeviceLoraModel(const DeviceLoraModel&) = delete;
  DeviceLoraModel& operator=(const DeviceLoraModel&) = delete;
  [[nodiscard]] const std::shared_ptr<const void>& id() const noexcept {
    return id_;
  }

private:
  std::shared_ptr<const void> id_ = std::make_shared<const char>();
};

// A direct runner caller can install factors registered on the shared model.
// Publish the lease on first registration or use, including a restored slot.
template<typename T>
class LoraLeases {
public:
  template<typename... Args>
  const std::shared_ptr<T>& Get(const Args&... args) {
    std::call_once(once_, [&] {
      owner_ = std::make_shared<T>(args...);
      initialized_.store(true, std::memory_order_release);
    });
    return owner_;
  }

  // An allocation failure must leave the executor and its dispatch lease
  // intact.
  template<typename U, typename InstallSelection, typename... Args>
  bool Install(std::shared_ptr<U>& active,
               std::shared_ptr<const ext::TextLoraSelection> selection,
               InstallSelection install_selection, const Args&... args) {
    auto next = selection && !selection->empty() ? Get(args...) : nullptr;
    const bool changed = install_selection(std::move(selection));
    active = std::move(next);
    return changed;
  }

  bool Active() const {
    return initialized_.load(std::memory_order_acquire) &&
           owner_.use_count() > 1;
  }

private:
  std::once_flag once_;
  std::atomic<bool> initialized_{false};
  std::shared_ptr<T> owner_;
};

// Keep draft feedback for the four most recently used adapter selections.
// A cycle keeps its own feedback alive even after eviction. Callers serialize
// For as they do the stock feedback.
template<typename T>
class SelectionFeedback {
public:
  template<typename... Args>
  explicit SelectionFeedback(const Args&... args) : fresh_(args...) {}

  std::shared_ptr<T> For(std::span<const std::uint8_t> selection) {
    for (auto it = recent_.begin(); it != recent_.end(); ++it) {
      if (std::ranges::equal(it->selection, selection)) {
        recent_.splice(recent_.begin(), recent_, it);
        return it->value;
      }
    }
    recent_.push_front(
        {{selection.begin(), selection.end()}, std::make_shared<T>(fresh_)});
    if (recent_.size() > 4)
      recent_.pop_back();
    return recent_.front().value;
  }

private:
  struct Entry {
    std::vector<std::uint8_t> selection;
    std::shared_ptr<T> value;
  };
  T fresh_;
  std::list<Entry> recent_;
};

}  // namespace gufo::hip
