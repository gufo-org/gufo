#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <gufo/ext/text.hpp>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace gufo::hip {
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

// Draft feedback that adapted requests learn, kept for one adapter selection
// (DeviceLoraPlan::identity) at a time: another selection starts afresh. A
// cycle that holds the returned object keeps writing to its own selection's
// copy after another selection takes over. For is not synchronized: callers
// serialize it as they do the stock feedback.
template<typename T>
class SelectionFeedback {
public:
  template<typename... Args>
  explicit SelectionFeedback(const Args&... args)
      : fresh_(args...), value_(std::make_shared<T>(fresh_)) {}

  std::shared_ptr<T> For(std::span<const std::uint8_t> selection) {
    if (!std::ranges::equal(selection_, selection)) {
      std::vector<std::uint8_t> next(selection.begin(), selection.end());
      value_ = std::make_shared<T>(fresh_);
      selection_.swap(next);
    }
    return value_;
  }

private:
  T fresh_;
  std::shared_ptr<T> value_;
  std::vector<std::uint8_t> selection_;
};

}  // namespace gufo::hip
