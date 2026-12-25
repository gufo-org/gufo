#ifndef GUFO_TESTS_CLI_SERVE_FAKE_MODEL_HPP_
#define GUFO_TESTS_CLI_SERVE_FAKE_MODEL_HPP_

// What the models of gufo_services_program share: they do what a request asks
// and log it.
#include <atomic>
#include <chrono>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

#include "gufo/ext/registry.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::fake {

using Cancel = std::function<bool()>;

/// The test waits for these lines.
inline void Tell(std::string_view what) {
  gufo::server::Logger::Error("model", what);
}

/// Set by a request whose model then takes its time to unload.
inline std::atomic<bool> slow_unload{false};

/// Does what the text of a request asks; false when it was cancelled.
inline bool Obey(const std::string& task, const Cancel& cancelled, bool* lost) {
  Tell("began " + task);
  if (task == "throw")
    throw std::runtime_error("the runner threw");
  if (task == "unload slowly")
    slow_unload = true;
  if (task == "lose")
    *lost = true;
  // Until the client or the server gives up.
  while (task == "wait" && !cancelled())
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  if (task == "wait") {
    Tell("cancelled " + task);
    return false;
  }
  // A runner that does not look at its cancellation.
  if (task == "hold")
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
  // One that never comes back; only the process can end it.
  if (task == "hang")
    std::this_thread::sleep_for(std::chrono::minutes(5));
  Tell("finished " + task);
  return true;
}

struct Unload {
  ~Unload() {
    // A runner may keep the check of a request, and ask after it ended.
    if (kept)
      (void)kept();
    if (slow_unload) {
      Tell("unloading");
      std::this_thread::sleep_for(std::chrono::seconds(5));
    }
    Tell("unloaded");
  }
  void Keep(const Cancel& cancelled) {
    const std::lock_guard lock(mutex);
    kept = cancelled;
  }
  std::mutex mutex;
  Cancel kept;
};

/// The audio, frame and object models.
void RegisterMediaModels();
void ListMediaModels(ext::Registry& registry);
/// The image and video models.
void RegisterVisionModels();

}  // namespace gufo::fake

#endif  // GUFO_TESTS_CLI_SERVE_FAKE_MODEL_HPP_
