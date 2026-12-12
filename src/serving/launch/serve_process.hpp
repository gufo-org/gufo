#ifndef GUFO_SERVING_LAUNCH_SERVE_PROCESS_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_PROCESS_HPP_

// Process-wide parts of `gufo serve`: the model load log lines, the
// terminate handler and the lost-device shutdown.
#include <chrono>
#include <filesystem>
#include <string>
#include <string_view>

namespace gufo::server {

class ModelLoadLog {
public:
  ModelLoadLog(std::string kind, const std::filesystem::path& artifact);
  ~ModelLoadLog();
  ModelLoadLog(const ModelLoadLog&) = delete;
  ModelLoadLog& operator=(const ModelLoadLog&) = delete;

  void Complete(std::string_view details, bool gpu_loaded = true);

private:
  std::string kind_;
  std::chrono::steady_clock::time_point start_;
  bool completed_{false};
};

// Installs a terminate handler that names the reason before the process dies.
// A HIP or driver failure during a load throws, and an exception that reaches
// the top of main terminates without unwinding the stack, so ModelLoadLog's
// destructor never runs and the log ends at event=load_started.
void ReportTerminationReason();

// Exit status after the GPU context is lost (EX_TEMPFAIL). Only a new process
// recovers, so a supervisor must restart it.
inline constexpr int kDeviceLostExitStatus = 75;

// A lost GPU context cannot recover in-process. Leave through the SIGTERM
// shutdown path so a supervisor restarts the server, and bound that teardown:
// joining requests or freeing device memory may block on the dead device.
void ShutdownAfterDeviceLoss();

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_SERVE_PROCESS_HPP_
