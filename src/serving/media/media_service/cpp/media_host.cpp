#include "src/serving/media/media_service/cpp/media_host.hpp"

#include <chrono>
#include <exception>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "src/platform/os/process.hpp"
#include "src/platform/os/publish.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

void Write(GufoServeWriteFn write, void* context, std::string_view text) {
  const auto bytes = ServeBytes(text);
  write(context, bytes.data, bytes.len);
}

// Creates `root` and takes its single-server lock.
std::unique_ptr<platform::FileLock> LockRoot(
    const std::filesystem::path& root) {
  std::error_code created;
  std::filesystem::create_directories(root, created);
  if (created)
    throw std::runtime_error("cannot create media job root " + root.string() +
                             ": " + created.message());
  bool contended = false;
  std::string holder;
  auto lock = std::make_unique<platform::FileLock>(
      platform::FileLock::TryAcquireProcessLock(root / ".lock", &contended,
                                                &holder));
  if (!lock->valid())
    throw std::runtime_error(
        contended
            ? "media job root " + root.string() + " is in use by process " +
                  holder + "; give each server its own --root"
            : "cannot lock media job root " + root.string());
  return lock;
}

/// Throws when the program was ended, so that the job neither blames the input
/// nor reads what the program left.
bool Run(const GufoMediaProgram& program, const platform::ProcessLimits& limits,
         std::int32_t* status, std::string* text) {
  std::vector<std::string> arguments;
  arguments.reserve(program.count);
  for (const auto& argument : std::span(program.arguments, program.count))
    arguments.emplace_back(ServeText(argument));
  const platform::ProcessWatch watch{
      .output = ServePathOf(program.output),
      .is_cancelled =
          [&control = *program.control] {
            return control.cancelled(control.job);
          },
      .limits = limits};
  const char* executable =
      program.probe ? platform::FfprobeProgram() : platform::FfmpegProgram();
  auto result = platform::RunWatched(executable, arguments, watch,
                                     program.probe ? text : nullptr);
  if (result.end == platform::ProcessEnd::kCancelled)
    throw std::runtime_error("the job was cancelled");
  if (result.end == platform::ProcessEnd::kStalled)
    throw std::runtime_error(
        std::string(program.probe ? "ffprobe" : "ffmpeg") +
        " made no progress for " +
        std::to_string(
            std::chrono::duration_cast<std::chrono::seconds>(limits.stall)
                .count()) +
        " s");
  *status = result.status;
  if (program.probe ? result.status == 0 : result.status >= 0)
    return true;
  *text = result.end == platform::ProcessEnd::kExited
              ? std::string(executable) + " exited with status " +
                    std::to_string(result.status)
              : result.error;
  return false;
}

}  // namespace

int RunMediaProgram(const GufoMediaProgram* program, std::int32_t* status,
                    GufoServeWriteFn write, void* write_ctx,
                    GufoServeWriteFn set_error, void* error_ctx,
                    const platform::ProcessLimits& limits) noexcept {
  try {
    std::string text;
    const bool ok = Run(*program, limits, status, &text);
    if (ok)
      Write(write, write_ctx, text);
    else
      Write(set_error, error_ctx, text);
    return ok ? GUFO_MEDIA_OK : GUFO_MEDIA_FAILED;
  } catch (const std::exception& error) {
    Write(set_error, error_ctx, error.what());
  } catch (...) {
    Write(set_error, error_ctx, "unknown failure");
  }
  return GUFO_MEDIA_RAISED;
}

GufoMediaHost MediaJobsHost() {
  GufoMediaHost host{};
  host.lock_root = [](GufoServeBytes root, GufoServeWriteFn set_error,
                      void* error_ctx) noexcept -> void* {
    try {
      return LockRoot(ServePathOf(root)).release();
    } catch (const std::exception& error) {
      Write(set_error, error_ctx, error.what());
    }
    return nullptr;
  };
  host.unlock_root = [](void* lock) noexcept {
    delete static_cast<platform::FileLock*>(lock);
  };
  host.log = [](bool warning, GufoServeBytes line) noexcept {
    // A line that cannot be logged is lost.
    try {
      Logger::Log(warning ? LogLevel::kWarn : LogLevel::kInfo, "media",
                  ServeText(line));
    } catch (...) {
    }
  };
  host.run_program = [](const GufoMediaProgram* program, std::int32_t* status,
                        GufoServeWriteFn write, void* write_ctx,
                        GufoServeWriteFn set_error, void* error_ctx) noexcept {
    return RunMediaProgram(program, status, write, write_ctx, set_error,
                           error_ctx, {});
  };
  return host;
}

}  // namespace gufo::server
