#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/process.hpp"
#include "src/platform/os/watched_process.hpp"

extern char**
    environ;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

namespace gufo::platform {
namespace {

constexpr std::size_t kIoChunkBytes = 4U << 20U;
constexpr int kAudioChunkSamples = 4096;
constexpr std::size_t kMaxCapturedBytes = 1U << 20U;
constexpr const char* kTooMuchOutput = "media inspection output exceeded 1 MiB";

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool EnsureSigpipeIgnored(std::string* error) {
  static std::once_flag once;
  static int failure = 0;
  std::call_once(once, [] {
    struct sigaction ignore{};
    ignore.sa_handler = SIG_IGN;
    sigemptyset(&ignore.sa_mask);
    if (sigaction(SIGPIPE, &ignore, nullptr) != 0) {
      failure = errno;
    }
  });
  if (failure == 0) {
    return true;
  }
  if (error != nullptr) {
    *error = "cannot ignore SIGPIPE for FFmpeg writers: " +
             std::string(std::strerror(failure));
  }
  return false;
}

void CloseFd(int* descriptor) {
  if (*descriptor >= 0) {
    while (close(*descriptor) != 0 && errno == EINTR) {
    }
    *descriptor = -1;
  }
}

bool MakeNonBlocking(int descriptor, std::string* error) {
  const int flags = fcntl(descriptor, F_GETFL);
  if (flags < 0 || fcntl(descriptor, F_SETFL, flags | O_NONBLOCK) != 0) {
    SetError(error, "cannot configure FFmpeg media pipe: " +
                        std::string(std::strerror(errno)));
    return false;
  }
  return true;
}

bool WaitForChild(pid_t child, int* status, std::string* error) {
  while (waitpid(child, status, 0) < 0) {
    if (errno == EINTR) {
      continue;
    }
    SetError(error, "cannot wait for media process: " +
                        std::string(std::strerror(errno)));
    return false;
  }
  return true;
}

ssize_t CancellableWrite(int descriptor, const void* data, std::size_t bytes,
                         const std::function<bool()>& is_cancelled,
                         const std::atomic<bool>& stop) {
  while (!stop.load(std::memory_order_acquire) &&
         (!is_cancelled || !is_cancelled())) {
    const ssize_t amount = write(descriptor, data, bytes);
    if (amount >= 0) {
      return amount;
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno != EAGAIN && errno != EWOULDBLOCK) {
      return -1;
    }
    struct pollfd readiness{descriptor, POLLOUT, 0};
    const int result = poll(&readiness, 1, 50);
    if (result < 0 && errno != EINTR) {
      return -1;
    }
    if (result > 0 && (readiness.revents & (POLLERR | POLLHUP | POLLNVAL))) {
      errno = EPIPE;
      return -1;
    }
  }
  errno = ECANCELED;
  return -1;
}

int AddCloseUnlessKept(posix_spawn_file_actions_t* actions, int descriptor,
                       int keep_a, int keep_b) {
  if (descriptor == keep_a || descriptor == keep_b) {
    return 0;
  }
  return posix_spawn_file_actions_addclose(actions, descriptor);
}

std::vector<char*> MutableArgv(std::span<std::string> storage) {
  std::vector<char*> arguments;
  arguments.reserve(storage.size() + 1);
  for (std::string& argument : storage) {
    arguments.push_back(argument.data());
  }
  arguments.push_back(nullptr);
  return arguments;
}

/// Starts `program` as the leader of a new process group, whose ID is its own.
int SpawnGroup(pid_t* child, const char* program,
               const posix_spawn_file_actions_t* actions, char** arguments) {
  posix_spawnattr_t attributes;
  int code = posix_spawnattr_init(&attributes);
  if (code != 0)
    return code;
  code = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
  if (code == 0)
    code = posix_spawnattr_setpgroup(&attributes, 0);
  if (code == 0)
    code =
        posix_spawnp(child, program, actions, &attributes, arguments, environ);
  (void)posix_spawnattr_destroy(&attributes);
  return code;
}

/// Whether `child` ended. Its status stays uncollected, so its ID, which is
/// also its group's, cannot pass to another process yet.
bool HasEnded(pid_t child) {
  siginfo_t info{};
  if (waitid(P_PID, static_cast<id_t>(child), &info,
             WEXITED | WNOHANG | WNOWAIT) != 0)
    return errno != EINTR;
  return info.si_pid == child;
}

/// Becomes readable when a process ends.
class EndEvent {
public:
  explicit EndEvent(pid_t child)
      : descriptor_(static_cast<int>(syscall(SYS_pidfd_open, child, 0))) {}
  ~EndEvent() { CloseFd(&descriptor_); }
  EndEvent(const EndEvent&) = delete;
  EndEvent& operator=(const EndEvent&) = delete;

  /// Waits a moment for the end, or for `stream` when it is open. Returns
  /// whether `stream` has something to read.
  [[nodiscard]] bool Wait(int stream = -1) const {
    std::array<pollfd, 2> events = {pollfd{descriptor_, POLLIN, 0},
                                    pollfd{stream, POLLIN, 0}};
    // Without the event, on a kernel or sandbox that refuses it, ask often.
    return poll(events.data(), events.size(), descriptor_ < 0 ? 5 : 50) > 0 &&
           events[1].revents != 0;
  }

private:
  int descriptor_;
};

bool AwaitEnd(pid_t child, const EndEvent& event,
              std::chrono::milliseconds limit) {
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while (!HasEnded(child)) {
    if (std::chrono::steady_clock::now() >= deadline)
      return false;
    (void)event.Wait();
  }
  return true;
}

/// The bytes read by a program that `child` started itself do not show.
ProcessProgress Progress(pid_t child, const std::filesystem::path& output) {
  ProcessProgress progress;
  std::ifstream file("/proc/" + std::to_string(child) + "/io");
  std::string label;
  file >> label >> progress.bytes_read;
  struct stat status{};
  if (!output.empty() && stat(output.c_str(), &status) == 0) {
    progress.output_bytes = static_cast<std::uint64_t>(status.st_size);
    progress.output_time = std::int64_t{status.st_mtim.tv_sec} * 1'000'000'000 +
                           status.st_mtim.tv_nsec;
  }
  return progress;
}

/// Appends what `stream`, which does not block, holds, and closes it at its
/// end. Returns false when `output` would grow too long.
bool Drain(int* stream, std::string* output) {
  std::array<char, 4096> buffer{};
  while (*stream >= 0) {
    const ssize_t amount = read(*stream, buffer.data(), buffer.size());
    if (amount < 0 && errno == EINTR)
      continue;
    if (amount < 0 && errno == EAGAIN)
      return true;
    if (amount <= 0) {
      CloseFd(stream);
      return true;
    }
    if (output->size() + static_cast<std::size_t>(amount) > kMaxCapturedBytes)
      return false;
    output->append(buffer.data(), static_cast<std::size_t>(amount));
  }
  return true;
}

/// Waits until `child` ends or `watch` gives up on it, which the caller then
/// has to stop. The exit status stays uncollected. `stream`, when open, is
/// read into `captured`; `kFailed` means that it held too much.
ProcessEnd Watch(pid_t child, const EndEvent& event, const ProcessWatch& watch,
                 int* stream = nullptr, std::string* captured = nullptr) {
  StallClock clock(watch.limits.stall, std::chrono::steady_clock::now());
  while (true) {
    const bool readable = event.Wait(stream != nullptr ? *stream : -1);
    const bool ended = HasEnded(child);
    // What it wrote before it ended is in the pipe by now. A child of its own
    // may keep the pipe open, so its end is not waited for.
    if ((readable || ended) && stream != nullptr && !Drain(stream, captured))
      return ProcessEnd::kFailed;
    if (ended)
      return ProcessEnd::kExited;
    if (watch.is_cancelled && watch.is_cancelled())
      return ProcessEnd::kCancelled;
    if (clock.Expired(Progress(child, watch.output),
                      std::chrono::steady_clock::now()))
      return ProcessEnd::kStalled;
  }
}

std::string StallMessage(const ProcessLimits& limits) {
  return "FFmpeg made no progress for " +
         std::to_string(
             std::chrono::duration_cast<std::chrono::seconds>(limits.stall)
                 .count()) +
         " s";
}

/// Ends `child`, whose status is uncollected, and the rest of its group, and
/// collects the status. Returns false when it does not disappear; a thread of
/// its own then waits for it.
bool Stop(pid_t child, const EndEvent& event, const ProcessLimits& limits,
          int* status) {
  (void)kill(-child, SIGTERM);
  (void)AwaitEnd(child, event, limits.grace);
  // Also when it ended: children of its own may ignore the first signal.
  (void)kill(-child, SIGKILL);
  if (AwaitEnd(child, event, limits.disappear))
    return WaitForChild(child, status, nullptr);
  std::thread([child] {
    int ignored = 0;
    (void)WaitForChild(child, &ignored, nullptr);
  }).detach();
  return false;
}

}  // namespace

const char* FfmpegProgram() {
  const char* override_val = std::getenv("GUFO_FFMPEG");
  return override_val != nullptr && *override_val != '\0'
             ? override_val
             : GUFO_FFMPEG_EXECUTABLE;
}

const char* FfprobeProgram() {
  const char* override_val = std::getenv("GUFO_FFPROBE");
  return override_val != nullptr && *override_val != '\0'
             ? override_val
             : GUFO_FFPROBE_EXECUTABLE;
}

std::filesystem::path PartialMediaPath(
    const std::filesystem::path& destination) {
  static std::atomic<std::uint64_t> sequence{0};
  const std::string name =
      destination.filename().string() + ".gufo-partial-" +
      std::to_string(static_cast<std::uint64_t>(getpid())) + "-" +
      std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)) + ".mp4";
  return destination.parent_path() / name;
}

std::filesystem::path FindExecutable(std::string_view name) {
  const auto executable = [](const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec) &&
           access(path.c_str(), X_OK) == 0;
  };
  if (name.find('/') != std::string_view::npos)
    return executable(std::filesystem::path(name)) ? std::filesystem::path(name)
                                                   : std::filesystem::path{};
  const char* search = std::getenv("PATH");
  std::string_view rest = search != nullptr ? search : "";
  while (!rest.empty()) {
    const auto end = rest.find(':');
    const auto directory = rest.substr(0, end);
    if (!directory.empty()) {
      auto candidate = std::filesystem::path(directory) / std::string(name);
      if (executable(candidate))
        return candidate;
    }
    rest = end == std::string_view::npos ? std::string_view{}
                                         : rest.substr(end + 1);
  }
  return {};
}

int RunInherited(const char* program, std::span<const std::string> arguments_in,
                 std::string* error) {
  std::vector<std::string> storage;
  storage.reserve(arguments_in.size() + 1);
  storage.emplace_back(program);
  storage.insert(storage.end(), arguments_in.begin(), arguments_in.end());
  std::vector<char*> arguments = MutableArgv(storage);
  pid_t child = -1;
  const int code = posix_spawnp(&child, program, nullptr, nullptr,
                                arguments.data(), environ);
  if (code != 0) {
    SetError(error, "cannot start " + std::string(program) + ": " +
                        std::string(std::strerror(code)));
    return -1;
  }
  int status = 0;
  if (!WaitForChild(child, &status, error))
    return -1;
  if (!WIFEXITED(status)) {
    SetError(error, std::string(program) + " terminated abnormally");
    return -1;
  }
  return WEXITSTATUS(status);
}

bool RunCapture(const char* program, std::span<const std::string> arguments_in,
                std::string* output, std::string* error) {
  std::vector<std::string> storage;
  storage.reserve(arguments_in.size() + 1);
  storage.emplace_back(program);
  storage.insert(storage.end(), arguments_in.begin(), arguments_in.end());
  std::vector<char*> arguments = MutableArgv(storage);
  int stream[2] = {-1, -1};
  if (pipe(stream) != 0) {
    SetError(error, "cannot create media inspection pipe: " +
                        std::string(std::strerror(errno)));
    return false;
  }
  posix_spawn_file_actions_t actions;
  int code = posix_spawn_file_actions_init(&actions);
  if (code == 0) {
    code = posix_spawn_file_actions_adddup2(&actions, stream[1], STDOUT_FILENO);
  }
  if (code == 0) {
    code = posix_spawn_file_actions_addclose(&actions, stream[0]);
  }
  if (code == 0) {
    code = posix_spawn_file_actions_addclose(&actions, stream[1]);
  }
  pid_t child = -1;
  if (code == 0) {
    code = posix_spawnp(&child, program, &actions, nullptr, arguments.data(),
                        environ);
  }
  (void)posix_spawn_file_actions_destroy(&actions);
  CloseFd(&stream[1]);
  if (code != 0) {
    CloseFd(&stream[0]);
    SetError(error, "cannot start " + std::string(program) + ": " +
                        std::string(std::strerror(code)));
    return false;
  }
  output->clear();
  std::array<char, 4096> buffer{};
  while (true) {
    const ssize_t amount = read(stream[0], buffer.data(), buffer.size());
    if (amount < 0 && errno == EINTR) {
      continue;
    }
    if (amount <= 0) {
      break;
    }
    if (output->size() + static_cast<std::size_t>(amount) > kMaxCapturedBytes) {
      CloseFd(&stream[0]);
      (void)kill(child, SIGTERM);
      int ignored = 0;
      (void)WaitForChild(child, &ignored, nullptr);
      SetError(error, kTooMuchOutput);
      return false;
    }
    output->append(buffer.data(), static_cast<std::size_t>(amount));
  }
  CloseFd(&stream[0]);
  int status = 0;
  if (!WaitForChild(child, &status, error)) {
    return false;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    SetError(error,
             std::string(program) + " exited with status " +
                 std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1));
    return false;
  }
  return true;
}

ProcessResult RunWatched(const char* program,
                         std::span<const std::string> arguments_in,
                         const ProcessWatch& watch, std::string* captured) {
  std::vector<std::string> storage;
  storage.reserve(arguments_in.size() + 1);
  storage.emplace_back(program);
  storage.insert(storage.end(), arguments_in.begin(), arguments_in.end());
  std::vector<char*> arguments = MutableArgv(storage);
  ProcessResult result;
  std::array<int, 2> stream = {-1, -1};
  posix_spawn_file_actions_t actions;
  int code = posix_spawn_file_actions_init(&actions);
  if (code != 0) {
    result.error = "cannot start " + std::string(program) + ": " +
                   std::string(std::strerror(code));
    return result;
  }
  // In a group of its own it must not read from the terminal.
  code = posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null",
                                          O_RDONLY, 0);
  if (code == 0 && captured != nullptr) {
    captured->clear();
    // Close-on-exec, so no other program started meanwhile keeps it open.
    if (pipe2(stream.data(), O_CLOEXEC) != 0) {
      result.error = "cannot create media inspection pipe: " +
                     std::string(std::strerror(errno));
      (void)posix_spawn_file_actions_destroy(&actions);
      return result;
    }
    if (!MakeNonBlocking(stream[0], &result.error)) {
      CloseFd(&stream[0]);
      CloseFd(&stream[1]);
      (void)posix_spawn_file_actions_destroy(&actions);
      return result;
    }
    code = posix_spawn_file_actions_adddup2(&actions, stream[1], STDOUT_FILENO);
  }
  pid_t child = -1;
  if (code == 0)
    code = SpawnGroup(&child, program, &actions, arguments.data());
  (void)posix_spawn_file_actions_destroy(&actions);
  CloseFd(&stream[1]);
  if (code != 0) {
    CloseFd(&stream[0]);
    result.error = "cannot start " + std::string(program) + ": " +
                   std::string(std::strerror(code));
    return result;
  }
  const EndEvent event(child);
  int status = 0;
  try {
    result.end = Watch(child, event, watch, &stream[0], captured);
  } catch (...) {
    (void)Stop(child, event, watch.limits, &status);
    CloseFd(&stream[0]);
    throw;
  }
  if (result.end != ProcessEnd::kExited) {
    (void)Stop(child, event, watch.limits, &status);
    if (result.end == ProcessEnd::kFailed)
      result.error = kTooMuchOutput;
  } else if (!WaitForChild(child, &status, &result.error)) {
    result.end = ProcessEnd::kFailed;
  } else if (!WIFEXITED(status)) {
    result.end = ProcessEnd::kFailed;
    result.error =
        std::string(program) + (captured != nullptr ? " exited with status -1"
                                                    : " terminated abnormally");
  } else {
    result.status = WEXITSTATUS(status);
  }
  CloseFd(&stream[0]);
  return result;
}

bool RunMediaMux(const std::filesystem::path& destination,
                 std::span<const std::uint8_t> rgb24, int frame_count,
                 int input_width, int input_height, int output_width,
                 int output_height, int fps,
                 std::span<const float> channel_major_pcm, int samples,
                 int channels, int sample_rate,
                 const std::function<bool()>& is_cancelled,
                 MuxProcessTelemetry* telemetry, std::string* error) {
  return RunMediaMux(destination, rgb24, frame_count, input_width, input_height,
                     output_width, output_height, fps, channel_major_pcm,
                     samples, channels, sample_rate, is_cancelled, telemetry,
                     error, ProcessLimits{});
}

bool RunMediaMux(const std::filesystem::path& destination,
                 std::span<const std::uint8_t> rgb24, int frame_count,
                 int input_width, int input_height, int output_width,
                 int output_height, int fps,
                 std::span<const float> channel_major_pcm, int samples,
                 int channels, int sample_rate,
                 const std::function<bool()>& is_cancelled,
                 MuxProcessTelemetry* telemetry, std::string* error,
                 const ProcessLimits& limits) {
  if (telemetry != nullptr) {
    *telemetry = {};
  }
  const std::size_t frame_bytes =
      static_cast<std::size_t>(input_width) * input_height * 3U;
  const std::uint64_t video_bytes =
      static_cast<std::uint64_t>(frame_count) * frame_bytes;
  const std::uint64_t audio_elements =
      static_cast<std::uint64_t>(samples) * channels;

  std::error_code filesystem_error;
  int video_pipe[2] = {-1, -1};
  int audio_pipe[2] = {-1, -1};
  if (pipe(video_pipe) != 0 || pipe(audio_pipe) != 0) {
    const int saved = errno;
    CloseFd(&video_pipe[0]);
    CloseFd(&video_pipe[1]);
    CloseFd(&audio_pipe[0]);
    CloseFd(&audio_pipe[1]);
    SetError(error, "cannot create FFmpeg media pipes: " +
                        std::string(std::strerror(saved)));
    return false;
  }
  const int audio_target =
      std::max({video_pipe[0], video_pipe[1], audio_pipe[0], audio_pipe[1]}) +
      1;
  const std::string size =
      std::to_string(input_width) + "x" + std::to_string(input_height);
  const std::string output_size =
      std::to_string(output_width) + ":" + std::to_string(output_height);
  const std::string rate = std::to_string(fps);
  const std::string audio_rate = std::to_string(sample_rate);
  const std::string audio_channels = std::to_string(channels);
  const std::string audio_input = "pipe:" + std::to_string(audio_target);
  const std::string output_path = destination.string();
  std::vector<std::string> argument_storage = {
      "ffmpeg",
      "-y",
      "-loglevel",
      "error",
      "-f",
      "rawvideo",
      "-pixel_format",
      "rgb24",
      "-video_size",
      size,
      "-framerate",
      rate,
      "-i",
      "pipe:0",
      "-f",
      "f32le",
      "-ar",
      audio_rate,
      "-ac",
      audio_channels,
      "-i",
      audio_input,
      "-map",
      "0:v:0",
      "-map",
      "1:a:0",
      "-vf",
      "scale=" + output_size + ":flags=lanczos,setsar=1",
      "-c:v",
      "libx264",
      "-preset",
      "fast",
      "-crf",
      "18",
      "-pix_fmt",
      "yuv420p",
      "-c:a",
      "aac",
      "-b:a",
      "192k",
      "-movflags",
      "+faststart",
      output_path,
  };
  std::vector<char*> arguments = MutableArgv(argument_storage);
  posix_spawn_file_actions_t actions;
  int code = posix_spawn_file_actions_init(&actions);
  if (code == 0) {
    code =
        posix_spawn_file_actions_adddup2(&actions, video_pipe[0], STDIN_FILENO);
  }
  if (code == 0) {
    code =
        posix_spawn_file_actions_adddup2(&actions, audio_pipe[0], audio_target);
  }
  const std::array<int, 4> descriptors = {video_pipe[0], video_pipe[1],
                                          audio_pipe[0], audio_pipe[1]};
  for (const int descriptor : descriptors) {
    if (code == 0) {
      code =
          AddCloseUnlessKept(&actions, descriptor, STDIN_FILENO, audio_target);
    }
  }
  pid_t child = -1;
  if (code == 0) {
    code = SpawnGroup(&child, FfmpegProgram(), &actions, arguments.data());
  }
  (void)posix_spawn_file_actions_destroy(&actions);
  CloseFd(&video_pipe[0]);
  CloseFd(&audio_pipe[0]);
  if (code != 0) {
    CloseFd(&video_pipe[1]);
    CloseFd(&audio_pipe[1]);
    std::filesystem::remove(destination, filesystem_error);
    SetError(error, "cannot start FFmpeg: " + std::string(std::strerror(code)));
    return false;
  }
  const EndEvent event(child);
  int status = 0;
  if (!MakeNonBlocking(video_pipe[1], error) ||
      !MakeNonBlocking(audio_pipe[1], error)) {
    CloseFd(&video_pipe[1]);
    CloseFd(&audio_pipe[1]);
    (void)Stop(child, event, limits, &status);
    std::filesystem::remove(destination, filesystem_error);
    return false;
  }

  std::atomic<bool> stop{false};
  std::atomic<int> video_error{0};
  std::atomic<int> audio_error{0};
  std::uint64_t written_video = 0;
  std::uint64_t written_audio = 0;
  std::size_t maximum_audio_staging = 0;
  if (!EnsureSigpipeIgnored(error)) {
    CloseFd(&video_pipe[1]);
    CloseFd(&audio_pipe[1]);
    (void)Stop(child, event, limits, &status);
    std::filesystem::remove(destination, filesystem_error);
    return false;
  }

  std::thread video_thread([&] {
    const std::uint8_t* cursor = rgb24.data();
    std::size_t remaining = rgb24.size();
    while (remaining != 0 && !stop.load(std::memory_order_acquire)) {
      if (is_cancelled && is_cancelled()) {
        stop.store(true, std::memory_order_release);
        break;
      }
      const std::size_t req = std::min(remaining, kIoChunkBytes);
      const ssize_t amount =
          CancellableWrite(video_pipe[1], cursor, req, is_cancelled, stop);
      if (amount <= 0) {
        if ((!is_cancelled || !is_cancelled()) &&
            !stop.load(std::memory_order_acquire)) {
          video_error.store(amount < 0 ? errno : EIO,
                            std::memory_order_release);
        }
        stop.store(true, std::memory_order_release);
        break;
      }
      cursor += amount;
      remaining -= static_cast<std::size_t>(amount);
      written_video += static_cast<std::uint64_t>(amount);
    }
    CloseFd(&video_pipe[1]);
  });
  std::thread audio_thread([&] {
    std::vector<float> interleaved(
        static_cast<std::size_t>(kAudioChunkSamples) * channels);
    maximum_audio_staging = interleaved.size() * sizeof(float);
    int offset = 0;
    while (offset < samples && !stop.load(std::memory_order_acquire)) {
      if (is_cancelled && is_cancelled()) {
        stop.store(true, std::memory_order_release);
        break;
      }
      const int chunk = std::min(kAudioChunkSamples, samples - offset);
      for (int sample = 0; sample < chunk; ++sample) {
        for (int channel = 0; channel < channels; ++channel) {
          interleaved[static_cast<std::size_t>(sample) * channels + channel] =
              channel_major_pcm[static_cast<std::size_t>(channel) * samples +
                                offset + sample];
        }
      }
      const std::uint8_t* cursor =
          reinterpret_cast<const std::uint8_t*>(interleaved.data());
      std::size_t remaining =
          static_cast<std::size_t>(chunk) * channels * sizeof(float);
      while (remaining != 0 && !stop.load(std::memory_order_acquire)) {
        const ssize_t amount = CancellableWrite(audio_pipe[1], cursor,
                                                remaining, is_cancelled, stop);
        if (amount <= 0) {
          if ((!is_cancelled || !is_cancelled()) &&
              !stop.load(std::memory_order_acquire)) {
            audio_error.store(amount < 0 ? errno : EIO,
                              std::memory_order_release);
          }
          stop.store(true, std::memory_order_release);
          break;
        }
        cursor += amount;
        remaining -= static_cast<std::size_t>(amount);
        written_audio += static_cast<std::uint64_t>(amount);
      }
      offset += chunk;
    }
    CloseFd(&audio_pipe[1]);
  });
  // A writer that gives up sets `stop`.
  const ProcessEnd end =
      Watch(child, event,
            {.output = destination,
             .is_cancelled =
                 [&] {
                   return stop.load(std::memory_order_acquire) ||
                          (is_cancelled && is_cancelled());
                 },
             .limits = limits});
  bool waited = false;
  if (end == ProcessEnd::kExited) {
    // A child that FFmpeg left must not keep the pipes open for the writers.
    (void)kill(-child, SIGKILL);
    waited = WaitForChild(child, &status, error);
  } else {
    stop.store(true, std::memory_order_release);
    waited = Stop(child, event, limits, &status);
  }
  video_thread.join();
  audio_thread.join();

  const bool cancelled = is_cancelled && is_cancelled();
  if (telemetry != nullptr) {
    telemetry->video_bytes = written_video;
    telemetry->audio_bytes = written_audio;
    telemetry->maximum_audio_staging_bytes = maximum_audio_staging;
    telemetry->child_status =
        waited && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    telemetry->cancelled = cancelled;
  }
  if (!waited && end == ProcessEnd::kExited) {
    std::filesystem::remove(destination, filesystem_error);
    return false;
  }
  if (cancelled) {
    std::filesystem::remove(destination, filesystem_error);
    SetError(error, "MiniMax H3 media mux cancelled");
    return false;
  }
  if (end == ProcessEnd::kStalled) {
    std::filesystem::remove(destination, filesystem_error);
    SetError(error, StallMessage(limits));
    return false;
  }
  const int writer_error = video_error.load(std::memory_order_acquire) != 0
                               ? video_error.load(std::memory_order_relaxed)
                               : audio_error.load(std::memory_order_acquire);
  if (writer_error != 0) {
    std::filesystem::remove(destination, filesystem_error);
    SetError(error, "cannot stream generated media to FFmpeg: " +
                        std::string(std::strerror(writer_error)));
    return false;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    std::filesystem::remove(destination, filesystem_error);
    SetError(error,
             "FFmpeg exited with status " +
                 std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1));
    return false;
  }
  if (written_video != video_bytes ||
      written_audio != audio_elements * sizeof(float)) {
    std::filesystem::remove(destination, filesystem_error);
    SetError(error, "FFmpeg media streams ended before all bytes were sent");
    return false;
  }
  return true;
}

}  // namespace gufo::platform
