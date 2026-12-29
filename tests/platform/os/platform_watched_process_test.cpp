// Programs that hang, ignore the signal to end, leave a child behind or print
// too much, run by RunWatched, and an FFmpeg that stops reading, run by
// RunMediaMux. This program plays them: started with `--as <part>
// [argument...]`, or with the part in GUFO_TEST_MUX, it is one of them. A part
// that hangs gives up after a minute, so a failed check leaves nothing running
// for long.
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "src/platform/os/env.hpp"
#include "src/platform/os/watched_process.hpp"

#if !defined(_WIN32)
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
extern char** environ;
#endif

namespace {

using namespace std::chrono_literals;
namespace fs = std::filesystem;
namespace platform = gufo::platform;
using Clock = std::chrono::steady_clock;
using platform::ProcessEnd;
using platform::ProcessResult;
using platform::ProcessWatch;

/// Long enough for a busy machine to start a program.
constexpr auto kStall = 1000ms;
/// Far above what a stop takes, far below the minute a part hangs.
constexpr auto kSoon = 15s;

int failures = 0;

void Check(bool condition, std::string_view name) {
  if (!condition) {
    std::cerr << "FAIL: " << name << '\n';
    ++failures;
  }
}

std::string Read(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input), {}};
}

[[noreturn]] void Hang() {
  std::this_thread::sleep_for(60s);
  std::_Exit(9);
}

/// Repeats `step` for longer than the stall limit of the tests.
void Slowly(const std::function<void()>& step) {
  for (int i = 0; i < 12; ++i) {
    step();
    std::this_thread::sleep_for(kStall / 4);
  }
}

int Play(std::string_view part, const std::vector<std::string>& arguments) {
  if (part == "exit")
    return std::stoi(arguments.at(0));
  if (part == "print") {
    std::cout << std::string(std::stoul(arguments.at(0)), 'x');
    return 0;
  }
  if (part == "echo") {
    for (const auto& argument : arguments)
      std::cout << '[' << argument << ']';
    return 0;
  }
  if (part == "abort") {
    (void)std::raise(SIGTERM);
    return 1;
  }
  if (part == "hang")
    Hang();
  if (part == "hang after output") {
    std::cout << "partial" << std::flush;
    Hang();
  }
  if (part == "repeat") {
    for (int i = 0; i < 1200; ++i) {
      std::cout << "progress=continue\n" << std::flush;
      std::this_thread::sleep_for(50ms);
    }
    return 9;
  }
  if (part == "write slowly") {
    std::ofstream file(arguments.at(0), std::ios::binary);
    Slowly([&] { file << 'x' << std::flush; });
    return 0;
  }
  if (part == "read slowly") {
    Slowly([&] { (void)Read(arguments.at(0)); });
    return 0;
  }
#if !defined(_WIN32)
  if (part == "ignore the signal") {
    std::signal(SIGTERM, SIG_IGN);
    std::ofstream(arguments.at(0)) << "ready";
    Hang();
  }
  if (part == "end politely") {
    static std::string path;
    path = arguments.at(0);
    std::signal(SIGTERM, [](int) {
      std::ofstream(path) << "asked";
      std::_Exit(0);
    });
    Hang();
  }
  if (part == "leave a child" || part == "hang with a child") {
    // The child ignores the signal and keeps standard output open.
    std::string self = arguments.at(0);
    std::string as = "--as";
    std::string child_part = "ignore the signal";
    std::string ready = arguments.at(1);
    char* child_arguments[] = {self.data(), as.data(), child_part.data(),
                               ready.data(), nullptr};
    pid_t child = -1;
    if (posix_spawn(&child, self.c_str(), nullptr, nullptr, child_arguments,
                    environ) != 0)
      return 8;
    std::ofstream(ready + ".pid") << child;
    while (Read(ready) != "ready")
      std::this_thread::sleep_for(1ms);
    std::cout << "done" << std::flush;
    if (part == "leave a child")
      return 0;
    Hang();
  }
#endif
  return 7;
}

/// Plays FFmpeg for RunMediaMux.
int PlayMux(std::string_view part, const std::vector<std::string>& arguments) {
  std::vector<fs::path> inputs;
  for (std::size_t i = 0; i + 1 < arguments.size(); ++i) {
    if (arguments[i] != "-i")
      continue;
    std::string input = arguments[i + 1];
    if (input.starts_with("pipe:"))
      input = "/dev/fd/" + input.substr(5);
    inputs.emplace_back(input);
  }
  std::ifstream video(inputs.at(0), std::ios::binary);
  std::ifstream audio(inputs.at(1), std::ios::binary);
  std::ofstream(arguments.back()) << "partial" << std::flush;
  if (part == "exit early")
    return 4;
#if !defined(_WIN32)
  if (part == "leave a child") {
    // The child keeps the pipes open and reads nothing.
    std::string self = std::getenv("GUFO_FFMPEG");
    std::string as = "--as";
    std::string child_part = "ignore the signal";
    std::string ready = arguments.back() + ".ready";
    char* child_arguments[] = {self.data(), as.data(), child_part.data(),
                               ready.data(), nullptr};
    pid_t child = -1;
    if (posix_spawn(&child, self.c_str(), nullptr, nullptr, child_arguments,
                    environ) != 0)
      return 8;
    std::ofstream(ready + ".pid") << child;
    while (Read(ready) != "ready")
      std::this_thread::sleep_for(1ms);
    return 4;
  }
#endif
  if (part == "stop reading") {
    (void)video.get();
    Hang();
  }
  if (part == "close the input") {
    video.close();
#if !defined(_WIN32)
    ::close(STDIN_FILENO);
#endif
    Hang();
  }
  const std::string frames(std::istreambuf_iterator<char>(video), {});
  const std::string samples(std::istreambuf_iterator<char>(audio), {});
  if (part == "never finish")
    Hang();
  std::ofstream(arguments.back()) << frames.size() << ' ' << samples.size();
  return 0;
}

struct Outcome {
  ProcessResult result;
  Clock::duration took{};
};

struct Runner {
  std::string self;

  Outcome operator()(std::string part, std::vector<std::string> arguments,
                     const ProcessWatch& watch,
                     std::string* captured = nullptr) const {
    arguments.insert(arguments.begin(), {"--as", std::move(part)});
    const auto start = Clock::now();
    auto result =
        platform::RunWatched(self.c_str(), arguments, watch, captured);
    return {std::move(result), Clock::now() - start};
  }
};

ProcessWatch Limits(std::chrono::milliseconds stall,
                    std::chrono::milliseconds grace = 100ms) {
  return {.output = {},
          .is_cancelled = {},
          .limits = {.stall = stall, .grace = grace, .disappear = 5s}};
}

void StallClockSteps() {
  using platform::StallClock;
  const Clock::time_point start{};
  StallClock clock(3s, start);
  Check(!clock.Expired({}, start + 1s), "one quiet second");
  // The machine slept for an hour.
  Check(!clock.Expired({}, start + 1h), "a long sleep counts as a second");
  Check(!clock.Expired({.bytes_read = 1}, start + 1h + 900ms), "a read");
  Check(!clock.Expired({.bytes_read = 1}, start + 1h + 1900ms), "quiet 1");
  Check(!clock.Expired({.bytes_read = 1}, start + 1h + 2900ms), "quiet 2");
  Check(clock.Expired({.bytes_read = 1}, start + 1h + 3900ms), "quiet 3");
  Check(
      !clock.Expired({.bytes_read = 1, .output_bytes = 1}, start + 1h + 4900ms),
      "a longer file");
  for (int i = 0; i < 2; ++i)
    (void)clock.Expired({.bytes_read = 1, .output_bytes = 1},
                        start + 1h + 5900ms + i * 1s);
  Check(!clock.Expired({.bytes_read = 1, .output_bytes = 1, .output_time = 1},
                       start + 1h + 7900ms),
        "a changed file");
}

void Healthy(const Runner& run, const fs::path& root) {
  const auto watch = Limits(30s);
  auto outcome = run("exit", {"0"}, watch);
  Check(outcome.result.end == ProcessEnd::kExited && outcome.result.status == 0,
        "exit 0");
  outcome = run("exit", {"3"}, watch);
  Check(outcome.result.end == ProcessEnd::kExited && outcome.result.status == 3,
        "exit 3");
  std::string text = "old";
  outcome = run("echo", {"a b", "", "\"q\"", "c\\"}, watch, &text);
  Check(outcome.result.status == 0 && text == "[a b][][\"q\"][c\\]",
        "arguments and output: " + text);
  // More than a pipe holds, and the most that is kept.
  outcome = run("print", {std::to_string(1U << 20U)}, watch, &text);
  Check(outcome.result.status == 0 && text.size() == (1U << 20U), "1 MiB");
  outcome = run("print", {std::to_string((1U << 20U) + 1)}, watch, &text);
  Check(outcome.result.end == ProcessEnd::kFailed &&
            outcome.result.error == "media inspection output exceeded 1 MiB",
        "more than 1 MiB");
  std::string error;
  const std::string much = std::to_string((3U << 20U) + 1);
  Check(platform::RunCapture(run.self.c_str(), {{"--as", "print", much}},
                             {.max_bytes = (3U << 20U) + 1, .is_cancelled = {}},
                             &text, &error) &&
            text.size() == (3U << 20U) + 1,
        "a larger limit: " + error);
  Check(!platform::RunCapture(run.self.c_str(), {{"--as", "print", much}},
                              {.max_bytes = 3U << 20U, .is_cancelled = {}},
                              &text, &error) &&
            error == "media inspection output exceeded 3 MiB",
        "more than a larger limit: " + error);
  Check(!platform::RunCapture(run.self.c_str(), {{"--as", "print", much}},
                              {.is_cancelled = [] { return true; }}, &text,
                              &error) &&
            !error.empty(),
        "a cancelled capture");
  Check(platform::RunCapture(run.self.c_str(), {{"--as", "echo", "a"}}, &text,
                             &error) &&
            text == "[a]",
        "a captured program: " + error);
  Check(!platform::RunCapture(run.self.c_str(), {{"--as", "exit", "3"}}, &text,
                              &error) &&
            error == run.self + " exited with status 3",
        "a captured program that fails: " + error);
  const auto missing = (root / "no-such-program").string();
  const auto result = platform::RunWatched(missing.c_str(), {}, watch);
  Check(result.end == ProcessEnd::kFailed && result.status == -1 &&
            result.error.starts_with("cannot start " + missing + ": "),
        "a missing program: " + result.error);
#if !defined(_WIN32)
  outcome = run("abort", {}, watch);
  Check(outcome.result.end == ProcessEnd::kFailed &&
            outcome.result.error == run.self + " terminated abnormally",
        "a killed program");
#endif
}

void SlowButWorking(const Runner& run, const fs::path& root) {
  auto watch = Limits(kStall);
  watch.output = root / "slow";
  auto outcome = run("write slowly", {watch.output.string()}, watch);
  Check(outcome.result.end == ProcessEnd::kExited &&
            outcome.result.status == 0 && outcome.took > kStall * 2,
        "progress only in the output file");
  std::ofstream(root / "input") << std::string(100, 'x');
  outcome = run("read slowly", {(root / "input").string()}, Limits(kStall));
  Check(outcome.result.end == ProcessEnd::kExited &&
            outcome.result.status == 0 && outcome.took > kStall * 2,
        "progress only in what it reads");
}

void Stuck(const Runner& run) {
  auto outcome = run("hang", {}, Limits(kStall));
  Check(outcome.result.end == ProcessEnd::kStalled && outcome.took >= kStall &&
            outcome.took < kSoon,
        "a silent program");
  std::string text;
  outcome = run("hang after output", {}, Limits(kStall), &text);
  Check(outcome.result.end == ProcessEnd::kStalled && text == "partial",
        "a silent program with its output read");
  outcome = run("repeat", {}, Limits(kStall), &text);
  Check(outcome.result.end == ProcessEnd::kStalled && outcome.took < kSoon,
        "a program that repeats itself");

  auto watch = Limits(60s);
  const auto start = Clock::now();
  watch.is_cancelled = [&] { return Clock::now() - start > 200ms; };
  outcome = run("hang", {}, watch);
  Check(outcome.result.end == ProcessEnd::kCancelled && outcome.took < kSoon,
        "cancelled");
  watch.is_cancelled = []() -> bool { throw std::runtime_error("no answer"); };
  bool thrown = false;
  const auto before = Clock::now();
  try {
    (void)run("hang", {}, watch);
  } catch (const std::runtime_error&) {
    thrown = true;
  }
  Check(thrown && Clock::now() - before < kSoon, "a check that throws");
}

#if !defined(_WIN32)
/// Whether the process is gone: a killed orphan stays for as long as its new
/// parent takes to collect it.
bool Gone(pid_t process) {
  const auto deadline = Clock::now() + kSoon;
  while (Clock::now() < deadline) {
    std::ifstream file("/proc/" + std::to_string(process) + "/stat");
    std::string line;
    if (!std::getline(file, line) || line.find(") Z ") != std::string::npos)
      return true;
    std::this_thread::sleep_for(5ms);
  }
  return false;
}

void Signals(const Runner& run, const fs::path& root) {
  const auto cancel_once_ready = [](const fs::path& path) {
    auto watch = Limits(60s, 300ms);
    watch.is_cancelled = [path] { return Read(path) == "ready"; };
    return watch;
  };
  const auto ready = root / "ready";
  auto outcome =
      run("ignore the signal", {ready.string()}, cancel_once_ready(ready));
  Check(outcome.result.end == ProcessEnd::kCancelled && outcome.took >= 300ms &&
            outcome.took < kSoon,
        "a program that ignores the signal");

  // It gets the time to end by itself.
  const auto asked = root / "asked";
  outcome = run("end politely", {asked.string()}, Limits(kStall, 10s));
  Check(outcome.result.end == ProcessEnd::kStalled && Read(asked) == "asked" &&
            outcome.took < 5s,
        "a program that ends when asked");

  // Its children go with it, also one that ignores the signal.
  const auto child = root / "child";
  std::string text;
  outcome = run("hang with a child", {run.self, child.string()}, Limits(kStall),
                &text);
  Check(outcome.result.end == ProcessEnd::kStalled && text == "done" &&
            outcome.took < kSoon,
        "a program with a child");
  Check(Gone(std::stoi(Read(child.string() + ".pid"))), "its child is gone");

  // A child that keeps the pipe open does not hold up the result.
  const auto left = root / "left";
  outcome = run("leave a child", {run.self, left.string()}, Limits(60s), &text);
  const auto left_child = std::stoi(Read(left.string() + ".pid"));
  Check(outcome.result.end == ProcessEnd::kExited && text == "done" &&
            outcome.took < kSoon,
        "a program that leaves a child");
  ::kill(left_child, SIGKILL);

  Check(::waitpid(-1, nullptr, WNOHANG) == -1 && errno == ECHILD,
        "every program was collected");
}
#endif

void Mux(const std::string& self, const fs::path& root) {
  (void)platform::SetEnv("GUFO_FFMPEG", self);
  // More video than a pipe holds.
  constexpr int kFrames = 8;
  constexpr int kWidth = 1024;
  constexpr int kHeight = 1024;
  constexpr int kSamples = 1000;
  const std::vector<std::uint8_t> frames(std::size_t{kFrames} * kWidth *
                                         kHeight * 3);
  const std::vector<float> samples(std::size_t{kSamples} * 2);
  const auto output = root / "mux.mp4";
  struct MuxOutcome {
    bool ok{false};
    std::string error;
    Clock::duration took{};
  };
  const auto run = [&](const char* part, std::chrono::milliseconds stall,
                       const std::function<bool()>& is_cancelled) {
    (void)platform::SetEnv("GUFO_TEST_MUX", part);
    MuxOutcome outcome;
    const auto start = Clock::now();
    outcome.ok = platform::RunMediaMux(
        output, frames, kFrames, kWidth, kHeight, kWidth, kHeight, 24, samples,
        kSamples, 2, 48000, is_cancelled, nullptr, &outcome.error,
        {.stall = stall, .grace = 100ms, .disappear = 5s});
    outcome.took = Clock::now() - start;
    (void)platform::UnsetEnv("GUFO_TEST_MUX");
    return outcome;
  };
  auto outcome = run("finish", 10s, {});
  Check(outcome.ok && Read(output) == std::to_string(frames.size()) + " 8000",
        "a mux: " + outcome.error);
  outcome = run("exit early", 10s, {});
  Check(!outcome.ok && !fs::exists(output) && outcome.took < kSoon &&
            outcome.error.starts_with("cannot stream generated media"),
        "an FFmpeg that exits early: " + outcome.error);
#if !defined(_WIN32)
  outcome = run("leave a child", 60s, {});
  Check(!outcome.ok && !fs::exists(output) && outcome.took < kSoon &&
            outcome.error.starts_with("cannot stream generated media"),
        "an FFmpeg that leaves a child: " + outcome.error);
  Check(Gone(std::stoi(Read(output.string() + ".ready.pid"))),
        "the child FFmpeg left is gone");
#endif
  outcome = run("close the input", 60s, {});
  Check(!outcome.ok && !fs::exists(output) && outcome.took < kSoon &&
            outcome.error.starts_with("cannot stream generated media"),
        "an FFmpeg that closes its input: " + outcome.error);
  for (const char* part : {"stop reading", "never finish"}) {
    outcome = run(part, 1s, {});
    Check(!outcome.ok && !fs::exists(output) && outcome.took >= 1s &&
              outcome.took < kSoon &&
              outcome.error == "FFmpeg made no progress for 1 s",
          std::string(part) + ": " + outcome.error);
    const auto start = Clock::now();
    outcome = run(part, 60s, [&] { return Clock::now() - start > 300ms; });
    Check(!outcome.ok && !fs::exists(output) && outcome.took < kSoon &&
              outcome.error == "MiniMax H3 media mux cancelled",
          std::string(part) + ", cancelled: " + outcome.error);
  }
  (void)platform::UnsetEnv("GUFO_FFMPEG");
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> arguments(argv + 1, argv + argc);
  if (arguments.size() >= 2 && arguments[0] == "--as")
    return Play(arguments[1], {arguments.begin() + 2, arguments.end()});
  if (const char* part = std::getenv("GUFO_TEST_MUX");
      part != nullptr && *part != '\0')
    return PlayMux(part, arguments);
  const auto root = fs::temp_directory_path() /
                    ("gufo-watched-process-" +
                     std::to_string(Clock::now().time_since_epoch().count()));
  fs::create_directories(root);
  const Runner run{fs::absolute(argv[0]).string()};
  StallClockSteps();
  Healthy(run, root);
  SlowButWorking(run, root);
  Stuck(run);
  Mux(run.self, root);
#if !defined(_WIN32)
  Signals(run, root);
#endif
  std::error_code ignored;
  fs::remove_all(root, ignored);
  if (failures == 0)
    std::cout << "PASS\n";
  return failures == 0 ? 0 : 1;
}
