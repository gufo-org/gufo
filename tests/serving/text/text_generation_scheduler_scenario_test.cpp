// Records what the text scheduler does, in one transcript, and compares it
// with text_generation_scheduler_scenarios.golden: the order of runner calls,
// the queue decisions, every result and the metrics.
//
// Everything runs on a clock the test owns. C++ code reads
// std::chrono::steady_clock and Rust code clock_gettime(), so this executable
// defines both, and what their timed waits use: pthread_cond_clockwait() and
// the futex system call. Time moves only when a fake runner call or the test
// advances it, so times are exact too.
//
// Requests are scripted from inside runner calls, which run on the
// scheduler's thread: `At("advance 1 #2", ...)` runs its action when that
// call starts. What a scenario submits, cancels or breaks is therefore
// ordered with the scheduler's own work, without sleeps.
//
// The transcript shows what the scheduler does today, not what it must do.
// When a change alters it on purpose, record it again with --record and
// explain the changed lines in the pull request.
//
// Not on Windows: its standard library reads the clock inline, so a test
// cannot replace it.

#include <dlfcn.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstdarg>
#include <ctime>

#include "src/runtime/mem/ledger.hpp"
#include "tests/serving/text/text_generation_scheduler_test_support.hpp"
#include "tests/support/serve_scenario.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {

constexpr std::int64_t kMillisecond = 1'000'000;
std::atomic<std::int64_t> fake_now{1'000'000 * kMillisecond};
// The next reading of this thread, once: a timed-out poll sees its deadline.
thread_local std::int64_t next_reading = 0;
// Deadlines threads currently wait for, beyond one poll interval.
std::mutex parked_mutex;
std::multiset<std::int64_t> parked;
// Advances when the scheduler polls or a runner call starts; a capture ends
// at the next advance, so it is always pending when it is first looked at.
std::atomic<std::uint64_t> capture_epoch{0};
// Ends the captures under way inside the scheduler's poll, so its next pass
// always finds them finished, never finishing between two of its steps.
std::function<void()> settle_poll;
// The thread that made the last runner call.
std::atomic<std::thread::id> scheduler_id;

// Holds the cache's own threads at their reads or writes of cache files.
enum class DiskCall : std::uint8_t { kRead, kWrite };
struct DiskHold {
  std::mutex mutex;
  std::condition_variable released;
  std::string directory;
  std::optional<DiskCall> call;
  bool reached{false};

  void Pass(DiskCall now, int file) {
    std::unique_lock lock(mutex);
    if (call != now || std::this_thread::get_id() == scheduler_id.load())
      return;
    std::array<char, 4096> path{};
    const auto link = "/proc/self/fd/" + std::to_string(file);
    const auto size = ::readlink(link.c_str(), path.data(), path.size());
    if (size <= 0 ||
        !std::string_view(path.data(), size).starts_with(directory))
      return;
    reached = true;
    released.wait(lock, [&] { return call != now; });
  }
  void Hold(DiskCall kind) {
    const std::lock_guard lock(mutex);
    call = kind;
    reached = false;
  }
  void Release() {
    {
      const std::lock_guard lock(mutex);
      call.reset();
    }
    released.notify_all();
  }
  bool Reached() {
    const std::lock_guard lock(mutex);
    return reached;
  }
};
// Never destroyed: a failing scenario exits while a call may still be held.
DiskHold& disk_hold = *new DiskHold;
std::atomic<bool> disk_watched{false};
// The cache's syncs that this executable answered itself.
std::atomic<int> skipped_syncs{0};

void Pass(double milliseconds) {
  fake_now += static_cast<std::int64_t>(milliseconds * kMillisecond);
}

}  // namespace

namespace std::chrono {
inline namespace _V2 {
steady_clock::time_point steady_clock::now() noexcept {
  const auto reading = std::exchange(next_reading, 0);
  return time_point(duration(reading != 0 ? reading : fake_now.load()));
}
}  // namespace _V2
}  // namespace std::chrono

extern "C" ssize_t read(int file, void* output, size_t bytes) {
  static const auto real = reinterpret_cast<ssize_t (*)(int, void*, size_t)>(
      dlsym(RTLD_NEXT, "read"));
  if (disk_watched)
    disk_hold.Pass(DiskCall::kRead, file);
  return real(file, output, bytes);
}

extern "C" ssize_t write(int file, const void* data, size_t bytes) {
  static const auto real =
      reinterpret_cast<ssize_t (*)(int, const void*, size_t)>(
          dlsym(RTLD_NEXT, "write"));
  if (disk_watched)
    disk_hold.Pass(DiskCall::kWrite, file);
  return real(file, data, bytes);
}

// No scenario needs its files to outlive a power loss. A real syncfs() waits
// for every dirty page of the filesystem, those of other processes included:
// beside a build that took longer than Until() waits.
extern "C" int syncfs(int /*file*/) noexcept {
  ++skipped_syncs;
  return 0;
}

extern "C" int fsync(int /*file*/) {
  ++skipped_syncs;
  return 0;
}

namespace {

/// Waits until `deadline` on the test's clock. `wait` waits for a short real
/// time and says whether it was woken; `settle` runs a scheduler poll's
/// settling. False when the deadline has passed.
template<class Wait, class Settle>
bool WaitUntil(std::int64_t deadline, const Wait& wait, const Settle& settle) {
  const std::int64_t remaining = deadline - fake_now.load();
  if (remaining <= 0)
    return false;
  // The scheduler polls captures every millisecond. Such a wait ends without
  // moving the clock, so a scenario's times do not count polls.
  // So do the polls of the cache's threads, up to 2 ms apart, which no
  // scenario may have to end by moving the clock.
  const bool cache_poll = disk_watched && remaining <= 2 * kMillisecond &&
                          std::this_thread::get_id() != scheduler_id.load();
  const bool poll = cache_poll || remaining <= kMillisecond;
  if (!poll) {
    const std::lock_guard lock(parked_mutex);
    parked.insert(deadline);
  }
  const bool woken = wait();
  if (!poll) {
    const std::lock_guard lock(parked_mutex);
    parked.erase(parked.find(deadline));
  }
  if (woken)
    return true;
  if (poll) {
    if (!cache_poll) {
      ++capture_epoch;
      if (settle_poll)
        settle();
    }
    return false;
  }
  return fake_now.load() < deadline;
}

/// The real time a fifth of a millisecond from now.
timespec Slice(clockid_t clock) {
  timespec slice{};
  syscall(SYS_clock_gettime, clock, &slice);
  slice.tv_nsec += kMillisecond / 5;
  if (slice.tv_nsec >= 1'000'000'000) {
    slice.tv_nsec -= 1'000'000'000;
    ++slice.tv_sec;
  }
  return slice;
}

std::int64_t Nanoseconds(const timespec& time) {
  return time.tv_sec * 1'000'000'000 + time.tv_nsec;
}

}  // namespace

extern "C" int clock_gettime(clockid_t clock, timespec* time) noexcept {
  if (clock != CLOCK_MONOTONIC)
    return static_cast<int>(syscall(SYS_clock_gettime, clock, time));
  const auto now = fake_now.load();
  *time = {.tv_sec = now / 1'000'000'000, .tv_nsec = now % 1'000'000'000};
  return 0;
}

extern "C" long syscall(long number, ...) noexcept {
  static const auto real =
      reinterpret_cast<long (*)(long, ...)>(dlsym(RTLD_NEXT, "syscall"));
  std::array<long, 6> arguments{};
  va_list list;
  va_start(list, number);
  for (auto& argument : arguments)
    argument = va_arg(list, long);
  va_end(list);
  const auto call = [&] {
    return real(number, arguments[0], arguments[1], arguments[2], arguments[3],
                arguments[4], arguments[5]);
  };
  const auto* until = reinterpret_cast<const timespec*>(arguments[3]);
  if (number != SYS_futex ||
      arguments[1] != (FUTEX_WAIT_BITSET | FUTEX_PRIVATE_FLAG) ||
      until == nullptr)
    return call();
  long result = 0;
  int error = 0;
  const bool waiting = WaitUntil(
      Nanoseconds(*until),
      [&] {
        const timespec slice = Slice(CLOCK_MONOTONIC);
        arguments[3] = reinterpret_cast<long>(&slice);
        result = call();
        error = errno;
        return result == 0 || error != ETIMEDOUT;
      },
      [] { settle_poll(); });
  if (!waiting) {
    errno = ETIMEDOUT;
    return -1;
  }
  // A wait whose slice ended goes on, as after a spurious wake-up.
  if (result != 0 && error == ETIMEDOUT)
    return 0;
  errno = error;
  return result;
}

extern "C" int pthread_cond_clockwait(pthread_cond_t* condition,
                                      pthread_mutex_t* mutex, clockid_t clock,
                                      const timespec* until) {
  if (clock != CLOCK_MONOTONIC)
    return pthread_cond_timedwait(condition, mutex, until);
  const auto deadline = Nanoseconds(*until);
  if (WaitUntil(
          deadline,
          [&] {
            const timespec slice = Slice(CLOCK_REALTIME);
            return pthread_cond_timedwait(condition, mutex, &slice) !=
                   ETIMEDOUT;
          },
          [&] {
            // A submission holds the scenario's gate before the mutex.
            pthread_mutex_unlock(mutex);
            settle_poll();
            pthread_mutex_lock(mutex);
          }))
    return 0;
  // The caller reads the clock again to see that the time is up.
  if (fake_now.load() < deadline)
    next_reading = deadline;
  return ETIMEDOUT;
}

namespace {

using Clock = TextGenerationScheduler::Clock;
using std::chrono::milliseconds;

using gufo::test::transcript;
std::mutex transcript_mutex;

void Line(const std::string& text) {
  const std::lock_guard lock(transcript_mutex);
  transcript << text << '\n';
}

template<class Ready>
void Until(const Ready& ready, std::string_view what) {
  for (int spin = 0; !ready(); ++spin) {
    if (spin == 100'000) {
      std::cerr << transcript.str() << "timed out: " << what << '\n';
      // Not std::exit(): it destroys the globals here, which the threads of
      // the scheduler and the cache still use.
      std::_Exit(1);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

/// Waits until a thread sleeps until `ahead` from now.
void UntilParked(milliseconds ahead) {
  const std::int64_t deadline = fake_now + ahead.count() * kMillisecond;
  Until(
      [&] {
        const std::lock_guard lock(parked_mutex);
        return parked.contains(deadline);
      },
      "a parked thread");
}

std::string Number(double value) {
  std::ostringstream out;
  out << std::setprecision(6) << value;
  return out.str();
}

template<class Values>
std::string List(const Values& values) {
  std::ostringstream out;
  out << '[';
  const char* separator = "";
  for (const auto& value : values) {
    out << separator << value;
    separator = " ";
  }
  out << ']';
  return out.str();
}

/// What each runner call costs on the test's clock.
struct Costs {
  double prefill_token_ms{1};
  /// Added to a pass for each token before it, as attention reads them.
  double prefill_depth_ms{0};
  double advance_ms{10};
};

class ScriptedRunner final : public FakeRunner {
public:
  ScriptedRunner(std::shared_ptr<FakeControl> control, Costs costs)
      : FakeRunner(control), control_(std::move(control)), costs_(costs) {
    control_->before_yield = [this] {
      Step("  yield");
      Pass(group_ms_);
    };
  }

  std::multimap<std::string, std::function<void()>> script;
  bool log_idle{false};
  /// The sessions prepared for a batch, however often.
  mutable std::set<const gufo::cache::Slot*> prepared;
  bool decode_throws{false};
  mutable std::atomic<TextRunnerState*> running{nullptr};
  /// Held while the test's thread submits, so an action never sees a
  /// half-made submission.
  mutable std::recursive_mutex gate;
  /// Ends the captures under way before the next call.
  std::function<void()> settle;
  /// Leaves the calls that only advance a decoder out of the transcript.
  bool quiet{false};

  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset,
                          std::size_t max_input_tokens) const override {
    const auto count = std::min(
        {max_input_tokens, prompt.size() - offset, control_->prefill_capacity});
    const auto groups = state.prefill_yield_groups();
    running = &state;
    Step("prefill " + std::to_string(prompt.front()) +
         " at=" + std::to_string(offset) + " n=" + std::to_string(count) +
         (groups > 1 ? " groups=" + std::to_string(groups) : ""));
    group_ms_ = (costs_.prefill_token_ms * static_cast<double>(count) +
                 costs_.prefill_depth_ms * static_cast<double>(offset)) /
                static_cast<double>(groups);
    const double group_ms = group_ms_;
    auto step = FakeRunner::Prefill(state, prompt, offset, max_input_tokens);
    Pass(group_ms);
    return step;
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    const auto& fake = RequireFakeState(state);
    running = &state;
    Step("advance " + std::to_string(fake.label) + " #" +
             std::to_string(fake.decode_count),
         nested_ == 0 && !quiet);
    if (nested_ == 0)
      Pass(costs_.advance_ms);
    FakeRunner::Advance(state, token);
  }

  void AdvanceBatch(std::span<const TextRunnerAdvance> rows) const override {
    std::vector<TextRunnerToken> labels;
    for (const auto& row : rows)
      labels.push_back(RequireFakeState(row.state.get()).label);
    Step("batch " + List(labels));
    Pass(costs_.advance_ms);
    const Nested nested(nested_);
    FakeRunner::AdvanceBatch(rows);
  }

  TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      gufo::sampling::SamplerState& sampler) const override {
    const auto label = RequireFakeState(state).label;
    running = &state;
    Step("step " + std::to_string(label) + " max=" + std::to_string(max_tokens),
         nested_ == 0);
    if (nested_ == 0)
      Pass(costs_.advance_ms);
    const Nested nested(nested_);
    return FakeRunner::DecodeStep(state, max_tokens, sampler);
  }

  std::vector<TextDecodeStep> DecodeBatch(
      std::span<const gufo::server::TextRunnerDecode> rows) const override {
    std::vector<std::string> labels;
    for (const auto& row : rows)
      labels.push_back(std::to_string(RequireFakeState(row.state.get()).label) +
                       ":" + std::to_string(row.max_tokens));
    Step("steps " + List(labels));
    Pass(costs_.advance_ms);
    const Nested nested(nested_);
    return FakeRunner::DecodeBatch(rows);
  }

  void PrepareBatchExecution(TextRunnerState& state) const override {
    prepared.insert(&RequireFakeState(state).slot);
    FakeRunner::PrepareBatchExecution(state);
  }

  std::string Decode(std::span<const TextRunnerToken> tokens) const override {
    if (decode_throws)
      Step("decode " + List(tokens), false);
    return FakeRunner::Decode(tokens);
  }

  void Idle() const override {
    if (log_idle)
      Step("idle");
    FakeRunner::Idle();
  }

  DeviceProbeStatus PollDevice() const override {
    if (log_idle)
      Step("probe");
    return FakeRunner::PollDevice();
  }

  bool DeviceUsable() const override {
    const bool usable = FakeRunner::DeviceUsable();
    Line(usable ? "  device usable" : "  device unusable");
    return usable;
  }

private:
  struct Nested {
    explicit Nested(int& depth) : depth_(depth) { ++depth_; }
    ~Nested() { --depth_; }
    int& depth_;
  };

  /// Logs a call and runs the action scripted for it, which may throw.
  void Step(const std::string& line, bool log = true) const {
    const std::lock_guard lock(gate);
    scheduler_id = std::this_thread::get_id();
    if (settle)
      settle();
    if (log)
      Line(line);
    auto& actions = const_cast<ScriptedRunner*>(this)->script;
    if (const auto found = actions.find(line); found != actions.end()) {
      const auto action = std::move(found->second);
      actions.erase(found);
      action();
    }
  }

  std::shared_ptr<FakeControl> control_;
  Costs costs_;
  mutable double group_ms_{0};
  mutable int nested_{0};
};

/// The changed samples of the process-wide registry, without buckets.
class MetricsDelta {
public:
  void Print() const {
    std::string changed;
    for (const auto& [name, value] : Samples()) {
      const auto before = before_.find(name);
      const double delta =
          value - (before == before_.end() ? 0.0 : before->second);
      if (std::abs(delta) > 1e-9)
        Line("  " + name + (delta > 0 ? " +" : " ") + Number(delta));
    }
  }

private:
  static std::map<std::string, double> Samples() {
    std::map<std::string, double> samples;
    std::istringstream text(gufo::server::Metrics().registry.Render());
    for (std::string line; std::getline(text, line);) {
      const auto space = line.rfind(' ');
      // The two speed gauges and the maximum keep earlier scenarios' values.
      if (line.starts_with('#') || space == std::string::npos ||
          line.find("_bucket") != std::string::npos ||
          line.starts_with("llamacpp:prompt_tokens_seconds") ||
          line.starts_with("llamacpp:predicted_tokens_seconds") ||
          line.starts_with("llamacpp:n_tokens_max"))
        continue;
      samples[line.substr(0, space)] = std::stod(line.substr(space + 1));
    }
    return samples;
  }
  std::map<std::string, double> before_{Samples()};
};

struct Ask {
  std::size_t prompt{2};
  std::size_t max{3};
  bool stream{false};
  std::string client{};
  std::vector<std::string> stops{};
  std::optional<milliseconds> deadline{};
  bool eos{true};
  bool cache{true};
  bool progress{false};
  bool logprobs{false};
  std::vector<TextRunnerToken> tokens{};
};

class Scenario {
public:
  explicit Scenario(const std::string& name) {
    gufo::test::Section(name);
    control->incremental_text_is_exact = true;
    control->max_context = 8192;
    scheduler_id = std::thread::id{};
  }
  ~Scenario() {
    released = true;
    scheduler.reset();
    settle_poll = {};
    control->accounts.clear();
  }
  Scenario(const Scenario&) = delete;
  Scenario& operator=(const Scenario&) = delete;

  void Start(std::size_t capacity, std::size_t unit = 4, std::size_t pass = 0) {
    policy.prefill_unit_tokens = unit;
    if (!control->scheduling)
      control->scheduling = gufo::ext::TextSchedulingProfile{
          .pass_tokens = pass != 0 ? pass : unit};
    runner = std::make_shared<ScriptedRunner>(control, costs);
    runner->log_idle = log_idle;
    pool = std::make_shared<TextRunnerPool>(runner, capacity, disk, ram);
    pool->SetHostSampler([this] {
      return gufo::ext::HostMemorySample{.available = host_available.load()};
    });
    scheduler = std::make_unique<TextGenerationScheduler>(pool, policy);
  }

  /// Every request ended: a capture still under way changes nothing.
  std::atomic<bool> released{false};

  /// Requests keep checkpoints. A capture made beside the scheduler ends at
  /// the next runner call, or at the next poll when no request can run; one
  /// the scheduler makes itself does not wait.
  void KeepCheckpoints() {
    control->labeled_snapshot_callback = [this](TextRunnerToken label) {
      if (std::this_thread::get_id() == scheduler_id.load()) {
        Line("  capture of " + std::to_string(label) + " by the scheduler");
        return;
      }
      // Not in the transcript: after a request's last token it races with
      // the client.
      const auto epoch = capture_epoch.load();
      Until([&] { return released || capture_epoch != epoch; },
            "the end of a capture");
    };
  }
  void SettleCaptures() {
    runner->settle = [this] {
      Until(
          [&] {
            const bool pending =
                std::ranges::any_of(requests, [](const auto& entry) {
                  return SnapshotPendingForTesting(entry.second);
                });
            if (pending)
              ++capture_epoch;
            return !pending;
          },
          "the captures under way");
    };
    settle_poll = [this] {
      if (std::this_thread::get_id() != scheduler_id.load())
        return;
      const std::lock_guard lock(runner->gate);
      runner->settle();
    };
  }

  void At(const std::string& call, std::function<void()> action) {
    runner->script.emplace(call, std::move(action));
  }
  void ThrowAt(const std::string& call) {
    At(call, [call] { throw std::runtime_error("broken " + call); });
  }

  void Submit(TextRunnerToken label, Ask ask = {}) {
    auto tokens = ask.tokens;
    if (tokens.empty() && ask.prompt != 0) {
      tokens.push_back(label);
      while (tokens.size() < ask.prompt)
        tokens.push_back(label * 10'000 +
                         static_cast<TextRunnerToken>(tokens.size()));
    }
    TextRequestMetadata metadata{
        .client_id = ask.client,
        .request_start = Clock::now(),
        .cache_prompt = ask.cache,
        .stop_at_eos = ask.eos,
        .stop_sequences = ask.stops,
        .return_progress = ask.progress,
    };
    if (ask.deadline)
      metadata.deadline = Clock::now() + *ask.deadline;
    gufo::sampling::SamplingConfig sampling;
    sampling.temperature = 0.0F;
    if (ask.logprobs)
      sampling.logprobs = 1;
    const std::lock_guard lock(runner->gate);
    auto& gone = gone_[label];
    Line("submit " + std::to_string(label));
    try {
      requests[label] = scheduler->Submit(
          std::move(tokens), ask.max, sampling, [&gone] { return gone.load(); },
          ask.stream, std::move(metadata));
    } catch (const TextGenerationError& error) {
      Line("  refused: " + std::string(error.stable_code()) + ' ' +
           std::to_string(error.http_status()) + ": " + error.what());
    } catch (const std::exception& error) {
      Line("  refused: " + std::string(error.what()));
    }
  }

  /// The client's connection is gone; the scheduler asks for it.
  void Disconnect(TextRunnerToken label) {
    Line("disconnect " + std::to_string(label));
    gone_[label] = true;
  }
  void Cancel(TextRunnerToken label) {
    Line("cancel " + std::to_string(label));
    requests.at(label).Cancel();
  }
  void Drop(TextRunnerToken label) {
    Line("drop " + std::to_string(label));
    requests.erase(label);
  }

  void Slots() {
    std::size_t index = 0;
    for (const auto& slot : scheduler->SessionStates()) {
      std::ostringstream out;
      out << "  slot " << index++ << ':';
      if (!slot.processing)
        out << " free";
      else
        out << " request=" << slot.request_id
            << " prompt=" << slot.processed_prompt_tokens << '/'
            << slot.prompt_tokens << " cached=" << slot.cached_prompt_tokens
            << " generated=" << slot.generated_tokens
            << " remaining=" << slot.remaining_tokens
            << " prefill_ms=" << Number(slot.prefill_ms)
            << " decode_ms=" << Number(slot.decode_ms)
            << " drafts=" << slot.draft_rounds << '/' << slot.draft_tokens
            << '/' << slot.draft_accepted_tokens;
      Line(out.str());
    }
    const auto gauge = [](std::string_view name) {
      return gufo::server::testing::Sample(name);
    };
    Line("  processing=" + gauge("llamacpp:requests_processing") +
         " deferred=" + gauge("llamacpp:requests_deferred"));
  }

  void Phases(std::initializer_list<TextRunnerToken> labels) {
    static constexpr std::array kNames{"queued",       "admitted", "prefilling",
                                       "decode_ready", "decoding", "terminal"};
    std::string line = "  phases";
    for (const auto label : labels)
      line += " " + std::to_string(label) + "=" +
              kNames.at(static_cast<std::size_t>(requests.at(label).phase()));
    Line(line);
  }

  /// Waits until `count` requests hold a session.
  void UntilSessions(std::ptrdiff_t count) {
    Until(
        [&] {
          return std::ranges::count_if(
                     scheduler->SessionStates(),
                     [](const auto& slot) { return slot.processing; }) == count;
        },
        "requests with a session");
  }
  void UntilTerminal(TextRunnerToken label) {
    Until(
        [&] {
          const std::lock_guard lock(runner->gate);
          return requests.at(label).phase() == TextRequestPhase::kTerminal;
        },
        "request " + std::to_string(label));
  }

  /// Waits until every request ended, then reads each as its client would.
  void Results() {
    for (const auto& [label, request] : requests)
      UntilTerminal(label);
    released = true;
    for (auto& [label, request] : requests)
      Consume(label);
    requests.clear();
    released = false;
  }

  void Consume(TextRunnerToken label) {
    std::ostringstream out;
    out << "result " << label << ":";
    std::vector<std::string> pieces;
    std::string progress;
    try {
      const auto result = requests.at(label).Wait(
          [&](const gufo::server::TokenPiece& piece) {
            pieces.push_back("'" + std::string(piece.text) + "'" +
                             (piece.logprobs ? "+p" : ""));
            return true;
          },
          [&](const auto& update) {
            progress += " progress=" + std::to_string(update.cache) + "+" +
                        std::to_string(update.processed - update.cache) + "/" +
                        std::to_string(update.total) + "@" +
                        std::to_string(update.time_ms);
            return true;
          });
      Describe(out, result);
    } catch (const TextGenerationError& error) {
      out << " error " << error.stable_code() << ": " << error.what();
    } catch (const std::exception& error) {
      out << " error: " << error.what();
    } catch (...) {
      out << " unknown error";
    }
    out << progress;
    if (!pieces.empty())
      out << " pieces=" << List(pieces);
    Line(out.str());
  }

  static void Describe(std::ostream& out,
                       const TextGenerationScheduler::Result& result) {
    using Finish = gufo::server::TextGenerationBackend::FinishReason;
    static constexpr std::array kFinish{"stop", "stop_sequence", "length",
                                        "cancelled"};
    out << ' '
        << (result.cancelled && result.finish_reason != Finish::kCancelled
                ? "cancelled+"
                : "")
        << kFinish.at(static_cast<std::size_t>(result.finish_reason));
    if (!result.stop_sequence.empty())
      out << "('" << result.stop_sequence << "')";
    if (result.tokens.size() > 32)
      out << " tokens=" << result.tokens.size() << " to "
          << result.tokens.back();
    else
      out << " tokens=" << List(result.tokens) << " text='" << result.text
          << '\'';
    out << " queue=" << result.queue_depth_at_submit << '/'
        << result.client_queue_depth_at_submit
        << " residents=" << result.resident_requests_at_admission
        << " prefill=" << result.prefill_tokens << '/' << result.prompt_tokens
        << " in " << result.prefill_chunks
        << " (max=" << result.max_prefill_chunk_tokens
        << " beside=" << result.active_decode_prefill_chunks
        << " run=" << result.max_consecutive_active_prefill_chunks
        << " groups=" << result.max_prefill_layer_groups
        << " yields=" << result.prefill_yield_rounds << ')'
        << " plan=" << result.execution_plan << '/'
        << result.physical_execution_width
        << " ms: queue=" << Number(result.queue_ms)
        << " ttft=" << Number(result.ttft_ms)
        << " prefill=" << Number(result.prefill_ms)
        << " decode=" << Number(result.decode_ms)
        << " itl=" << Number(result.mean_inter_token_ms) << '/'
        << Number(result.max_inter_token_ms);
    if (result.cached_prompt_tokens != 0)
      out << " cached=" << result.cached_prompt_tokens;
    if (result.draft_rounds != 0)
      out << " drafts=" << result.draft_rounds << '/' << result.draft_tokens
          << '/' << result.draft_accepted_tokens;
    if (!result.logprobs.empty())
      out << " logprobs=" << result.logprobs.size();
    if (!result.prefill_fallback_reason.empty())
      out << " fallback=" << result.prefill_fallback_reason;
    // With logprobs, the bytes depend on the layout of their structures.
    if (result.max_buffered_output_bytes != 0 && result.logprobs.empty())
      out << " buffered=" << result.max_buffered_output_bytes;
  }

  void Invalidated() {
    Line("  invalidated=" + std::to_string(control->invalidations.load()));
  }

  std::shared_ptr<FakeControl> control = std::make_shared<FakeControl>();
  TextSchedulerPolicy policy;
  Costs costs;
  bool log_idle{false};
  std::atomic<std::uint64_t> host_available{std::uint64_t{64} << 30};
  std::optional<gufo::server::TextRunnerDiskCacheOptions> disk;
  gufo::server::TextRunnerRamCacheOptions ram;
  std::shared_ptr<TextRunnerPool> pool;
  std::shared_ptr<ScriptedRunner> runner;
  std::map<TextRunnerToken, TextGenerationScheduler::Request> requests;
  std::unique_ptr<TextGenerationScheduler> scheduler;

private:
  std::map<TextRunnerToken, std::atomic<bool>> gone_;
};

// ---------------------------------------------------------------------------

void Lengths() {
  {
    Scenario s("lengths and stops");
    s.control->output_pieces = {"a", "b", "c", "d", "e", "f", "g", "h"};
    s.Start(1);
    s.Submit(1, {.prompt = 0});
    s.Submit(1, {.prompt = 8192});
    s.Submit(1, {.max = 1});
    s.Results();
    s.Submit(2, {.prompt = 8190, .max = 100});  // the context ends it
    s.Results();
    s.Submit(3, {.max = 0});  // no limit: the runner stops
    s.Results();
    s.Submit(4, {.max = 8, .stops = {"cd"}});
    s.Results();
    s.Submit(5, {.max = 8, .stream = true, .stops = {"cx", "f"}});
    s.Results();
    s.Submit(6, {.max = 4, .stream = true, .stops = {"dx"}});  // flushed tail
    s.Results();
    s.Submit(7, {.stops = {""}});
    s.Results();
  }
  {
    Scenario s("end of sequence");
    s.control->eos_after = 2;
    s.control->held_text = "!";
    s.Start(2);
    s.Submit(1, {.max = 5, .stream = true});
    s.Results();
    s.Submit(2, {.max = 5, .stream = true, .eos = false});
    s.Results();
    s.Submit(3, {.max = 5, .stream = true, .stops = {"!"}});
    s.Results();
  }
  {
    Scenario s("the last token is not advanced when nothing is kept");
    s.control->final_token_advance_required = false;
    s.Start(1);
    s.Submit(1);
    s.Results();
  }
  {
    Scenario s("text decoded at the end");
    s.control->incremental_text_is_exact = false;
    s.Start(1);
    s.Submit(1, {.stream = true});
    s.Results();
    s.Submit(2, {.stops = {"x"}});
  }
}

void Admission() {
  {
    Scenario s("queue limits");
    s.policy.max_pending_requests = 3;
    s.policy.max_pending_requests_per_client = 2;
    s.Start(1);
    s.At("prefill 1 at=0 n=2", [&] {
      s.Submit(2, {.client = "a"});
      s.Submit(3, {.client = "a"});
      s.Submit(4, {.client = "a"});  // the client's third
      s.Submit(5, {.client = "b"});
      s.Submit(6, {.client = "c"});  // the queue's fourth
      s.Slots();
      s.Phases({1, 2, 3, 5});
    });
    s.At("prefill 5 at=0 n=2", [&] {
      s.Submit(7, {.client = "a"});
      s.Submit(8, {.client = "a"});
    });
    s.Submit(1);
    s.UntilTerminal(1);
    Until(
        [&] {
          const std::lock_guard lock(s.runner->gate);
          return s.requests.contains(7);
        },
        "the late submissions");
    s.Results();
  }
  {
    Scenario s("no queue");
    s.policy.max_pending_requests = 0;
    s.policy.max_pending_requests_per_client = 0;
    s.Start(2);
    s.At("prefill 1 at=0 n=2", [&] {
      s.Submit(2);
      s.Submit(3);
    });
    s.At("advance 1 #1", [&] {
      s.Submit(4);
      s.Slots();
    });
    s.Submit(1);
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("clients take turns");
    s.Start(1);
    s.At("prefill 1 at=0 n=2", [&] {
      for (TextRunnerToken label : {2, 3, 4})
        s.Submit(label, {.max = 1, .client = "a"});
      for (TextRunnerToken label : {5, 6})
        s.Submit(label, {.max = 1, .client = "b"});
      s.Submit(7, {.max = 1, .client = "c"});
    });
    s.Submit(1, {.max = 1});
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("host memory");
    s.control->prompt_state_bytes_per_token = 10;
    s.control->prompt_admission_budget_bytes = 100;
    s.Start(2);
    s.At("prefill 1 at=0 n=4", [&] {
      s.Submit(2, {.prompt = 7});
      s.Submit(3, {.prompt = 6});
      s.host_available = std::uint64_t{1} << 30;
      s.Submit(4);
      s.host_available = std::uint64_t{64} << 30;
    });
    s.Submit(1, {.prompt = 4});
    s.UntilTerminal(1);
    s.Results();
    s.Submit(5, {.prompt = 10});  // every charge was returned
    s.Results();
  }
  {
    Scenario s("a stream's start");
    s.Start(1);
    std::vector<std::string> heard;
    std::thread client;
    s.At("advance 1 #0", [&] {
      s.Submit(2, {.max = 1, .stream = true, .progress = true});
      client = std::thread([&, &request = s.requests.at(2)] {
        (void)request.Wait(
            [&](const auto& piece) {
              heard.push_back("piece " + std::string(piece.text));
              return true;
            },
            [&](const auto& progress) {
              heard.push_back("progress " + std::to_string(progress.processed));
              return true;
            },
            [&] {
              heard.push_back("start");
              Line("start 2 after 5 s in the queue");
              s.runner->running = nullptr;
              return true;
            });
      });
      UntilParked(milliseconds(5000));
      Pass(5000);
      Until([&] { return s.runner->running == nullptr; }, "the start");
    });
    s.Submit(1, {.max = 1});
    s.UntilTerminal(1);
    client.join();
    Line("first and last of 2: " + heard.front() + ", " + heard.back());
    s.requests.erase(2);
    s.Results();
  }
}

void Prefill() {
  {
    Scenario s("prefill in pieces beside decoders");
    s.Start(2, 4);
    s.At("advance 1 #0", [&] { s.Submit(2, {.prompt = 11, .max = 2}); });
    s.Submit(1, {.max = 8});
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("a pass alone and with a free session");
    s.Start(2, 4, 8);
    s.Submit(1, {.prompt = 30, .max = 1, .stream = true, .progress = true});
    s.Results();
    s.At("prefill 2 at=0 n=8", [&] { s.Submit(3, {.prompt = 30, .max = 1}); });
    s.Submit(2, {.prompt = 30, .max = 1});
    s.UntilTerminal(2);
    s.Results();
  }
  {
    Scenario s("layer groups follow the measured pass time");
    s.control->scheduling =
        gufo::ext::TextSchedulingProfile{.pass_tokens = 2048,
                                         .max_layer_groups = 8,
                                         .max_yield_decode_width = 2};
    s.control->supports_batched_advance = true;
    s.costs.prefill_token_ms = 0.5;
    s.Start(4, 512);
    s.At("advance 1 #0", [&] {
      s.Submit(2, {.prompt = 5000, .max = 1});
      s.Submit(3, {.max = 12});
      s.Submit(4, {.max = 12});
    });
    s.Submit(1, {.prompt = 2048, .max = 16});
    s.UntilTerminal(1);
    s.Results();
    // A short remainder deep in a context splits by the time it took.
    s.At("advance 5 #0", [&] { s.Submit(6, {.prompt = 2050, .max = 1}); });
    s.Submit(5, {.max = 6});
    s.UntilTerminal(5);
    s.Results();
  }
  {
    // The first prompt's short remainder runs beside a decoder and takes long.
    // The second one's is split by that time.
    Scenario s("a short pass beside a decoder counts for the next one");
    s.control->scheduling =
        gufo::ext::TextSchedulingProfile{.pass_tokens = 2048,
                                         .max_layer_groups = 8,
                                         .max_yield_decode_width = 2};
    s.control->supports_batched_advance = true;
    s.costs.prefill_token_ms = 0.5;
    s.costs.prefill_depth_ms = 0.5;
    s.Start(2, 512);
    s.At("advance 1 #0", [&] {
      s.Submit(2, {.prompt = 2050, .max = 1});
      s.Submit(3, {.prompt = 2050, .max = 1});
    });
    s.Submit(1, {.max = 40});
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("a runner without incremental prefill");
    s.control->incremental_prefill = false;
    s.Start(2, 4);
    s.At("advance 1 #0", [&] { s.Submit(2, {.prompt = 11, .max = 1}); });
    s.Submit(1, {.max = 4});
    s.UntilTerminal(1);
    s.Results();
  }
}

void Fairness() {
  {
    Scenario s("shortest prompt first");
    s.Start(5, 4);
    s.At("prefill 1 at=0 n=2", [&] {
      s.Submit(2, {.prompt = 20, .max = 1});
      s.Submit(3, {.prompt = 9, .max = 1});
      s.Submit(4, {.prompt = 9, .max = 1});
      s.Submit(5, {.prompt = 3, .max = 1});
    });
    s.Submit(1, {.max = 1});
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("a long prompt ages past shorter ones");
    s.policy.max_pending_requests_per_client = 8;
    s.Start(2, 4);
    s.At("prefill 1 at=0 n=4", [&] {
      for (TextRunnerToken label : {2, 3, 4, 5, 6, 7})
        s.Submit(label, {.prompt = 8, .max = 1});
    });
    s.Submit(1, {.prompt = 16, .max = 1});
    s.UntilTerminal(1);
    s.Results();
  }
}

void Batches() {
  const auto crowd = [](Scenario& s, const std::string& opener) {
    s.At(opener, [&s] {
      for (TextRunnerToken label : {2, 3, 4, 5})
        s.Submit(label, {.max = 2 + label % 3});
    });
    s.Submit(1, {.max = 6});
    s.UntilTerminal(1);
    s.Results();
  };
  {
    Scenario s("batches of plain decoders");
    s.control->supports_batched_advance = true;
    s.Start(5);
    MetricsDelta metrics;
    crowd(s, "prefill 1 at=0 n=2");
    metrics.Print();
  }
  {
    Scenario s("decoders one at a time");
    s.Start(5);
    crowd(s, "prefill 1 at=0 n=2");
  }
  {
    Scenario s("batches of multi-token steps");
    s.control->supports_batched_advance = true;
    s.control->multi_token_decode = true;
    s.control->batched_multi_token_decode = true;
    s.Start(5);
    MetricsDelta metrics;
    crowd(s, "prefill 1 at=0 n=2");
    Line("  sessions prepared for batches=" +
         std::to_string(s.runner->prepared.size()));
    metrics.Print();
  }
  {
    Scenario s("the end of sequence in a batch of multi-token steps");
    s.control->supports_batched_advance = true;
    s.control->multi_token_decode = true;
    s.control->batched_multi_token_decode = true;
    s.control->eos_after = 2;
    s.Start(2);
    s.At("prefill 1 at=0 n=2", [&] { s.Submit(2, {.max = 9, .eos = false}); });
    s.Submit(1, {.max = 9});
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("multi-token steps one at a time");
    s.control->multi_token_decode = true;
    s.Start(2);
    s.At("step 1 max=7", [&] {
      s.Submit(2, {.max = 5});
      s.Slots();
    });
    s.At("step 1 max=4", [&] { s.Slots(); });
    s.Submit(1, {.max = 7});
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("a stop inside a multi-token step");
    s.control->multi_token_decode = true;
    s.control->output_pieces = {"a", "b", "c", "d", "e"};
    s.Start(1);
    s.Submit(1, {.max = 9, .stream = true, .stops = {"b"}});
    s.Results();
    s.Submit(2, {.max = 9, .stream = true});
    s.Results();
  }
  {
    Scenario s("a previewed first token");
    s.control->multi_token_decode = true;
    s.control->preview_first_token = true;
    s.Start(1);
    s.Submit(1, {.max = 4, .stream = true, .logprobs = true});
    s.Results();
  }
}

void Cancellation() {
  {
    Scenario s("cancelled while queued");
    s.policy.max_pending_requests_per_client = 8;
    s.Start(1);
    s.At("prefill 1 at=0 n=2", [&] {
      s.Submit(2);
      s.Submit(3);
      s.Submit(4);
      s.Submit(5, {.deadline = milliseconds(5)});
      s.Submit(6, {.max = 1});
      s.Cancel(2);
      s.Disconnect(3);
      s.Drop(4);
    });
    s.At("advance 1 #0", [&] { s.Slots(); });
    s.Submit(1);
    s.UntilTerminal(1);
    s.Results();
    s.Invalidated();
  }
  {
    Scenario s("cancelled in prefill");
    s.Start(3, 4);
    s.At("prefill 1 at=4 n=4", [&] { s.Cancel(1); });
    s.At("prefill 2 at=4 n=4", [&] { s.Disconnect(2); });
    s.At("prefill 3 at=0 n=4", [&] {
      s.Submit(1, {.prompt = 12});
      s.Submit(2, {.prompt = 12});
    });
    s.Submit(3, {.prompt = 12, .deadline = milliseconds(18)});
    s.UntilTerminal(3);
    s.Results();
    s.Invalidated();
  }
  {
    // Each ends without a token, and its session is free for request 4.
    Scenario s("cancelled in the last pass of a prompt");
    s.control->snapshots = true;
    s.Start(2, 4);
    s.SettleCaptures();
    s.At("prefill 1 at=4 n=2", [&] { s.Cancel(1); });
    s.At("prefill 2 at=0 n=6", [&] { s.Disconnect(2); });
    s.At("prefill 3 at=0 n=6", [&] { Pass(1000); });
    s.At("prefill 1 at=0 n=4", [&] {
      s.Submit(2, {.prompt = 6});
      s.Submit(3, {.prompt = 6, .deadline = milliseconds(1000)});
      s.Submit(4, {.prompt = 6, .max = 1});
    });
    s.At("prefill 4 at=0 n=4", [&] {
      s.Slots();
      s.Phases({1, 2, 3, 4});
    });
    s.Submit(1, {.prompt = 6});
    s.UntilTerminal(1);
    s.Results();
    s.Invalidated();
  }
  {
    Scenario s("cancelled in decode");
    s.Start(2);
    s.At("advance 1 #1", [&] { s.Cancel(1); });
    s.At("advance 2 #1", [&] { s.Disconnect(2); });
    s.At("prefill 1 at=0 n=2", [&] {
      s.Submit(2, {.max = 6, .stream = true});
      s.Submit(3, {.max = 6, .deadline = milliseconds(75)});
    });
    s.Submit(1, {.max = 6, .stream = true});
    s.UntilTerminal(1);
    s.Results();
    s.Invalidated();
  }
  {
    Scenario s("cancelled past its deadline");
    s.Start(1);
    s.At("advance 1 #1", [&] {
      s.Cancel(1);
      Pass(100);
    });
    s.Submit(1, {.max = 6, .deadline = milliseconds(75)});
    s.Results();
  }
  {
    Scenario s("cancelled in a batch");
    s.control->supports_batched_advance = true;
    s.Start(4);
    s.At("batch [1 2 3]", [&] {
      s.Cancel(2);
      s.Submit(4, {.max = 2});
    });
    s.At("prefill 1 at=0 n=2", [&] {
      s.Submit(2, {.max = 5});
      s.Submit(3, {.max = 5});
    });
    s.Submit(1, {.max = 5});
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("cancelled in a batch of steps");
    s.control->supports_batched_advance = true;
    s.control->multi_token_decode = true;
    s.control->batched_multi_token_decode = true;
    s.Start(2);
    s.At("steps [1:9 2:9]", [&] { s.Cancel(1); });
    s.At("prefill 1 at=0 n=2", [&] { s.Submit(2, {.max = 9}); });
    s.Submit(1, {.max = 9});
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("cancelled inside a layered pass");
    s.control->scheduling = gufo::ext::TextSchedulingProfile{
        .pass_tokens = 16, .max_layer_groups = 4, .max_yield_decode_width = 2};
    s.Start(3, 4);
    int yields = 0;
    std::function<void()> yielded = [&] {
      if (++yields == 1)
        s.Cancel(1);
      else if (yields == 2)
        s.Cancel(2);
      else
        return;
      s.At("  yield", yielded);
    };
    s.At("  yield", yielded);
    s.At("advance 1 #0", [&] {
      s.Submit(3, {.max = 9});
      s.Submit(2, {.prompt = 40});
    });
    s.Submit(1, {.max = 9});
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("the client stops reading");
    s.Start(1);
    std::thread client;
    std::vector<std::string> heard;
    std::atomic<bool> advancing{false};
    s.At("prefill 1 at=0 n=2", [&] {
      client = std::thread([&, &request = s.requests.at(1)] {
        const auto result = request.Wait([&](const auto& piece) {
          heard.emplace_back(piece.text);
          if (heard.size() < 2)
            return true;
          Until([&] { return advancing.load(); }, "the second advance");
          return false;
        });
        std::ostringstream out;
        Scenario::Describe(out, result);
        Line("result 1:" + out.str() + " heard=" + List(heard));
      });
    });
    s.At("advance 1 #0", [&] {
      Until([&] { return s.scheduler->buffered_output_bytes() == 0; },
            "the first piece");
    });
    s.At("advance 1 #1", [&] {
      advancing = true;
      Until(
          [&] {
            return RequireFakeState(*s.runner->running.load()).cancelled();
          },
          "the callback's cancellation");
    });
    s.Submit(1, {.max = 6, .stream = true});
    s.UntilTerminal(1);
    client.join();
  }
}

void Errors() {
  {
    Scenario s("a runner that throws");
    s.Start(2);
    s.ThrowAt("prefill 1 at=0 n=2");
    s.Submit(1);
    s.Results();
    s.ThrowAt("advance 2 #1");
    s.At("prefill 2 at=0 n=2", [&] { s.Submit(3); });
    s.Submit(2);
    s.UntilTerminal(2);
    s.Results();
    s.At("advance 4 #0", [] { throw 7; });
    s.Submit(4);
    s.Results();
    s.At("advance 5 #0", [&] {
      s.Cancel(5);
      throw std::runtime_error("after a cancellation");
    });
    s.Submit(5);
    s.Results();
    s.control->throw_held_text_label = 6;
    s.Submit(6);  // fails while it completes
    s.Results();
    s.Submit(7);
    s.Results();
    s.Invalidated();
  }
  {
    Scenario s("one row of a batch throws");
    s.control->supports_batched_advance = true;
    s.Start(3);
    s.ThrowAt("advance 2 #1");
    s.At("prefill 1 at=0 n=2", [&] {
      s.Submit(2);
      s.Submit(3);
    });
    s.Submit(1);
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("a whole batch throws");
    s.control->supports_batched_advance = true;
    s.Start(3);
    s.At("batch [1 2 3]", [&] {
      s.Cancel(1);
      throw std::runtime_error("broken batch");
    });
    s.At("prefill 1 at=0 n=2", [&] {
      s.Submit(2);
      s.Submit(3);
    });
    s.Submit(1);
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("one row of a batch of steps throws");
    s.control->supports_batched_advance = true;
    s.control->multi_token_decode = true;
    s.control->batched_multi_token_decode = true;
    s.Start(3);
    s.ThrowAt("advance 2 #1");
    s.At("prefill 1 at=0 n=2", [&] {
      s.Submit(2, {.max = 5});
      s.Submit(3, {.max = 5});
    });
    s.Submit(1, {.max = 5});
    s.UntilTerminal(1);
    s.Results();
  }
  {
    // Decoding one row's token text for its logprobs fails. Only that request
    // ends with the error; the other rows' steps are published.
    Scenario s("one row of a batch of steps cannot be published");
    s.control->supports_batched_advance = true;
    s.control->multi_token_decode = true;
    s.control->batched_multi_token_decode = true;
    s.Start(3);
    s.runner->decode_throws = true;
    s.ThrowAt("decode [200]");
    s.At("prefill 1 at=0 n=2", [&] {
      s.Submit(2, {.max = 5, .logprobs = true});
      s.Submit(3, {.max = 5});
    });
    s.Submit(1, {.max = 5});
    s.UntilTerminal(1);
    s.Results();
  }
}

void DeviceLoss() {
  {
    Scenario s("the device is lost in a batch");
    s.control->supports_batched_advance = true;
    s.Start(3);
    MetricsDelta metrics;
    s.At("advance 2 #1", [&] {
      s.control->device_usable = false;
      throw std::runtime_error("hardware exception");
    });
    s.At("prefill 1 at=0 n=2", [&] {
      s.Submit(2);
      s.Submit(3);
      s.Submit(4);
      s.Submit(5);
    });
    s.Submit(1);
    s.UntilTerminal(1);
    s.Results();
    Line("  lost=" + std::to_string(s.scheduler->device_lost()));
    s.Submit(6);
    s.Slots();
    s.Invalidated();
    metrics.Print();
  }
  {
    Scenario s("the device is lost in prefill");
    s.Start(2);
    s.At("prefill 2 at=0 n=2", [&] {
      s.control->device_usable = false;
      throw std::runtime_error("hardware exception");
    });
    s.At("advance 1 #0", [&] { s.Submit(2); });
    s.Submit(1);
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("the idle scheduler probes the device");
    s.log_idle = true;
    s.policy.device_probe_interval = milliseconds(3000);
    s.policy.idle_interval = milliseconds(1000);
    s.Start(1);
    for (int tick = 0; tick < 4; ++tick) {
      UntilParked(milliseconds(1000));
      Line("a second passes");
      Pass(1000);
    }
    UntilParked(milliseconds(1000));
    s.Submit(1, {.max = 1});
    s.UntilTerminal(1);
    UntilParked(milliseconds(1000));
    s.Results();
    s.control->idle_probe_status = TextModelRunner::DeviceProbeStatus::kLost;
    for (int tick = 0; tick < 3; ++tick) {
      UntilParked(milliseconds(1000));
      Line("a second passes");
      Pass(1000);
    }
    Until([&] { return s.scheduler->device_lost(); }, "the lost device");
    s.Submit(2);
  }
  {
    Scenario s("a call that never returns");
    s.policy.stall_timeout = milliseconds(8000);
    s.costs = {.prefill_token_ms = 0, .advance_ms = 0};
    s.Start(1);
    UntilParked(milliseconds(2000));  // the monitor, before any progress
    s.At("advance 1 #0", [&] {
      s.Submit(2);
      // The first quarter still sees the calls before this one as progress.
      for (int quarter = 0; quarter < 5; ++quarter) {
        UntilParked(milliseconds(2000));
        Line("lost=" + std::to_string(s.scheduler->device_lost()));
        Pass(2000);
      }
      Until([&] { return s.scheduler->device_lost(); }, "the stall");
      Line("stalled");
      s.Submit(3);
      s.Phases({1, 2});
    });
    s.Submit(1);
    s.UntilTerminal(1);
    s.Results();
  }
}

void Output() {
  {
    Scenario s("a client that does not read");
    s.control->output_pieces = {"aa", "bb", "cc", "dd", "ee", "ff"};
    s.policy.max_buffered_output_bytes_per_request = 5;
    s.policy.max_buffered_output_bytes_total = 8;
    s.Start(2);
    s.At("prefill 1 at=0 n=2", [&] { s.Submit(2, {.stream = true}); });
    s.Submit(1, {.max = 6, .stream = true});
    s.UntilTerminal(1);
    s.UntilTerminal(2);
    Line("  buffered=" + std::to_string(s.scheduler->buffered_output_bytes()) +
         " most=" + std::to_string(s.scheduler->max_buffered_output_bytes()));
    s.Results();
  }
  {
    Scenario s("clients share the output buffer");
    s.control->output_pieces = {"aa", "bb", "cc", "dd", "ee", "ff"};
    s.policy.max_buffered_output_bytes_per_request = 6;
    s.policy.max_buffered_output_bytes_total = 8;
    s.Start(2);
    s.At("prefill 1 at=0 n=2", [&] { s.Submit(2, {.stream = true}); });
    s.Submit(1, {.stream = true});
    s.UntilTerminal(1);
    s.UntilTerminal(2);
    Line("  buffered=" + std::to_string(s.scheduler->buffered_output_bytes()));
    s.Results();
    Line("  buffered=" + std::to_string(s.scheduler->buffered_output_bytes()));
  }
  {
    Scenario s("too much output");
    s.control->output_pieces = {"aaa", "bbb", "", "ccc"};
    s.policy.max_output_bytes_per_request = 8;
    s.Start(1);
    s.Submit(1, {.max = 3, .stream = true});  // an empty piece is delivered
    s.Results();
    s.Submit(2, {.max = 4});
    s.Results();
  }
  {
    Scenario s("exactly as much output as allowed");
    s.control->output_pieces = {"aaa", "bbb", "cc"};
    s.policy.max_output_bytes_per_request = 8;
    s.Start(1);
    s.Submit(1, {.max = 3, .stream = true});
    s.Results();
    // Text held back until the end counts too.
    s.control->output_pieces = {"aaa", "bbb", "c"};
    s.control->held_text = "!";
    s.Submit(2, {.max = 3, .stream = true});
    s.Results();
  }
}

void Counters() {
  Scenario s("metrics and sessions of a plain and a failed request");
  s.Start(2, 4);
  MetricsDelta metrics;
  s.At("prefill 1 at=4 n=2", [&] { s.Slots(); });
  s.At("advance 1 #1", [&] {
    s.Slots();
    s.Submit(2, {.prompt = 5, .max = 4});
  });
  s.ThrowAt("advance 2 #1");
  s.Submit(1, {.prompt = 6, .max = 4});
  s.UntilTerminal(1);
  s.Results();
  s.Slots();
  metrics.Print();
}

void Shutdown() {
  Scenario s("shutdown with work in every phase");
  s.Start(3, 4);
  MetricsDelta metrics;
  std::thread stopper;
  s.At("prefill 1 at=0 n=2", [&] {
    s.Submit(2, {.max = 9, .stream = true});
    s.Submit(3, {.prompt = 40});
    s.Submit(4);
    s.Submit(5);
  });
  s.At("advance 2 #1", [&] {
    s.Phases({1, 2, 3, 4, 5});
    stopper = std::thread([&] { s.scheduler.reset(); });
    Until(
        [&] { return RequireFakeState(*s.runner->running.load()).cancelled(); },
        "the stop");
    Line("stopping");
  });
  s.Submit(1, {.max = 9});
  s.UntilTerminal(1);
  stopper.join();
  s.Results();
  metrics.Print();
}

void ShutdownWaiting() {
  Scenario s("shutdown with a request waiting for a shared prefix");
  s.KeepCheckpoints();
  s.released = true;
  s.Start(2, 512);
  std::thread stopper;
  s.At("prefill 1 at=0 n=512", [&] {
    s.Submit(2, {.max = 1, .tokens = SharedPrompt(1200, 20'000, 40)});
  });
  s.At("prefill 1 at=512 n=688", [&] {
    s.Phases({1, 2});
    stopper = std::thread([&] { s.scheduler.reset(); });
    Until(
        [&] { return RequireFakeState(*s.runner->running.load()).cancelled(); },
        "the stop");
  });
  s.Submit(1, {.max = 1, .tokens = SharedPrompt(1200, 10'000, 40)});
  s.UntilTerminal(1);
  stopper.join();
  s.Results();
}

/// Captures run on their own threads. A capture's `release` ends it and
/// waits until the scheduler's request can see it.
void Prefixes() {
  {
    Scenario s("the next turn continues the last one");
    s.control->snapshots = true;
    s.Start(1, 512);
    s.Submit(1, {.prompt = 6});
    s.Results();
    s.Submit(1, {.tokens = {1, 10'001, 10'002, 10'003, 10'004, 10'005, 100, 101,
                            102, 7}});
    s.Results();
    s.Submit(1, {.cache = false,
                 .tokens = {1, 10'001, 10'002, 10'003, 10'004, 10'005}});
    s.Results();
  }
  {
    Scenario s("a replayed answer continues the tokens that made it");
    s.control->snapshots = true;
    s.control->incremental_text_is_exact = true;
    s.Start(1, 512);
    s.Submit(1, {.max = 1, .tokens = {1, 10}});
    s.Results();
    // The pieces "10" and "0" spell the sampled token 100.
    s.Submit(1, {.max = 1, .tokens = {1, 10, 10, 0, 7}});
    s.Results();
  }
  const auto prompt = [](TextRunnerToken label) {
    auto tokens = SharedPrompt(1200, label * 10'000, 40);
    return tokens;
  };
  {
    Scenario s("followers wait for a shared prefix");
    s.KeepCheckpoints();
    s.Start(3, 512);
    s.SettleCaptures();
    s.At("prefill 1 at=0 n=512", [&] {
      s.Submit(2, {.max = 1, .tokens = prompt(2)});
      s.Submit(3, {.max = 1, .tokens = prompt(3)});
    });
    s.At("prefill 1 at=512 n=688", [&] {
      s.Slots();
      s.Phases({1, 2, 3});
      s.Cancel(3);
    });
    s.Submit(1, {.max = 1, .tokens = prompt(1)});
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("the request others wait for is cancelled");
    s.KeepCheckpoints();
    s.Start(3, 512);
    s.SettleCaptures();
    s.At("prefill 1 at=0 n=512", [&] {
      s.Submit(2, {.max = 1, .tokens = prompt(2)});
      s.Submit(3,
               {.max = 1, .deadline = milliseconds(600), .tokens = prompt(3)});
    });
    s.At("prefill 1 at=512 n=688", [&] {
      // Cancelling waits for the capture under way, on the scheduler thread.
      s.released = true;
      s.Cancel(1);
    });
    s.Submit(1, {.max = 1, .tokens = prompt(1)});
    s.UntilTerminal(1);
    s.Results();
  }
  {
    Scenario s("others run while a prompt is captured");
    s.KeepCheckpoints();
    s.Start(2, 4);
    s.SettleCaptures();
    s.At("prefill 1 at=0 n=2", [&] { s.Submit(2, {.max = 4}); });
    s.At("advance 2 #1", [&] { s.Submit(3, {.prompt = 6}); });
    s.Submit(1, {.max = 5});
    s.UntilTerminal(1);
    s.Results();
  }
}

/// Checkpoints live on disk only: a session runs another prompt between a
/// prompt and its repetition, and the RAM cache is off.
class DiskScenario : public Scenario {
public:
  explicit DiskScenario(const std::string& name) : Scenario(name) {
    control->snapshots = true;
    control->fixed_rows = true;
    disk = {.directory = directory_.path(),
            .capacity_bytes = 1 << 28,
            .min_checkpoint_step_tokens = 1};
    ram.enabled = false;
    disk_hold.directory = directory_.path().string();
    disk_watched = true;
  }
  ~DiskScenario() {
    disk_hold.Release();
    released = true;
    requests.clear();
    scheduler.reset();
    pool.reset();
    disk_watched = false;
  }
  static std::vector<TextRunnerToken> Long(TextRunnerToken label) {
    std::vector<TextRunnerToken> tokens(5000);
    std::iota(tokens.begin(), tokens.end(), label * 10'000);
    tokens.front() = label;
    return tokens;
  }
  /// Lets the calling thread read files ahead, however little memory is free.
  /// The figures are per thread, and the scheduler's asks for the read.
  static void ReadAhead() {
    static thread_local const gufo::mem::HostBudgetTesting budget{
        std::uint64_t{64} << 30, 0};
  }
  void Hold(DiskCall call) { disk_hold.Hold(call); }
  void UntilHeld() {
    Until([] { return disk_hold.Reached(); }, "a held disk call");
  }
  /// Waits until the write of `prompt` has ended.
  void UntilWritten(const std::vector<TextRunnerToken>& prompt) {
    // A live session makes a write that is under way no gain, so only its ID
    // finds it. IDs count up in the process: one allocated now ends them.
    const auto pending = [&](std::uint64_t id) {
      return pool->PendingPublication(prompt, nullptr, id).has_value();
    };
    const auto end =
        gufo::cache::ExecutionHistory::AllocateCheckpointId().value;
    for (std::uint64_t id = 1; id != end; ++id)
      Until([&] { return !pending(id); }, "the disk write");
  }

private:
  const ::TemporaryDirectory directory_{"gufo-scheduler-scenario"};
};

void DiskWaits() {
  {
    DiskScenario s("a prompt waits while its checkpoint is read from disk");
    s.Start(2, 512);
    s.SettleCaptures();
    s.Submit(1, {.max = 1, .tokens = s.Long(1)});
    s.Results();
    s.UntilWritten(s.Long(1));
    // Two short prompts, one after the other, take the sessions' places.
    s.Submit(2, {.max = 1});
    s.Results();
    s.Submit(3, {.max = 1});
    s.Results();
    std::shared_ptr<const std::atomic<bool>> read;
    s.At("advance 4 #0", [&] {
      s.ReadAhead();
      s.Hold(DiskCall::kRead);
      s.Submit(1, {.max = 1, .tokens = s.Long(1)});
    });
    s.At("advance 4 #1", [&] {
      s.UntilHeld();
      read = s.pool->WarmDisk(s.Long(1), nullptr, 0);
      s.Phases({1, 4});
    });
    s.At("advance 4 #3", [&] {
      disk_hold.Release();
      Until([&] { return read->load(); }, "the read");
      Line("read");
    });
    s.Submit(4, {.max = 6});
    s.UntilTerminal(4);
    s.Results();
  }
  {
    // The read ends only after each of them did.
    DiskScenario s("stopped while a checkpoint is read from disk");
    s.Start(4, 512);
    s.SettleCaptures();
    s.Submit(1, {.max = 1, .tokens = s.Long(1)});
    s.Results();
    s.UntilWritten(s.Long(1));
    for (const TextRunnerToken label : {2, 3, 8, 9}) {
      s.Submit(label, {.max = 1});
      s.Results();
    }
    s.At("advance 4 #0", [&] {
      s.ReadAhead();
      s.Hold(DiskCall::kRead);
      s.Submit(5, {.max = 1, .tokens = s.Long(1)});
      s.Submit(6, {.max = 1, .tokens = s.Long(1)});
      s.Submit(7,
               {.max = 1, .deadline = milliseconds(1000), .tokens = s.Long(1)});
    });
    s.At("advance 4 #1", [&] {
      s.UntilHeld();
      s.Phases({4, 5, 6, 7});
      s.Cancel(5);
    });
    s.At("advance 4 #2", [&] {
      s.Phases({4, 5, 6, 7});
      s.Disconnect(6);
    });
    s.At("advance 4 #3", [&] {
      s.Phases({4, 5, 6, 7});
      Pass(1000);
    });
    s.At("advance 4 #4", [&] {
      s.Phases({4, 5, 6, 7});
      disk_hold.Release();
    });
    s.Submit(4, {.max = 6});
    s.UntilTerminal(4);
    s.Results();
  }
  // Request 5 repeats a prompt whose only checkpoint is still being written.
  const auto write = [](DiskScenario& s, std::size_t capacity = 2) {
    s.Start(capacity, 512);
    s.SettleCaptures();
    s.At("advance 1 #0", [&] { s.Hold(DiskCall::kWrite); });
    s.Submit(1, {.max = 1, .tokens = s.Long(1)});
    s.Results();
    s.UntilHeld();
  };
  const auto next_turn = [](DiskScenario& s, TextRunnerToken label = 5,
                            std::optional<milliseconds> deadline = {}) {
    auto tokens = s.Long(1);
    tokens.push_back(7);
    s.Submit(label,
             {.max = 1, .deadline = deadline, .tokens = std::move(tokens)});
  };
  {
    // Nothing runs meanwhile: the cache writes only beside idle sessions.
    DiskScenario s("a prompt waits while its prefix is written to disk");
    write(s);
    next_turn(s);
    const auto epoch = capture_epoch.load();
    Until([&] { return capture_epoch > epoch + 2; }, "the scheduler's polls");
    s.Phases({5});
    disk_hold.Release();
    s.Results();
  }
  {
    // The write ends only after each of them did.
    DiskScenario s("stopped while a prefix is written to disk");
    write(s, 4);
    // Each takes its session before the next arrives, so none is queued
    // behind another.
    next_turn(s, 5);
    s.UntilSessions(1);
    next_turn(s, 6);
    s.UntilSessions(2);
    next_turn(s, 7, milliseconds(1000));
    s.UntilSessions(3);
    const auto epoch = capture_epoch.load();
    Until([&] { return capture_epoch > epoch + 2; }, "the scheduler's polls");
    s.Phases({5, 6, 7});
    s.Cancel(5);
    s.UntilTerminal(5);
    s.Phases({5, 6, 7});
    s.Disconnect(6);
    s.UntilTerminal(6);
    s.Phases({5, 6, 7});
    Pass(1000);
    s.UntilTerminal(7);
    disk_hold.Release();
    s.Results();
  }
  {
    // The write is still held when the wait ends; request 5 prefills again.
    // The cache finds the write worth waiting for too, but its session's
    // admission does not wait a second time.
    DiskScenario s("a prompt waits for a write no longer than its prefill");
    s.control->cost = gufo::cache::CostEstimate{
        .d = 0.001, .ram_bytes_per_second = 1e9, .disk_bytes_per_second = 1e9};
    write(s);
    s.At("advance 4 #1", [&] { next_turn(s); });
    s.At("advance 4 #3", [&] {
      s.Phases({4, 5});
      Pass(6000);
    });
    s.Submit(4, {.max = 6});
    s.UntilTerminal(4);
    s.Results();
  }
}

void SharedState() {
  const auto counts = [](Scenario& s) {
    const auto state = s.scheduler->SharedStateSnapshot();
    Line("  waits=" + std::to_string(state->waits) +
         " pauses=" + std::to_string(state->pauses) +
         " preemptions=" + std::to_string(state->preemptions));
  };
  {
    Scenario s("requests wait for shared state");
    s.control->max_context = 16384;
    s.control->shared_full_sessions = 2;
    s.Start(4, 512, 16384);
    s.At("prefill 1 at=0 n=2", [&] {
      s.Submit(2, {.prompt = 13000, .max = 1});
      s.Submit(3, {.prompt = 13000, .max = 1});
      s.Submit(4, {.prompt = 13000, .max = 1});
      s.Submit(5, {.prompt = 100, .max = 1});
    });
    s.Submit(1, {.max = 1});
    s.UntilTerminal(1);
    s.Results();
    counts(s);
  }
  {
    Scenario s("decoders pause for shared state, then the youngest stops");
    s.control->max_context = 20480;
    s.control->shared_full_sessions = 1;
    s.costs.advance_ms = 1;
    s.Start(2, 512);
    s.runner->quiet = true;
    s.At("prefill 1 at=0 n=2", [&] { s.Submit(2, {.max = 0}); });
    s.At("advance 1 #12000", [&] { s.Slots(); });
    s.Submit(1, {.max = 0});
    s.UntilTerminal(1);
    s.Results();
    counts(s);
  }
  {
    Scenario s("shutdown with a decoder paused for shared state");
    s.control->max_context = 20480;
    s.control->shared_full_sessions = 1;
    s.costs.advance_ms = 1;
    s.Start(2, 512);
    s.runner->quiet = true;
    std::thread stopper;
    // Request 2 is 500 tokens behind, so it still runs when 1 pauses.
    s.At("advance 1 #500", [&] { s.Submit(2, {.max = 0}); });
    s.At("advance 2 #6900", [&] {
      s.Slots();
      counts(s);
      stopper = std::thread([&] { s.scheduler.reset(); });
      Until(
          [&] {
            return RequireFakeState(*s.runner->running.load()).cancelled();
          },
          "the stop");
    });
    s.Submit(1, {.max = 0});
    s.UntilTerminal(1);
    stopper.join();
    s.Results();
  }
}

}  // namespace

int main(int argc, char** argv) {
  Lengths();
  Admission();
  Prefill();
  Fairness();
  Batches();
  Cancellation();
  Errors();
  DeviceLoss();
  Output();
  Counters();
  Shutdown();
  ShutdownWaiting();
  Prefixes();
  DiskWaits();
  SharedState();
  if (skipped_syncs == 0) {
    std::cerr << "the cache syncs in a way that this test does not replace\n";
    return 1;
  }
  return gufo::test::Finish(argc, argv,
                            "text_generation_scheduler_scenario_test",
                            GUFO_TEXT_SCHEDULER_SCENARIOS);
}
