// How the TP communicator's exchange thread restarts a GPU that stops with
// work pending. The stop itself is a fault below Gufo that no test can
// provoke at will, so a kernel that waits for a flag stands in for the
// stopped queue, and the remap of one queue id raises it. One rank pairs with
// itself over the fake libibverbs (tests/platform/os/
// platform_rdma_fake_verbs.cpp); the test hands it each partial back as the
// peer's. Also remaps the real queues under running work.

#include <arpa/inet.h>
#include <dlfcn.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include "src/platform/os/fs.hpp"
#include "src/platform/os/gpu_queue_remap.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/rdma_abi.hpp"
#include "src/runtime/distributed/rdma_communicator.hpp"
#include "src/runtime/distributed/tp_exchange_kernels.hpp"
#include "src/runtime/distributed/tp_exchange_protocol.hpp"
#include "src/runtime/hip/expert_stream/store.hpp"

namespace {

namespace abi = gufo::platform::rdma::abi;
namespace distributed = gufo::distributed;
using std::chrono::milliseconds;

constexpr std::size_t kCount = 64;
constexpr std::size_t kBytes = kCount * sizeof(float);
constexpr std::uint32_t kQueuePair = 700;
constexpr std::uint64_t kPage = 4096;
constexpr int kStoppedQueue = 2;
constexpr auto kStopTime = milliseconds(150);
constexpr auto kWideStopTime = milliseconds(900);
constexpr auto kLate = milliseconds(500);
// Ten seconds of the 100 MHz device wall clock bound every kernel's wait.
constexpr std::uint64_t kTicks = 1'000'000'000;

bool Check(bool condition, const std::string& message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
  }
  return condition;
}

/// Answers each setup round with this rank's own message as the peer's; the
/// rank word follows magic, version and status, except in the ready message.
class EchoBootstrap final : public distributed::TpBootstrap {
public:
  bool Exchange(std::span<const std::uint8_t> local,
                std::vector<std::uint8_t>* remote,
                std::string* /*error*/) override {
    remote->assign(local.begin(), local.end());
    if (remote->size() > 16) {
      (*remote)[12] ^= 1U;
    }
    return true;
  }
  gufo::net::Socket watch() const noexcept override {
    return gufo::net::kInvalidSocket;
  }
};

struct Hooks {
  void (*set_next_qp_num)(std::uint32_t);
  void (*last_send)(int*, int*, std::uint32_t*);
  int (*complete_receive)(std::uint32_t, int, std::uint32_t, std::uint32_t);
};

bool LoadHooks(Hooks* hooks) {
  void* library = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_NOLOAD);
  if (library == nullptr) {
    return Check(false, "libibverbs.so.1 is not loaded");
  }
  hooks->set_next_qp_num = reinterpret_cast<void (*)(std::uint32_t)>(
      dlsym(library, "gufo_fake_set_next_qp_num"));
  hooks->last_send = reinterpret_cast<void (*)(int*, int*, std::uint32_t*)>(
      dlsym(library, "gufo_fake_last_send"));
  hooks->complete_receive = reinterpret_cast<int (*)(
      std::uint32_t, int, std::uint32_t, std::uint32_t)>(
      dlsym(library, "gufo_fake_complete_receive"));
  return Check(hooks->set_next_qp_num != nullptr &&
                   hooks->last_send != nullptr &&
                   hooks->complete_receive != nullptr,
               "libibverbs.so.1 is not the fake (check LD_LIBRARY_PATH)");
}

template<typename T>
T* HostPointer(const T* device) {
  hipPointerAttribute_t attribute{};
  return hipPointerGetAttributes(&attribute, device) == hipSuccess
             ? static_cast<T*>(attribute.hostPointer)
             : nullptr;
}

class Pair {
public:
  explicit Pair(const Hooks& hooks) : hooks_(hooks) {}
  ~Pair() {
    Release();
    if (stream_ != nullptr) {
      (void)hipStreamSynchronize(stream_);
      (void)hipStreamDestroy(stream_);
    }
    communicator_.reset();
    (void)hipFree(data_);
    (void)hipHostFree(gate_);
  }

  bool Open(int helps = kStoppedQueue,
            milliseconds timeout = std::chrono::seconds(8),
            std::size_t wide_bytes = kBytes) {
    helps_ = helps;
    hooks_.set_next_qp_num(kQueuePair);
    std::string error;
    communicator_ = distributed::CreateRdmaCommunicator(
        {.rank = 0,
         .rdma_device = "fake0",
         .gid_index = 1,
         .window_bytes = 64U << 10,
         .device_windows = false,
         .exchange_timeout = timeout,
         .gpu_stop = {.stop_time = kStopTime,
                      .wide_stop_time = kWideStopTime,
                      .wide_bytes = wide_bytes,
                      .remap = [this](int id) { return Remap(id); }}},
        bootstrap_, &error);
    return Check(communicator_ != nullptr, "pairing failed: " + error) &&
           Check(communicator_->BeginOperation(1, &error), error) &&
           Check(hipMalloc(&data_, kBytes) == hipSuccess &&
                     hipStreamCreate(&stream_) == hipSuccess &&
                     hipHostMalloc(&gate_, kPage, hipHostMallocCoherent) ==
                         hipSuccess,
                 "HIP setup failed");
  }

  /// Fills the partial with `value`, for exchanges of `count` rows, and
  /// forgets earlier remaps.
  bool Start(float value, std::size_t count = kCount) {
    count_ = count;
    std::vector<float> rows(kCount, value);
    {
      std::lock_guard lock(mutex_);
      remapped_.clear();
    }
    std::memset(gate_, 0, kPage);
    return Check(
        hipMemcpyWithStream(data_, rows.data(), kBytes, hipMemcpyHostToDevice,
                            stream_) == hipSuccess,
        "upload failed");
  }

  /// From here on the GPU stands still until queue `helps` is remapped.
  void Stop() {
    distributed::WaitValue(
        gate_, 1, kTicks, reinterpret_cast<std::uint32_t*>(gate_ + 8), stream_);
  }

  /// Lets the GPU go on by itself once `remaps` remaps did not help; the next
  /// stop is helped as usual.
  bool GoesOnAfter(std::size_t remaps) {
    for (int tries = 0; tries < 500; ++tries) {
      {
        std::lock_guard lock(mutex_);
        if (remapped_.size() == remaps) {
          break;
        }
      }
      std::this_thread::sleep_for(milliseconds(5));
    }
    std::this_thread::sleep_for(milliseconds(40));
    helps_ = kStoppedQueue;
    Release();
    return Check(hipStreamSynchronize(stream_) == hipSuccess, "drain failed");
  }

  /// Queues one exchange, whose peer answers `late` after this rank's send,
  /// or never when `late` is negative.
  bool Sum(milliseconds late = {}) {
    std::string error;
    distributed::TpCommunicator::QueuedPartial queued;
    if (!Check(communicator_->QueuePartial(count_ * sizeof(float), &queued,
                                           &error),
               error)) {
      return false;
    }
    distributed::StagePartial(data_, queued.send, count_, queued.arrivals,
                              queued.ready, queued.arrived, queued.value,
                              stream_);
    distributed::WaitValue(queued.arrived, queued.value, queued.wait_ticks,
                           queued.timed_out, stream_);
    distributed::AddPeerPartial(queued.peer, data_, count_, stream_);
    if (late >= milliseconds(0)) {
      peer_ = std::jthread([this, queued, late] { Answer(queued, late); });
    }
    return true;
  }

  std::unique_ptr<distributed::GpuWait> Wait() {
    return std::make_unique<distributed::GpuWait>(communicator_.get());
  }

  [[nodiscard]] distributed::TpCommunicator* communicator() const {
    return communicator_.get();
  }
  [[nodiscard]] hipStream_t stream() const { return stream_; }

  /// Waits for the stream; every row must hold `value`, and the queues
  /// remapped since Start must be `remapped`.
  bool Finish(const std::string& what, float value,
              const std::vector<int>& remapped) {
    std::vector<float> rows(count_);
    const bool read =
        hipMemcpyWithStream(rows.data(), data_, count_ * sizeof(float),
                            hipMemcpyDeviceToHost, stream_) == hipSuccess;
    if (peer_.joinable()) {
      peer_.join();
    }
    std::string error;
    bool ok = Check(read, what + ": the read failed") &&
              Check(communicator_->CheckQueued(&error), what + ": " + error);
    ok = Check(gate_[8] == 0, what + ": the GPU was not restarted") && ok;
    for (const float row : rows) {
      if (!Check(row == value, what + ": a row is " + std::to_string(row))) {
        ok = false;
        break;
      }
    }
    std::lock_guard lock(mutex_);
    std::string ids;
    for (const int id : remapped_) {
      ids += " " + std::to_string(id);
    }
    return Check(remapped_ == remapped, what + ": remapped queues" + ids) && ok;
  }

  /// The exchange must fail as it does without restarts, after every round of
  /// them. Lets the GPU go on afterwards.
  bool Fails(const std::string& cause, std::size_t remaps) {
    std::string error;
    bool failed = false;
    for (int tries = 0; tries < 500 && !failed; ++tries) {
      std::this_thread::sleep_for(milliseconds(10));
      failed = !communicator_->CheckQueued(&error);
    }
    Release();
    (void)hipStreamSynchronize(stream_);
    std::lock_guard lock(mutex_);
    return Check(failed && error.find(cause) != std::string::npos,
                 "a GPU that stays stopped: \"" + error + "\"") &&
           Check(remapped_.size() == remaps,
                 "a GPU that stays stopped: " +
                     std::to_string(remapped_.size()) + " remaps");
  }

private:
  /// Queues 0 to 3 exist.
  bool Remap(int id) {
    if (id > 3) {
      return false;
    }
    {
      std::lock_guard lock(mutex_);
      remapped_.push_back(id);
    }
    if (id == helps_) {
      Release();
    }
    return true;
  }

  void Release() {
    if (gate_ != nullptr) {
      std::atomic_ref<std::uint64_t>(*gate_).store(1,
                                                   std::memory_order_release);
    }
  }

  /// Plays the peer: once this rank has sent, its own message arrives.
  void Answer(const distributed::TpCommunicator::QueuedPartial& queued,
              milliseconds late) {
    const std::uint64_t operation = queued.value - 1;
    const std::uint32_t immediate =
        htonl(distributed::HostImmediate(operation));
    int opcode = -1, count = 0;
    std::uint32_t sent = 0;
    for (int tries = 0; tries < 100'000; ++tries) {
      hooks_.last_send(&opcode, &count, &sent);
      if (opcode == abi::kOpcodeWriteWithImmediate && sent == immediate) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    std::this_thread::sleep_for(late);
    // The header lies ahead of the partial, on the window's first page.
    const auto window = [](const float* partial) {
      return reinterpret_cast<std::uint8_t*>(
          reinterpret_cast<std::uintptr_t>(HostPointer(partial)) &
          ~(kPage - 1));
    };
    std::memcpy(window(queued.peer), window(queued.send), kPage);
    (void)hooks_.complete_receive(
        kQueuePair, abi::kCompletionReceiveWriteWithImmediate, immediate,
        static_cast<std::uint32_t>(count_ * sizeof(float)));
  }

  const Hooks& hooks_;
  EchoBootstrap bootstrap_;
  std::shared_ptr<distributed::TpCommunicator> communicator_;
  std::mutex mutex_;
  std::vector<int> remapped_;
  std::atomic<int> helps_{kStoppedQueue};
  std::size_t count_{kCount};
  float* data_{nullptr};
  std::uint64_t* gate_{nullptr};
  hipStream_t stream_{nullptr};
  std::jthread peer_;
};

/// Remaps this process's real queues while they run and checks the work.
bool RemapsRunningQueues(hipStream_t stream) {
  constexpr std::size_t kRows = 1 << 20;
  constexpr int kSteps = 4000;
  float *sum = nullptr, *one = nullptr;
  const std::vector<float> ones(kRows, 1.0F);
  if (!Check(hipMalloc(&sum, kRows * sizeof(float)) == hipSuccess &&
                 hipMalloc(&one, kRows * sizeof(float)) == hipSuccess &&
                 hipMemset(sum, 0, kRows * sizeof(float)) == hipSuccess &&
                 hipMemcpy(one, ones.data(), kRows * sizeof(float),
                           hipMemcpyHostToDevice) == hipSuccess,
             "HIP setup failed")) {
    return false;
  }
  int remapped = 0;
  for (int step = 0; step < kSteps; ++step) {
    distributed::AddPeerPartial(one, sum, kRows, stream);
    if (step % 1000 == 500) {
      for (int id = 0; id < gufo::platform::kGpuQueueIds; ++id) {
        remapped += gufo::platform::RemapGpuQueue(id) ? 1 : 0;
      }
    }
  }
  std::vector<float> rows(kRows);
  bool ok =
      Check(hipStreamSynchronize(stream) == hipSuccess, "the stream failed") &&
      Check(hipMemcpyWithStream(rows.data(), sum, kRows * sizeof(float),
                                hipMemcpyDeviceToHost, stream) == hipSuccess,
            "the read failed") &&
      Check(remapped >= 4, "no queue was remapped");
  for (const float row : rows) {
    if (!Check(row == static_cast<float>(kSteps),
               "remapping changed a running stream's result")) {
      ok = false;
      break;
    }
  }
  (void)hipFree(sum);
  (void)hipFree(one);
  return ok;
}

bool Run(const Hooks& hooks) {
  Pair pair(hooks);
  if (!pair.Open()) {
    return false;
  }
  bool ok = pair.Start(1) && pair.Sum() && pair.Finish("ordinary", 2, {});

  ok = pair.Start(2) && ok;
  pair.Stop();
  ok = pair.Sum() && ok;
  ok = pair.Finish("stopped before an exchange", 4, {0, 1, 2}) && ok;

  // The next stop starts with the queue that helped.
  ok = pair.Start(3) && pair.Sum() && ok;
  pair.Stop();
  auto wait = pair.Wait();
  ok = pair.Finish("stopped behind the last exchange", 6, {2}) && ok;

  wait.reset();

  // The peer is late while this thread waits for the stream.
  ok = pair.Start(4) && pair.Sum(kLate) && ok;
  wait = pair.Wait();
  ok = pair.Finish("late peer", 8, {}) && ok;
  wait.reset();

  // The caller has work of its own between two exchanges.
  ok = pair.Start(5) && pair.Sum() && ok;
  std::this_thread::sleep_for(kLate);
  ok = pair.Finish("late caller", 10, {}) && ok;
  return ok;
}

/// A pass with a wide exchange gets its longer time, before the exchange and
/// behind it. The next pass does not.
bool WaitsLongerInAWidePass(const Hooks& hooks) {
  Pair pair(hooks);
  if (!pair.Open(kStoppedQueue, std::chrono::seconds(8), kBytes - 1)) {
    return false;
  }
  bool ok = true;
  for (const bool behind : {false, true}) {
    ok = pair.Start(1) && ok;
    const auto start = std::chrono::steady_clock::now();
    std::unique_ptr<distributed::GpuWait> wait;
    if (behind) {
      ok = pair.Sum() && ok;
      pair.Stop();
      wait = pair.Wait();
    } else {
      pair.Stop();
      ok = pair.Sum() && ok;
    }
    ok =
        pair.Finish("wide pass", 2,
                    behind ? std::vector<int>{2} : std::vector<int>{0, 1, 2}) &&
        ok;
    ok = Check(std::chrono::steady_clock::now() - start >= kWideStopTime,
               "a wide pass was remapped early") &&
         ok;
  }
  ok = pair.Start(1, kCount / 2) && ok;
  const auto start = std::chrono::steady_clock::now();
  pair.Stop();
  ok = pair.Sum() && ok;
  ok = pair.Finish("narrow pass after a wide one", 2, {2}) && ok;
  ok = Check(std::chrono::steady_clock::now() - start < kWideStopTime,
             "a narrow pass waited as long as the wide one before it") &&
       ok;
  return ok;
}

/// Waits between passes, for work without an exchange.
bool WatchesWaitsOutsideAPass(const Hooks& hooks) {
  Pair pair(hooks);
  // The first exchange starts the thread that watches.
  if (!pair.Open() || !pair.Start(1) || !pair.Sum() ||
      !pair.Finish("before the waits", 2, {})) {
    return false;
  }
  bool ok = pair.Start(1);
  pair.Stop();
  auto wait = pair.Wait();
  ok = pair.Finish("stopped between passes", 1, {0, 1, 2}) && ok;
  wait.reset();

  // Short waits one after the other and at once: none gets the time of the
  // others.
  ok = pair.Start(1) && ok;
  for (int i = 0; i < 6; ++i) {
    const auto next = pair.Wait();
    std::this_thread::sleep_for(kStopTime / 3);
    wait = pair.Wait();
  }
  wait.reset();
  std::this_thread::sleep_for(kLate);
  ok = pair.Finish("short waits", 1, {}) && ok;

  // Another thread's short waits do not hold up the restart.
  ok = pair.Start(1) && ok;
  pair.Stop();
  wait = pair.Wait();
  std::jthread busy([&pair](const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      const auto next = pair.Wait();
      std::this_thread::sleep_for(milliseconds(10));
    }
  });
  ok = pair.Finish("stopped beside short waits", 1, {2}) && ok;
  return ok;
}

/// A rank that streams its experts waits for each layer's routes, however they
/// reach the host.
bool WatchesTheRouteWait(const Hooks& hooks) {
  namespace experts = gufo::expert_stream;
  constexpr std::uint32_t kExperts = 4;
  constexpr std::uint64_t kExpertBytes = 1024;
  Pair pair(hooks);
  if (!pair.Open() || !pair.Start(1) || !pair.Sum() ||
      !pair.Finish("before the routes", 2, {})) {
    return false;
  }
  const auto path =
      std::filesystem::temp_directory_path() /
      ("gufo-gpu-stop-" + std::to_string(gufo::platform::ProcessId()));
  std::ofstream(path, std::ios::binary)
      << std::string(kExperts * kExpertBytes, 'e');
  const auto file = gufo::platform::OpenReadFile(path);
  std::int32_t* routes = nullptr;
  hipEvent_t ready = nullptr;
  bool ok = Check(gufo::platform::FileValid(file) &&
                      hipMalloc(&routes, sizeof(*routes)) == hipSuccess &&
                      hipMemset(routes, 0, sizeof(*routes)) == hipSuccess &&
                      hipEventCreate(&ready) == hipSuccess,
                  "expert setup failed");
  if (ok) {
    experts::Layout layout;
    layout.experts = kExperts;
    layout.top_k = 1;
    layout.pieces = 1;
    layout.max_batch_tokens = 1;
    layout.layers = {{{file, 0, kExpertBytes}}};
    experts::Policy policy;
    policy.communicator = pair.communicator();
    const auto store = experts::Store::Create(layout, policy);
    ok = Check(store != nullptr, "no expert store");
    std::vector<int> remapped{0, 1, 2};
    for (const bool event : {false, true}) {
      const std::string what =
          event ? "routes behind an event" : "routes on the caller's stream";
      const void* table = nullptr;
      ok = ok && pair.Start(1);
      if (!ok) {
        break;
      }
      pair.Stop();
      ok = Check(hipEventRecord(ready, pair.stream()) == hipSuccess &&
                     store->Prepare(0, routes, 1, &table, nullptr, nullptr,
                                    event ? ready : nullptr, pair.stream()),
                 what + ": Prepare failed") &&
           pair.Finish(what, 1, remapped) && ok;
      // The next stop starts with the queue that helped.
      remapped = {kStoppedQueue};
    }
  }
  (void)hipEventDestroy(ready);
  (void)hipFree(routes);
  gufo::platform::CloseFile(file);
  std::error_code ignored;
  std::filesystem::remove(path, ignored);
  return ok;
}

/// A wide pass that goes on by itself after a round without help: the next
/// wait does not lose the wide pass's time.
bool NoticesTheNextStop(const Hooks& hooks) {
  Pair pair(hooks);
  if (!pair.Open(-1, std::chrono::seconds(8), kBytes - 1) || !pair.Start(1) ||
      !pair.Sum()) {
    return false;
  }
  pair.Stop();
  auto wait = pair.Wait();
  bool ok = pair.GoesOnAfter(4);
  wait.reset();
  ok = pair.Finish("a round without help", 2, {0, 1, 2, 3}) && ok;

  // Queue 3 was the last one remapped before the GPU went on.
  ok = pair.Start(1) && ok;
  const auto start = std::chrono::steady_clock::now();
  pair.Stop();
  wait = pair.Wait();
  ok = pair.Finish("the next stop", 1, {3, 0, 1, 2}) && ok;
  return Check(std::chrono::steady_clock::now() - start < 4 * kStopTime,
               "the next stop was noticed late") &&
         ok;
}

/// No remap helps: after five rounds of four remaps the exchange's own time
/// limit ends the pair.
bool GivesUp(const Hooks& hooks) {
  Pair pair(hooks);
  if (!pair.Open(-1, milliseconds(2500)) || !pair.Start(1)) {
    return false;
  }
  pair.Stop();
  return pair.Sum(milliseconds(-1)) &&
         pair.Fails("TP exchange timed out waiting for the GPU", 20);
}

}  // namespace

int main() {
  std::string error;
  if (!Check(gufo::platform::rdma::Available(&error),
             "libibverbs did not load: " + error)) {
    return 1;
  }
  Hooks hooks{};
  if (!LoadHooks(&hooks) || !Check(hipSetDevice(0) == hipSuccess, "no GPU")) {
    return 1;
  }
  hipStream_t stream = nullptr;
  if (!Check(hipStreamCreate(&stream) == hipSuccess, "no stream")) {
    return 1;
  }
  bool ok = RemapsRunningQueues(stream);
  ok = Run(hooks) && ok;
  ok = WaitsLongerInAWidePass(hooks) && ok;
  ok = WatchesWaitsOutsideAPass(hooks) && ok;
  ok = WatchesTheRouteWait(hooks) && ok;
  ok = NoticesTheNextStop(hooks) && ok;
  ok = GivesUp(hooks) && ok;
  (void)hipStreamDestroy(stream);
  if (ok) {
    std::puts("distributed_gpu_stop_test: ok");
  }
  return ok ? 0 : 1;
}
