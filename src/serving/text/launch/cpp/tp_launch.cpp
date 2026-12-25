#include "src/serving/text/launch/cpp/tp_launch.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#endif
#include <iostream>
#include <mutex>
#include <stop_token>
#include <system_error>
#include <utility>

#include "src/platform/os/fs.hpp"
#include "src/platform/os/mapped_file.hpp"
#include "src/platform/os/shutdown_signal.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/server_process.hpp"
#include "src/serving/text/inference_backend.hpp"
#include "src/serving/text/launch/cpp/text_serve_launch.hpp"
#include "src/serving/text/tp_serve.hpp"

namespace gufo::server {
namespace {

// What StopTpWorker recorded, read by RunTpWorker.
std::atomic<bool> tp_worker_serving{false};
std::atomic<int> tp_worker_signal{0};
std::atomic<int> tp_worker_signal_count{0};
static_assert(std::atomic<bool>::is_always_lock_free &&
              std::atomic<int>::is_always_lock_free);

/// `--tp-transport` as given; unset without it, for rank 0 to choose while
/// the ranks pair (DecideTpTransport): rdma when they select an RDMA device
/// pair, named or by cable, so control frames avoid the TCP link's stalls.
std::optional<TpTransport> TpTransportRequested(const TextServeConfig& config) {
  if (config.tp_transport.empty())
    return std::nullopt;
  return config.tp_transport == "rdma" ? TpTransport::kRdma : TpTransport::kTcp;
}

}  // namespace

void StopTpWorker(int signal) noexcept {
  if (!tp_worker_serving.load(std::memory_order_acquire))
    std::_Exit(0);
  int none = 0;
  (void)tp_worker_signal.compare_exchange_strong(none, signal,
                                                 std::memory_order_acq_rel);
  tp_worker_signal_count.fetch_add(1, std::memory_order_acq_rel);
}

void ExitTpRank(int status) {
  std::cerr.flush();
  std::fflush(nullptr);
  std::_Exit(status);
}

std::optional<std::string> ReadTpTokenFile(const std::filesystem::path& path,
                                           std::string* error) {
  // The handshake's bounds (GUFO_TP_MIN/MAX_TOKEN_BYTES in tp_wire.h).
  constexpr std::size_t kMinBytes = 32;
  constexpr std::size_t kMaxBytes = 4096;
  const auto name = "--tp-token-file '" + path.string() + "'";
  // A FIFO would block the open below; the opened file is checked again.
  std::error_code status_error;
  if (!std::filesystem::is_regular_file(path, status_error)) {
    *error = "cannot read " + name;
    return std::nullopt;
  }
  const auto file = platform::OpenReadFile(path);
  if (!platform::FileValid(file)) {
    *error = "cannot read " + name;
    return std::nullopt;
  }
  struct Close {
    platform::PlatformFile file;
    ~Close() { platform::CloseFile(file); }
  } close{file};
  // The token is the pair's only secret: the file this rank opened must be
  // its user's and carry no group or other permission bits.
  platform::FileInfo info{};
  std::error_code stat_error;
  if (!platform::Stat(file, &info, stat_error) || !info.regular) {
    *error = "cannot read " + name;
    return std::nullopt;
  }
  if (!platform::OwnerOnly(info, 0077)) {
    *error =
        name + " must belong to this user and be private to it (chmod 600)";
    return std::nullopt;
  }
  // One byte past the longest token, so a longer file is refused without
  // reading all of it.
  std::string token(kMaxBytes + 1, '\0');
  std::size_t read = 0;
  while (read < token.size()) {
    const auto got = platform::ReadFileAt(file, token.data() + read,
                                          token.size() - read, read);
    if (got == 0)
      break;
    read += got;
  }
  token.resize(read);
  if (token.size() < kMinBytes || token.size() > kMaxBytes) {
    *error = name + " must hold 32 to 4096 bytes";
    return std::nullopt;
  }
  return token;
}

std::shared_ptr<TpServePair> PairTp(const TextServeConfig& config) {
#if defined(ENGINE_ENABLE_HIP)
  if (config.tp_transport == "ipc") {
    if (const hipError_t err = hipSetDevice(static_cast<int>(config.tp_rank));
        err != hipSuccess) {
      std::cerr << "Error: hipSetDevice(" << config.tp_rank
                << ") failed: " << hipGetErrorString(err) << "\n";
      return nullptr;
    }
  }
#endif
  TpServeOptions options{
      .world_size = config.tp_world_size,
      .rank = config.tp_rank,
      .bind = config.tp_bind,
      .peer = config.tp_peer,
      .transport = TpTransportRequested(config),
      .ipc_tensors = config.tp_transport == "ipc",
      .rdma_device = config.tp_rdma_device,
      .rdma_port = static_cast<std::uint8_t>(config.tp_rdma_port),
      .gid_index = config.tp_gid_index,
  };
  std::string token_error;
  auto token = ReadTpTokenFile(config.tp_token_file, &token_error);
  if (!token) {
    std::cerr << "Error: " << token_error << "\n";
    return nullptr;
  }
  options.token = std::move(*token);
  // Rank 1's disk tier: a previous rank 1 may still be finishing its writes
  // there. Wait for it before pairing, so this one never loads its model
  // beside one still holding the same host's memory.
  std::shared_ptr<const cache::TpPeerStoreLock> peer_store_lock;
  if (config.tp_rank == 1 && !config.cache_disk_directory.empty() &&
      config.cache_disk_bytes > 0) {
    try {
      peer_store_lock = cache::TpPeerStoreLock::Acquire(
          config.cache_disk_directory, kTpPeerStoreLockWait);
    } catch (const std::exception& exception) {
      std::cerr << "Error: " << exception.what() << "\n";
      return nullptr;
    }
  }
  std::string error;
  auto pair = PairTpRanks(options, &error);
  if (pair != nullptr)
    pair->peer_store_lock = std::move(peer_store_lock);
  if (pair == nullptr) {
    std::cerr << "Error pairing TP rank " << config.tp_rank << ": " << error
              << "\n";
    return nullptr;
  }
  // The ranks pair before each loads its model. A peer that exits during the
  // load restarts into a new pairing this rank would join only after its own
  // load failed at the handshake; exit now so the supervisor restarts this
  // rank into the peer's next pairing.
  pair->control->WatchPeerUntilHandshake([](const std::string& reason) {
    Logger::Error("tp",
                  "event=tp_peer_lost phase=load action=exit reason=" + reason);
    ExitTpRank(1);
  });
  return pair;
}

std::jthread WatchTpPair(std::weak_ptr<InferenceBackend> watched) {
  return std::jthread([watched = std::move(watched)](std::stop_token stop) {
    std::mutex mutex;
    std::condition_variable_any wake;
    const auto wait = [&](std::chrono::milliseconds period) {
      std::unique_lock<std::mutex> lock(mutex);
      return !wake.wait_for(lock, stop, period, [] { return false; }) &&
             !stop.stop_requested();
    };
    while (wait(std::chrono::milliseconds(200))) {
      std::string failure;
      if (const auto backend = watched.lock())
        failure = backend->tp_failure();
      else
        return;
      if (failure.empty())
        continue;
      // Rank 1 leaves when this rank stops: the server's graceful shutdown
      // (draining its disk writes) finishes on its own.
      const auto stopping = [&] {
        if (!ShutdownRequested())
          return false;
        Logger::Info("tp",
                     "event=tp_pair_lost action=none phase=shutdown "
                     "reason=" +
                         failure);
        return true;
      };
      if (stopping())
        return;
      Logger::Error("tp", "event=tp_pair_lost action=exit reason=" + failure);
      if (!wait(std::chrono::seconds(1)) || stopping())
        return;
      ExitTpRank(1);
    }
  });
}
void RunTpWorker(InferenceBackend& backend) {
  // A signal from here on stops the worker loop (from this thread, not
  // the handler) so the store below is flushed.
  tp_worker_serving.store(true, std::memory_order_release);
  std::jthread signal_watcher([&backend](std::stop_token stop) {
    while (!stop.stop_requested()) {
      if (tp_worker_signal.load(std::memory_order_acquire) != 0) {
        backend.stop_tp_worker();
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  });
  std::string worker_error;
  const bool goodbye = backend.run_tp_worker(&worker_error);
  signal_watcher.request_stop();
  signal_watcher.join();
  const int signal = tp_worker_signal.load(std::memory_order_acquire);
  // Rank 0 stopped, the pair broke, or a signal stopped this rank. Rank
  // 0's disk entries may refer to halves still being written; the writes
  // touch only local files, so they cannot hang on the peer.
  // A clean stop (rank 0's goodbye or a signal) exits 0, so a supervisor
  // that restarts on failure does not; a lost peer exits 1.
  const bool clean = goodbye || signal != 0;
  if (goodbye)
    Logger::Info("tp", "event=tp_worker_stopped reason=goodbye");
  else if (signal != 0)
    Logger::Info("tp",
                 "event=tp_worker_stopped signal=" + std::to_string(signal));
  else
    Logger::Error("tp", "event=tp_worker_stopped reason=" + worker_error);
  {
    // A signal during the flush (a second one after a signal, or one
    // after the goodbye) means stop now: the halves not yet written miss
    // after the restart. Only the signal that stopped the worker, the
    // first one counted, is not one: another that arrived since counts.
    const int seen = signal != 0 ? 1 : 0;
    std::jthread abandon([seen](std::stop_token stop) {
      while (!stop.stop_requested()) {
        if (tp_worker_signal_count.load(std::memory_order_acquire) > seen) {
          Logger::Warn("tp",
                       "event=tp_peer_store_flush_abandoned "
                       "reason=signal");
          ExitTpRank(1);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    });
    if (!backend.finish_tp_store(goodbye))
      Logger::Warn("tp", "event=tp_peer_store_flush_incomplete");
  }
  ExitTpRank(clean ? 0 : 1);
}

}  // namespace gufo::server
