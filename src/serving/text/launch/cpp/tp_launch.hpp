#ifndef GUFO_SERVING_TEXT_TP_LAUNCH_HPP_
#define GUFO_SERVING_TEXT_TP_LAUNCH_HPP_

// A TP=2 rank from its pairing until it serves (rank 0) or ends (rank 1).
// Built only where GUFO_HAS_TP2 is defined.
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <thread>

namespace gufo::server {

class InferenceBackend;
struct TextServeConfig;
struct TpServePair;

/// Reads the pair's token from `path` (`--tp-token-file`). Like ssh with a
/// private key, it refuses a file another user owns or with any group or
/// other permission bits, checked on the file it opened (no owner check on
/// Windows yet: `platform::OwnerOnly`), and a token outside the handshake's
/// 32 to 4096 bytes, reading no more than one byte past that. Nullopt with
/// `error` set when it refuses.
[[nodiscard]] std::optional<std::string> ReadTpTokenFile(
    const std::filesystem::path& path, std::string* error);

/// A TP rank's SIGINT or SIGTERM. Before its model loaded, either rank exits
/// at once (as a container's PID 1 it would otherwise ignore them); rank 0's
/// server then installs its own handler. Afterwards rank 1 records the first
/// signal, and `run_tp_worker` stops and flushes its store. Every signal is
/// counted: one that arrives while the store flushes abandons the flush.
void StopTpWorker(int signal) noexcept;

/// Exits the process without teardown, which could wait on an exchange the
/// peer never ends; a supervisor restarts both ranks.
[[noreturn]] void ExitTpRank(int status);

/// Pairs this rank with its peer; null after reporting why.
[[nodiscard]] std::shared_ptr<TpServePair> PairTp(
    const TextServeConfig& config);

/// Rank 0 of a pair whose peer or link is gone fails every request, so it
/// exits for a supervisor to restart both ranks. Requests that already
/// failed get a moment to deliver their errors. The watch holds the backend
/// only while it checks it; the server stops and joins it (the returned
/// thread) before it releases the backend (`ServeServices::tp_watch`).
[[nodiscard]] std::jthread WatchTpPair(std::weak_ptr<InferenceBackend> watched);

/// Rank 1: runs rank 0's model calls until rank 0 stops, the pair breaks or a
/// signal arrives, writes its disk halves and ends the process.
[[noreturn]] void RunTpWorker(InferenceBackend& backend);

}  // namespace gufo::server

#endif  // GUFO_SERVING_TEXT_TP_LAUNCH_HPP_
