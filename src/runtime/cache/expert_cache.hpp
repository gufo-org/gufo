#pragma once

#include <cstdint>

namespace gufo::cache {

/// A streamed model's cache of mixture-of-experts weights, as serving sizes it
/// beside the prompt cache: granted memory once at startup (Fit), asked for
/// some back while the host is short of it (Release), and allowed to regrow
/// afterwards (Restore). `expert_stream::Store` implements it; an extension
/// that streams experts its own way implements it itself.
///
/// Serving calls Fit once, while the runner's pool is built, and Release and
/// Restore from the idle scheduler, when no evaluation runs. FloorBytes and
/// InDeviceMemory are also called from request threads, beside evaluations.
class ExpertCache {
public:
  virtual ~ExpertCache() = default;

  /// Sizes the cache, and the buffers it allocates beside it, to at most
  /// `grant_bytes` and fills it. False when that failed; the runner still
  /// serves, with what the cache holds, unless the GPU was lost.
  virtual bool Fit(std::uint64_t grant_bytes) = 0;

  /// Frees at least `bytes`, or everything it can, and holds the cache at
  /// what is left until Restore. Returns the bytes freed; the cache is held
  /// even when that is 0.
  virtual std::uint64_t Release(std::uint64_t bytes) = 0;
  /// Lets the cache grow back to its grant. Returns the bytes its limit rose
  /// by: 0 when Release held nothing back.
  virtual std::uint64_t Restore() = 0;
  /// Bytes Release freed since Fit or the last Restore.
  [[nodiscard]] virtual std::uint64_t ReleasedBytes() const = 0;

  /// Bytes the cache holds now: a grant is these plus what it may grow into.
  [[nodiscard]] virtual std::uint64_t CacheBytes() const = 0;
  /// Memory the cache may grow into now: the free dedicated memory when
  /// InDeviceMemory, else the host memory available
  /// (ext::HostAvailableBytes). `pinned_bytes` is host memory the caller
  /// pinned for the GPU: it counts against what the GPU may use where that is
  /// less than the host has (Windows).
  [[nodiscard]] virtual std::uint64_t AvailableBytes(
      std::uint64_t pinned_bytes) const = 0;
  /// Free memory below which the cache stops growing. While experts stream,
  /// serving measures host pressure against it instead of the host reserve.
  [[nodiscard]] virtual std::uint64_t FloorBytes() const = 0;
  /// Whether the cache lives in device memory the host does not share. Host
  /// memory pressure then does not concern it.
  [[nodiscard]] virtual bool InDeviceMemory() const = 0;
};

}  // namespace gufo::cache
