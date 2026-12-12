#ifndef GUFO_MEM_REMAP_BARRIER_HPP_
#define GUFO_MEM_REMAP_BARRIER_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace gufo::mem {

/// When a remapped device address reaches its new memory.
///
/// hipMemUnmap followed by hipMemMap with another handle returns at once,
/// but the device keeps the translation it cached for an address it has
/// used: kernels, runtime copies and copy-engine copies through that address
/// go on reading and writing the OLD page, with no error. The cached
/// translation goes when the device has been idle for a moment (measured on
/// gfx1151, ROCm 10.1, Linux 7.3.3 with the MES scheduler, November 2026:
/// idle 150 us, every address new in 3,000 remaps; no idle, 15% new;
/// another thread running kernels back to back, still old after 200 ms. A
/// second unmap, an access change, hipDeviceSynchronize, or freeing and
/// reserving the address change nothing. See
/// docs/internal/state-memory-shared-pages.md).
///
/// The cause is the kernel driver: where the GPU sees all of its memory, as
/// on Strix Halo, amdgpu updates compute page tables with the CPU and,
/// before Linux commit 566ed98e48be ("drm/amdgpu: fix TLB invalidation fence
/// handling v4", 7.4-rc3), invalidates no TLB after an unmap. While another
/// process keeps the GPU busy the idle time does not drop the translations
/// either (gfx1151, Linux 7.0: 20 of 100 batches new after 400 us idle, the
/// other 80 still old after 500 ms). So Settle() has the device backend
/// flush the process's translations (SetTranslationFlush(): an allocation
/// and free through the driver, which flushes them; 100 of 100 new, quiet
/// or beside that process, with no idle time), and fails when it cannot.
///
/// An address that lost a mapping is therefore *dirty* until its old
/// translation is dropped (see Settle()), and mapping memory at a dirty
/// address needs Settle() before the device uses the address again. An
/// address keeps the stamp of the moment it lost its mapping; a Settle()
/// that began after that moment makes it clean, and a clean address can be
/// mapped and used at once, as one that was never mapped can (gfx1151, quiet
/// or beside that process: 60 of 60 batches of fresh addresses correct at
/// once, with existing or new handles).
class RemapBarrier {
public:
  /// The stamp for an address that lost its mapping; never 0. Take it after
  /// the unmap returns: a Settle() that began before may have flushed before
  /// the page tables changed.
  [[nodiscard]] static std::uint64_t Stamp() noexcept;
  /// Whether an address with this stamp (0: never mapped) can be mapped and
  /// used without a Settle().
  [[nodiscard]] static bool Clean(std::uint64_t stamp) noexcept;
  /// Memory was mapped at an address that is not clean: Settle() must run
  /// before the device uses the address.
  static void NoteRemap() noexcept;
  /// Whether a NoteRemap() still waits for its Settle().
  [[nodiscard]] static bool Pending() noexcept;
  /// Waits for the device's work and flushes the process's translations
  /// where the backend installed a flush, or else keeps the device idle for
  /// kIdleMicros: every address stamped before the call is clean after it, and
  /// every NoteRemap() before it is answered. False, with neither, when the
  /// flush failed kFlushAttempts times: the device may still reach the old
  /// pages there, so the caller lets it use none of the remapped addresses
  /// and reports the failure; a later Settle() tries again. Call it on the
  /// thread that runs the model, between its launches: nothing it launched
  /// may be relied on to be still running. Threads that submit device work
  /// on their own bracket it with Enter() and Leave(); Settle() waits for
  /// them and holds new ones back, for a bounded time. Device work this
  /// cannot see (another model's thread in the same process) is detected
  /// only when it is still running at its second wait for the device.
  [[nodiscard]] static bool Settle() noexcept;
  /// Before a batch of unmaps on the thread that will Settle(): holds other
  /// threads' device work back from now on, after a short wait for what
  /// they have in flight. An unmap waits for device work in flight, and a
  /// disk write's copies running beside a request that replaced one page
  /// per buffer stalled it for 290 ms. Holds belong to their thread and
  /// count: Release() ends one Hold() of this thread, Settle() on this
  /// thread all of them, and other threads' calls none. Without either a
  /// hold ends kHoldLimit after this thread's last Hold(). A thread that
  /// holds itself is held back only by another thread's Settle(). Neither
  /// call allocates: with kHolders threads holding, another thread's first
  /// Hold() or Settle() waits until one of their holds ends or runs out.
  static void Hold() noexcept;
  static void Release() noexcept;
  /// Ends every Hold() of this thread, as Settle() does, for a thread whose
  /// remaps another thread's Settle() answered. A thread-local read when
  /// this thread holds nothing.
  static void ReleaseAll() noexcept;
  /// Around device work a thread submits and waits for on its own (a disk
  /// write's staging copy, a restore's copies beside decoders, a page clear
  /// on the page pool's thread). Enter() waits while a Settle() runs.
  static void Enter() noexcept;
  static void Leave() noexcept;

  struct Counts {
    /// Settle() calls, those that gave up waiting for a quiet device, and
    /// the time all of them took.
    std::uint64_t settles{0};
    std::uint64_t unquiet{0};
    std::uint64_t micros{0};
    /// Settle() calls that failed because their translation flush did.
    std::uint64_t unflushed{0};
  };
  [[nodiscard]] static Counts Stats() noexcept;

  /// The device backend installs how to wait for all device work
  /// (hipDeviceSynchronize). Without one Settle() does not wait for it:
  /// HIP-free, like the rest of this library.
  static void SetDeviceDrain(void (*drain)() noexcept) noexcept;
  /// The device backend installs how to drop the translations the device
  /// cached for this process (false when it could not); Settle() runs it
  /// after waiting for the device, on its own thread, up to kFlushAttempts
  /// times, and keeps no idle time. Without one Settle() relies on the idle
  /// time alone.
  static void SetTranslationFlush(bool (*flush)() noexcept) noexcept;

  /// Idle time that drops the cached translations where no flush is
  /// installed, on a GPU no other process uses: the largest time any remap
  /// needed was under 200 us (copy engine: 2 of 30 old at 100 us, 0 of 400
  /// at 200 us).
  static constexpr int kIdleMicros = 400;
  /// The longest a Hold() or a Settle() keeps other threads waiting.
  static constexpr std::chrono::milliseconds kHoldLimit{25};
  /// Threads that hold at once, Settle()'s included.
  static constexpr std::size_t kHolders = 64;
  /// Flush attempts per Settle(), 1 ms apart: an allocation that failed may
  /// succeed once memory another thread frees has returned.
  static constexpr int kFlushAttempts = 3;
};

/// Enter()/Leave() for a scope.
class DeviceWorkScope {
public:
  DeviceWorkScope() noexcept { RemapBarrier::Enter(); }
  ~DeviceWorkScope() { RemapBarrier::Leave(); }
  DeviceWorkScope(const DeviceWorkScope&) = delete;
  DeviceWorkScope& operator=(const DeviceWorkScope&) = delete;
};

}  // namespace gufo::mem

#endif  // GUFO_MEM_REMAP_BARRIER_HPP_
