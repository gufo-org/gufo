# Platform process memory and aligned allocation

Additive platform declarations forwarded by `gufo/ext/platform/os_info.hpp` and
`gufo/ext/platform/pages.hpp`:

- `platform::ProcessMemory` and `platform::ReadProcessMemory()`
  (`src/platform/os/os_info.hpp`): process resident memory and system
  swap/page-file usage. Fields are zero when the OS cannot report them.
- `platform::AllocateAligned(std::size_t bytes, std::size_t alignment)` and
  `platform::FreeAligned(void* pointer)` (`src/platform/os/pages.hpp`):
  allocate and free memory aligned to a caller-specified power-of-two
  boundary, returning null on failure. Intended for direct-I/O bounce buffers.

Existing platform callers and their behavior are unchanged. Extensions must
rebuild against the updated declarations.
