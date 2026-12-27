# Expert cache interface

`cache::ExpertCache` (`src/runtime/cache/expert_cache.hpp`, also
`gufo::ext::ExpertCache` through `gufo/ext/text.hpp`) is what serving needs
from a cache of streamed mixture-of-experts weights: `Fit`, `Release`,
`Restore`, `ReleasedBytes`, `CacheBytes`, `AvailableBytes`, `FloorBytes` and
`InDeviceMemory`. `TextRunnerExpertCacheClaim::store` is now an
`ExpertCache*` instead of an `expert_stream::Store*`, so an extension can
stream experts through its own implementation and still have serving size it
with the prompt cache and ask it for memory under host pressure.

`expert_stream::Store` implements the interface. It is now `final` and gains
`CacheBytes()`, the `Stats::cache_bytes` of `GetStats()`.

`gufo/ext/experimental/state_memory.hpp` also forwards
`src/runtime/hip/address_space.hpp` (`mem::ReserveAddresses`,
`mem::FreeAddresses`), `src/runtime/hip/remap_barrier_device.hpp`
(`mem::InstallRemapBarrierDevice`, `mem::FlushTranslations`) and
`src/runtime/mem/releasable.hpp` (`mem::ReleasableMemory`). Address ranges
that pages are mapped into by hand, the device's translation flush and the
count of memory caches can give back are process-wide, so an extension's store
shares Gufo's.

Migration: none for a runner that assigns its `expert_stream::Store*` to the
claim with `gufo/ext/experimental/expert_stream.hpp` included.
`gufo/ext/text.hpp` no longer declares `expert_stream::Store`: code that named
it without that header includes it or declares the class itself. Code that
reads a `Store*` back from the claim keeps its own pointer instead.
