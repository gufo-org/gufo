# Host budget: page cache in CMA pages is not pinnable

Additive: `gufo/ext/host_budget.hpp` counts the page cache that CMA pages may
hold as unavailable to pinned and GPU memory (#2096).

- `HostMemorySample` gains `cma_area`, the CMA area's size as far as it is
  known, and `file`, the page cache (`Active(file)` plus `Inactive(file)`).
  `MeminfoSample(text)` sets `cma_area` to the larger of `CmaTotal` and
  `CmaFree`; `SampleHostMemory()` raises it to the most free CMA pages the
  process has seen, since KHO scratch is CMA that `CmaTotal` leaves out.
- `CmaPageCacheBytes(sample)`: the CMA area less its free pages, at most
  `file`.

Behavior: `PinnableBytes()`, `SnapshotCeilingBytes()`, `HostAvailableBytes()`
and `MeminfoAvailableBytes()` subtract `CmaFree` plus `CmaPageCacheBytes()`
where they subtracted `CmaFree`. MemAvailable counts page cache in CMA pages,
but reclaiming it frees only CMA pages. Hosts without CMA, or whose CMA area
is all free, get the same results. `HostReserveShortfallBytes()` is unchanged.
`DescribeHostMemory()` adds `cma_area_bytes` and `cma_page_cache_bytes` when
the area is known.

Migration: none. Designated initializers of `HostMemorySample` that name
fields after `cma_free` keep compiling.
