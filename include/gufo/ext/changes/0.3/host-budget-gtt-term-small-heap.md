# Host budget: free GTT does not bound host-memory caches on a small heap

Behavior: under a cgroup memory limit, `SnapshotCeilingTerms(sample, reserve)`
leaves the GTT term unbounded when /proc/meminfo is the host's
(`meminfo_is_cgroup_view` false), `sample.total` is known, and the device heap,
the larger of `gtt_total` and `vram_total`, does not cover host memory
(`mem::HeapCoversHost`) (#2159). There the caches are pinned or managed host
memory, which the GTT figures do not count, and the host term sees the host.
Where the heap covers host memory, the caches are device pages that GTT counts,
and the term is unchanged; so it is under an LXCFS view.

`SnapshotCeilingBytes()`, `PinnableBytes()`, `HostAvailableBytes()`,
`HostSnapshotCeilingBytes()` and `HostSnapshotBudgetBytes()` follow. Hosts
without a cgroup limit get the same results. `DescribeHostCeilingTerms()` omits
`gtt_term_bytes` when the term does not apply.


`mem::BackgroundFloorBytes()` and `mem::HeapCoversHost()`
(`src/runtime/mem/ledger.hpp`) are now defined inline in the header, with the
same signatures and results, so the extension runtime can use them without
linking the ledger.

Migration: none.
