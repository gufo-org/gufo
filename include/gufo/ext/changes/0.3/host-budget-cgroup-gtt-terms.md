# Host budget under a memory cgroup budgets GTT state where it is charged

Additive: `gufo/ext/host_budget.hpp` budgets session state, which is GTT,
against the memory it is charged to (#2030).

- `HostMemorySample` gains `total` (MemTotal), `meminfo_is_cgroup_view`,
  `cgroup_limit`, `cgroup_charged`, `cgroup_reclaimable`, `gtt_total`,
  `gtt_used`, `gtt_charged` and `vram_total`. `SampleHostMemory` fills the GPU
  fields and `gtt_charged` only under a cgroup limit. Without one the sample, and every
  budget derived from it, is unchanged.
- `HostCeilingTerms` and `SnapshotCeilingTerms(sample, reserve)` name the
  host, cgroup and GTT bounds. `SnapshotCeilingBytes` is the smallest of them
  with the host reserve, and `PinnableBytes` the smallest without it. Under a
  cgroup limit that the kernel is known not to charge GTT to
  (`gtt_charged == false`), outstanding state no longer comes off the cgroup
  room. It comes off GTT headroom (`gtt_total - gtt_used`), and off the host's
  MemAvailable unless /proc/meminfo is the cgroup's own view (LXCFS). Under any
  cgroup limit, GTT headroom less the reserve and outstanding state also
  bounds the ceiling. When VRAM is the larger pool (`vram_total >= gtt_total`,
  a carve-out), session state lives there: it does not come off GTT headroom
  and the host term always applies. `HostAvailableBytes` and `PinnableBytes`
  follow the same terms without the reserve.
- `CgroupMemory` and `ReadCgroupMemory(root, membership)` return the binding
  cgroup level's figures, every limit on the path and the process cgroup's
  memory other than anonymous and file pages (`other`, under a limit only). `CgroupAvailableBytes` returns what it did before.
- `DrmClientGtt`, `DrmFdinfoGtt`, `GttChargeReading`, `kGttChargeProbeBytes`
  and `GttChargedToCgroup` measure whether this kernel charges the process's GTT
  to its cgroup.
- `ProcMeminfoIsLxcfs(mountinfo)` tells LXCFS's /proc/meminfo from the
  kernel's; `meminfo_is_cgroup_view` needs it as well as a MemTotal that
  equals a limit on the path.
- `DescribeHostCeilingTerms(sample)` itemizes the terms and the figures they
  derive from. `DescribeHostMemory` itemizes them too, followed by
  `host_ceiling_bytes`.
- `LastSnapshotCeilingSample()` returns the sample that the last
  `HostSnapshotCeilingBytes()` call measured.

Migration: none. Every new field is appended after the existing members of
its struct, so positional and designated initialization keep compiling after
rebuilding.
