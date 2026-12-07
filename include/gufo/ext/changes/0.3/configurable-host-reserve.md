# Configurable host reserve

Additive: the host reserve that `gufo/ext/host_budget.hpp` budgets against is
now a process setting, `--cache-ram-reserve-bytes`. `kHostSnapshotHeadroomBytes`
stays the 4 GiB default.

- `SnapshotCeilingBytes`, `HostReserveShortfallBytes` and
  `DescribeHostMemory` use the configured reserve.
- `SnapshotBudgetBytes` (and `HostSnapshotBudgetBytes`) returns
  `SnapshotCeilingBytes` while a reserve is configured, instead of half of
  `PinnableBytes`. Runners that size their automatic RAM-cache claim from it
  receive the larger figure.

Migration: none.
