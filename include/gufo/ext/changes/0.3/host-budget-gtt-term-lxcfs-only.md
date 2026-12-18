# Host budget: free GTT bounds host memory only under an LXCFS view

Behavior: under a cgroup memory limit, `SnapshotCeilingTerms(sample, reserve)`
sets the GTT term only when `sample.meminfo_is_cgroup_view` is true, that is
when /proc/meminfo is the cgroup's own view (LXCFS) and the host term cannot
see the memory the host gave others (#2159). Where /proc/meminfo is the
host's, as in a systemd scope or a Kubernetes pod, `gtt` stays unbounded and
the host and cgroup terms decide. The budgets these terms bound are host
memory (pinned pages, a streamed model's expert cache), which the GTT figures
do not count.

`SnapshotCeilingBytes()`, `PinnableBytes()`, `HostAvailableBytes()`,
`HostSnapshotCeilingBytes()` and `HostSnapshotBudgetBytes()` follow. Hosts
without a cgroup limit, and LXCFS containers, get the same results.
`DescribeHostCeilingTerms()` omits `gtt_term_bytes` when the term does not
apply.

Migration: none.
