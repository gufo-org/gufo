# Persistence jobs can be marked as demotions

`cache::PersistenceJob` takes an optional trailing `demoted` argument, `false`
by default. It marks a checkpoint queued because RAM evicted it, which skipped
the disk spacing check.

`cache::PersistenceQueue` no longer coalesces a queued prompt checkpoint into a
deeper demoted or learned job. In a full queue, a demoted job that extends a
queued prompt checkpoint is refused. Any other prompt or learned job, demoted or
not, may still displace the oldest waiting job there, as before.

Migration: none. Existing calls need no change.
