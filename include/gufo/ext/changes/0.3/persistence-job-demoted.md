# Persistence jobs can be marked as demotions

`cache::PersistenceJob` takes an optional trailing `demoted` argument, `false`
by default. It marks a checkpoint queued because RAM evicted it, which skipped
the disk spacing check. `cache::PersistenceQueue` never lets such a job, or a
learned one, replace a queued prompt checkpoint. Existing calls need no change.
