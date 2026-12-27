# Batches of a decision runner

`DecisionRunner::MaxBatch()` and `DecisionRunner::DecideBatch()`
(`src/ext/decision.hpp`) let a model answer several requests in one call. The
host passes `DecideBatch` the requests that wait when the runner is free, at
most `MaxBatch()` of them and oldest first. The runner reports each answer, or
the exception `Decide` would throw, through `BatchAnswer` as soon as it is
done, and returns how many requests it took; the host offers the others
again. No request waits for company.

The change is additive. `MaxBatch()` is 1 by default: the host then calls
`Decide` for one request at a time, as before.
