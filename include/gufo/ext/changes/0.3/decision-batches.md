# Batches of a decision runner

`DecisionRunner::MaxBatch()` and `DecisionRunner::DecideBatch()`
(`src/ext/decision.hpp`) let a model answer several requests in one call. The
server passes `DecideBatch` the requests that wait when the runner is free, at
most `MaxBatch()` of them and oldest first. The runner reports each answer, or
the exception `Decide` would throw, through `BatchAnswer` as soon as it is
done, and returns how many requests it took, at least one. It answers exactly
those, oldest first where it can, on the calling thread and before it returns;
the server offers the others again. An exception from `DecideBatch` itself fails every
request without an answer. No request waits for company.

The server reads `MaxBatch()` once, when it starts. Above 1 it calls
`DecideBatch` for a lone request too; `gufo decide` always calls `Decide`.

The change is additive. `MaxBatch()` is 1 by default: the server then calls
`Decide` for one request at a time, as before. Rebuild runners against the new
header.
