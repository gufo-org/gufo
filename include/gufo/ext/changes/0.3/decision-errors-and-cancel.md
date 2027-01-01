# Decision input-too-long, cancellation errors, and in-flight cancel check

`src/ext/decision.hpp` adds two exception types and an optional cancellable
virtual method on `DecisionRunner`:
- `DecisionInputTooLongError`: thrown when the rendered prompt exceeds
  `maximum_context_tokens`. `/v1/systemone` answers 400 with
  `type="invalid_request_error"` and `code="context_length_exceeded"`, as the
  text, embedding and rerank routes do.
- `DecisionCancelledError`: thrown when a running request sees that it is
  cancelled. `/v1/systemone` records 499 `cancelled` if the client has left.
  While the client is still connected the error is a failure like any other:
  500 `decision_failed`.
- `DecisionRunner::DecideCancellable(request, is_cancelled)`: ignores
  `is_cancelled` and forwards to `Decide(request)` by default.

`gufo serve` calls `DecideCancellable` for every request when `MaxBatch()` is
1, with a check that stays valid if the runner keeps a copy. Above 1 it calls
`DecideBatch`, which gets no check: the server asks only while a request waits
in the queue. `gufo decide` calls `DecideCancellable` for every runner, whatever
its `MaxBatch()`, with an empty `std::function<bool()>`. Test
`is_cancelled && is_cancelled()`.

The change is additive. Existing runners that only override `Decide(request)`
keep their behavior. Rebuild them against the new header.
