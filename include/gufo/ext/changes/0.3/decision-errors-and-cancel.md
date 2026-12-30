# Decision input-too-long, cancellation errors, and in-flight cancel check

`src/ext/decision.hpp` adds two exception types and an optional cancellable
virtual hook on `DecisionRunner`:
- `DecisionInputTooLongError`: thrown when a rendered decision prompt exceeds
  `maximum_context_tokens`. The HTTP router maps it to status `422` with
  `type="invalid_request_error"` and `code="input_too_long"`.
- `DecisionCancelledError`: thrown when an in-flight decision request observes
  cancellation. The HTTP router maps it to status `499` (`code="cancelled"`).
- `DecisionRunner::DecideCancellable(request, is_cancelled)`: default-implemented
  virtual method that ignores `is_cancelled` and forwards to `Decide(request)`.
  When `MaxBatch() == 1`, the serving host passes the request's retained
  cancellation callback (which may be an empty `std::function<bool()>`) to this
  method; `DecideBatch()` continues to check cancellation at queue admission
  only.

Existing runners that only override `Decide(request)` keep compiling cleanly
without `-Woverloaded-virtual` warnings after rebuilding.
