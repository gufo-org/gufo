# Decision benchmark inputs

What `model-bench run` sends to a decision model, the same for every model, so
results compare:

- `inputs.json`: the sentences of the text (an invented support ticket) and the
  questions. Written for this benchmark.
- `receipt.jpg`: a 1024×1024 picture of an invented receipt, drawn by a script
  for this benchmark; no photograph and no generated image.
- `examples.json`: the standard examples every decision model answers after the
  timed requests, with the answers we expect. Written for this benchmark.
- The recording is `tests/functional/fixtures/audio/clear-english-voice.wav`
  ([its terms](../../../../tests/functional/fixtures/audio/README.md)).

`inputs.json`, `examples.json` and `receipt.jpg` are under Gufo's MIT license. Changing any of
these files changes the workload: re-measure every decision model that
publishes results.

`bench.json` is the starting point for a model's own `artifacts/bench.json`; the
[benchmark guide](../../../../docs/internal/benchmarks.md#decision-models) says
how to use it.
