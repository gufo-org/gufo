# Runner queue wait

ASR (`src/ext/asr.hpp`):
- `TranscriptionTimings::queue_ms`: total time a `Transcribe` call spent
  blocked behind other requests, summed over every wait in the runner,
  including waits between its own chunks. `total_ms` includes it. Negative,
  the default, means the runner does not report it. Runners may set it on
  failure and cancellation.

Embeddings (`src/ext/embeddings.hpp`):
- `EmbeddingBatch::queue_ms`: total time an `EmbedInputs` call spent blocked
  behind other requests, summed over every wait in the runner. Time spent in a
  batch shared with other requests is not a wait. Negative, the default, means
  the runner does not report it. Runners may set it with any status.

The serve modalities export the reported values as `gufo_asr_queue_seconds`
and `gufo_embedding_queue_seconds`. Existing runners compile unchanged and
report nothing.
