# TP=2 runner hooks

Additive: hooks a tensor-parallel peer (TP=2) uses to replay rank 0's work on
the same model, in `src/ext/text.hpp`. Every hook has a default, so runners
without tensor parallelism need no change.

- `TextModelRunner::EncodePromptContext` / `DecodePromptContext` serialize a
  prompt context `PreparePrompt` made, so the peer configures its states as
  rank 0 does. The defaults throw `std::invalid_argument`.
- `TextModelRunner::PlanDecodeStep` / `DecodeStepPlanned` and
  `PlanDecodeBatch` / `DecodeBatchPlanned` expose and apply the draft count a
  multi-token step uses, so both ranks run the same cycle width. The defaults
  plan nothing and decode as `DecodeStep` / `DecodeBatch` do; TP2 runs an
  unplanned step one token at a time. A runner TP2 wraps keeps its pass
  shapes to the call's inputs, and `PrepareBatchExecution` and `Idle`, which
  the peer does not mirror, from changing later results (see
  `BeginTpOperation`).
- `TextRunnerDecode::drafts` forces one batch member's draft count.
- `TextModelRunner::BeginTpOperation` / `EndTpOperation` bind one model call's
  collective scope to its channel-wide instruction index. The defaults succeed.
- `ChatRequest::response_format_json` and `response_format_responses` keep the
  response format as the request carried it, so the peer can rebuild the same
  constraint.
- `ComponentCacheResources::disk_opened`, `disk_published` and `disk_removed`
  (`src/runtime/cache/component_resources.hpp`) observe the disk tier: once
  after startup discovery, when a checkpoint is durable (before its sources
  are released), and when a disk file is unlinked. The TP=2 executor uses them
  to mirror rank 0's disk tier on rank 1. Unset, they cost nothing.

Migration: none.
