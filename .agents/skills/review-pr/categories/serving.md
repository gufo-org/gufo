# Serving: HTTP API, tools, templates, streaming, metrics

This covers `src/protocol/`, `src/serving/`, `src/cli/serve`,
`src/runtime/constraint/` and `src/runtime/sampling/`, plus tool and template
parsing in `src/families/`. Most server PRs need no GPU for the code review.
The functional suites need a model.

## Check in the diff

- **Reference first.** Say what the OpenAI spec, llama-server, vLLM or
  Ollama does, and justify any difference.
  - Silent success where they return 400 is a bug. Malformed tools return
    400 `invalid_tools`; they are not dropped (#257, #821).
  - Endpoint shapes such as `/props`, `/apply-template` errors and Responses
    `namespace` echo follow the reference (#434, #669, #821).
  - Anthropic `stop_reason` follows Chat's `finish_reason` (#469).
  - Metrics use llama.cpp's accounting (#351).
- **Test what the model sees.** Templates read the original tool definition,
  so a fix to the parsed fields can be a no-op. Assert the rendered prompt,
  not only the parsed struct (#257).
- **Framing versus content.** Client data that spells a control token must
  tokenize as text (#400). Use the shared Qwen control-token constants
  (`src/families/qwen/AGENTS.md`).
- **Streaming and buffered output agree.**
  - Both must make the same framing decision, including quoted markers, code
    fences and a call glued to a fence. The parser and the grammar apply the
    same rule (#400, #1584, #1687).
  - Reasoning after a tool call still streams (#1664).
  - A foreign marker before a call must not swallow it (#393).
- **Other families unchanged.** A shared-adapter change must not change
  another model's prompt or cache reuse. Scope it to the family that needs it
  (#449, #623). Run both Qwen and DeepSeek when tool schemas change (#373,
  #1343).
- **Tool schemas.** Untyped and non-strict schemas (`additionalProperties`,
  `unevaluatedProperties`, `patternProperties`) keep native framing and their
  arguments (#373).
- **Client-controlled work is bounded.** Grammar and schema expansion
  (`$ref`, `anyOf`, `allOf`, `Conjoin`) needs a memo or work budget, not only
  a depth cap. Ask for a repro table of input size against time (#1387, #1388,
  #1439, #1663). Measure what grammar-forced bans cost decode (#1440).
- **Scheduler contracts.**
  - The policy sizes prefill passes so decoders wait no longer than
    `TARGET_DECODER_WAIT_MS` (`src/serving/text/scheduler/src/policy.rs`). A
    change that widens a pass after the policy sized it must keep that bound.
    Measure the maximum decoder gap on main and the PR (#1776).
  - A new kind of pass must not feed `PrefillRate` with times that mean
    something else (#1776).
  - A gate that bounds decoder wait from the `PrefillRate` estimate refuses
    to widen a pass beside decoders until the estimate has samples. A
    scheduler test that expects the wider pass must warm the estimate first
    or run without decoders; otherwise it passes without reaching the new
    path (#1776).
  - Grouping or batching requests needs the serial-against-concurrent greedy
    check in [SKILL.md](../SKILL.md#validation).
- **Lifecycle.**
  - Stream headers commit at admission or after a queue bound, never after
    the first token (#406).
  - Keepalives need a race check (#334).
  - Drain the request before closing a responder (#795).
  - `/health` is not 200 while loading (#610).
  - Batched decode handles deferred tokens and EOS exactly like serial decode
    (#668, #1369).
- **Wire details.**
  - Integer JSON numbers keep their spelling, since `1e+05` in a replayed call
    breaks cache reuse (#614).
  - Logprob metadata is not charged to `--max-output-bytes` (#814).
  - An observable status change needs `!` in the title (#1380, #1388).

## Evidence

- **Reproduce on main**, then show the new test passing on the PR and failing
  with the fix reverted (#1664, #1687).
- **Unit level.** Cover parsing, validation and HTTP shapes in the
  component's C++ or Rust tests. Add a functional case only when a real model
  shows the behavior (`tests/functional/AGENTS.md`). Add an HTTP regression
  that compares the recorded body with the de-chunked client body (#458).
- **Functional suites.** Devlab runs the suites its plan selects. Run
  locally only the ones below that the plan leaves out and the diff reaches,
  on Flash-Next and Qwen 27B in AR and speculative modes, and confirm drafts
  ran.
  - Tools: `tools`, `tool-edges`, `tool-history`, `tool-reasoning`,
    `tool-streaming`, `tool-native-schemas`, `tool-untyped`,
    `tool-choice-cache`.
  - Structured output: `structured` and `structured-limits`.
  - Streaming and TTFT: `stream-start`, `metrics`, `responses`. Alternate
    main/PR with raw client TTFT, and never call noise a pass (#406).
  - The case must record that its failure condition was actually exercised
    (#393).
- **Agent loops.** Replay with `tests/functional/pi_agent.py` (cases `edit`
  and `literal-protocol`), keep the sessions and read the tool results (#257,
  #400). It needs the `pi` agent installed; otherwise list it under "Not
  run".
- **Generation parser changes** (`src/serving/text/generation_parse`, which
  parses model output into reasoning and tool calls): split fuzzing (every
  two-piece split and byte by byte, base against PR) and
  `generation_parse_test --exhaustive` (#1380, #1584). Request parsers
  (`src/protocol/*_request`) need differential and hostile-body tests instead;
  see formats.md.

## Common rejections

- A fix that passes its test while the rendered prompt stays wrong (#257).
- Normalization or defaults in shared code that change other models' cache
  reuse (#449, #623).
- A TTFT regression traded for another fix (#334 versus #406).
- Concurrency tests that never park the follower (#382).
- Unbounded expansion reachable from a client schema (#1388, #1439).
