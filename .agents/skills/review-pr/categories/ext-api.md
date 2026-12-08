# Extension API and packaging

This covers `include/gufo/ext/`, `src/ext/`, the extension host and manager,
`extensions.lock`, the registry and packaging. The rules for the label,
change records and series are in `AGENTS.md`. This file covers how to review
against them.

## Check in the diff

- **Label and record.** A change to a promised header, its `SURFACE` closure,
  the metadata schema or a public CMake contract needs:
  - the `ext-api` label;
  - one new, uniquely named record under
    `include/gufo/ext/changes/<major>.<minor>/`;
  - no manual version bump.

  Headers reachable only through `experimental/` or `families/` need none of
  this (see `include/gufo/ext/NO_PROMISE`).
- **Series.**
  - Inside a series, changes are additive. Keep the old overload and forward
    it, marked deprecated (#963).
  - A break advances the series in `api-series.json`, fixes the in-tree users
    in the same PR, and adds a record in the new series.
  - When a contract narrows, ask whether that is a break (#1074).
- **Struct layout.** New `TextProvider` fields are appended, so designated
  initializers keep compiling. When sibling PRs both add fields, check the
  order after resolving conflicts (#966, #1047).
- **Who pays.** New work is gated on a capability the provider declares. In
  #966 only providers with `accepts_unsized_tensors` probe the file; in #1046
  `ProviderOptions` skips non-text providers. Providers that declare nothing
  keep the old fallback, so existing extensions work unchanged (#1047).
- **Hook contracts.** Document what a hook returns outside the serve cache, for
  example `prefill_prompt_end() == 0` (#1069).
- **Collisions with open PRs.** Sibling PRs can claim the same C ABI
  operation number, struct position or record name. Check open PRs that touch
  the same headers, and say which one renumbers.
- **Record quality.** The record carries the same sections as its siblings
  (what changed, additive or breaking, migration). It warns when a field lands
  between existing members, because positional initialization shifts
  silently. Records are immutable, so fix them before merge.
- **A user in the same stack.** A new API lands with or after its first user.
  State the merge order of stacked PRs, as #1039 did after #1042. A hook whose
  only user is out of tree by design is the exception. The scope gate decides
  it, and the PR must link that user.
- **No-promise headers.** Changes reachable only through `families/` or
  `experimental/` need no label or record. A comment-only edit to a promised
  header needs neither. Hooks there still go through the scope gate when an
  extension will depend on them.
- **One surface per concern.** No second decoder or reader beside an existing
  one (#1118).
- **Packaging.**
  - Enforce the pkg-config modules a manifest declares. An extension must not
    build only because another extension pulled its module in (#1074).
  - Fixture tests are host-neutral: no `/tmp`, careful CMake escapes, and the
    configured compiler (#911).

## Evidence

- Run `python3 tools/ci/check-extension-api.py --write` and commit the
  result. Check the API version it reports (#966, #1046).
- Run the focused tests: `extension_runtime_test`,
  `ext_runtime_neutral_contracts_test`, `extension_api_policy_test` and
  `extension_api_surface` (#966, #1069).
- Add a negative control: remove the new gate and show a test fails (#966,
  #1069, #1074).
- Run `check-format.py`, `check-docs.py` and
  `check-extension-isolation.py --fail-on-layer-rules`.
- For a pure move, compare disassembly or resource metadata with main (#911
  compared 2,596 kernels).
- Check the out-of-tree extensions the change touches (for example
  `lfm3-gufo-extension`) and open follow-up issues there.

## Common rejections

- A missing label or change record (#1046, #1047).
- Unresolved conflicts between PRs that touch the same structs (#966, #1047).
- An API with no user in the stack (#1039).
- Undocumented behavior for non-serve callers (#1069).
