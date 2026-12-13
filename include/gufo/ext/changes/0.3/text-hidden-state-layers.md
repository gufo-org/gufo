# Text hidden-state layer selection

Additive: text hidden-state encoding (`src/ext/text.hpp`) can return chosen
decoder layers instead of only the last one.

- `TextHiddenStateEncoding::layer_count`: the decoder layers a request may
  select, numbered from zero at the input. Zero, the default, means the
  runner returns only the last layer and rejects any selection.
- `TextHiddenStateRequest::layers`: the layers to return, strictly ascending,
  each below `layer_count`. Empty, the default, keeps the previous behavior
  and layout. Any other list returns `TextHiddenStateStatus::kInvalidInput`
  with nothing executed.
- `TextHiddenStates::layers` echoes the selection. When it is not empty,
  `values` holds `rows * layers.size() * width` FP32 scalars ordered
  `[token][layer][width]`; block `j` of a row is the residual stream after
  decoder layer `layers[j]`, without normalization. Selecting only the last
  layer returns the same values as an empty selection.

The Qwen text runner reports its decoder block count and implements the
selection on its private executor.

Migration: none. Every new field is appended after the existing members of
its struct, so positional and designated initialization keep compiling after
rebuilding. A runner that overrides `EncodeHiddenStates` and reports
`layer_count` zero should reject a non-empty `layers`.
