# Single-file GGUF reads with a shared descriptor allowance

Additive: two fields appended to `GgufOpenOptions`
(`gufo/ext/gguf_reader.hpp`, `src/formats/gguf/cpp/gguf_reader.hpp`), both
off by default.

- `single_file` (default `false`). The reader rejects a header whose
  `split.count` declares more than one file, without resolving any sibling
  path.
- `descriptor_allowance` (default null). When set, the host-side descriptor
  budget is the smaller of the reader's own budget and `*descriptor_allowance`,
  and an accepted header debits its descriptor charge from it. A rejected
  header leaves it unchanged. Several reads can share one staging allowance
  this way.

Reader error messages for an invalid tensor rank, a truncated tensor
descriptor and a duplicate tensor name now name the tensor.

Migration: none. Code that sets `GgufOpenOptions` fields by name keeps
compiling after rebuilding; positional aggregate initialization must account
for the new fields after `allow_unsized_tensors`.
