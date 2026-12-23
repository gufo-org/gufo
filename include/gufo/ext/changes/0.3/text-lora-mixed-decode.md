# Mixed LoRA decode batches

Additive: `TextLoraRegistration::mixed_decode` (`gufo/ext/text.hpp`,
`src/ext/text.hpp`) is a new member, false by default. A provider sets it when
its decode batches accept requests at different scales of this LoRA, including
stock.

Semantics. The host uses it only while the LoRA is the sole registration, and
ignores it on a steering vector. It then groups ready requests of any scale in
one decode batch. Each state keeps its installed selection, and prefill waits,
shared prefixes and cache entries still require the exact selection.

Migration: none. The member is appended after the existing ones, so positional
and designated initialization keep compiling after rebuilding. Existing
providers keep equal-selection batching.
