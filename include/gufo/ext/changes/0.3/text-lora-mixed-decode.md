# Mixed LoRA decode batches

The new member `TextLoraRegistration::mixed_decode` (`gufo/ext/text.hpp`,
`src/ext/text.hpp`) defaults to false. A provider sets it when its decode
batches accept text-only requests at different scales of this LoRA, including
stock.

The host uses it only while the LoRA is the sole registration and ignores it on
a steering vector. It groups ready requests of any scale if they have no prompt
context or their context declares itself tokenization-independent. A
request with any other context, such as image inputs, never joins a batch with
another selection.
Each state keeps its installed selection, and prefill waits, shared prefixes and
cache entries still require the exact selection.

Migration: none. The member is appended after the existing ones, so positional
and designated initialization keep compiling after rebuilding. Existing
providers keep equal-selection batching.
