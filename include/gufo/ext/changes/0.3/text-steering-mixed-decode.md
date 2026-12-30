# Mixed steering decode batches

The host now honors `TextLoraRegistration::mixed_decode` (`gufo/ext/text.hpp`,
`src/ext/text.hpp`) on steering vectors as well as LoRA adapters when the
steering vector is the sole registration.

As with LoRA, ready text-only requests at different scales of that steering
vector, including stock at scale zero, share a decode group when the provider
sets `mixed_decode = true`. Requests with non-tokenization-independent prompt
contexts (such as image inputs) stay isolated by exact selection. Cache
identity, snapshots, prefill waits and shared prefixes still require the exact
selection.

Migration: none. Existing providers leave `mixed_decode` false on steering
registrations and keep equal-selection batching.
