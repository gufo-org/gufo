# Runners with their own GPU runtime or drafter

Additive, for runners whose model package brings what the host otherwise
decides:
- `cache::Adapter::DeviceArch()` (`src/runtime/cache/adapter.hpp`): the GPU
  architecture its state was computed on, for a runner that drives the GPU
  through a runtime other than HIP. The prompt cache then keys checkpoints by it
  and makes no HIP call. The default, `std::nullopt`, keeps asking HIP.
- `TextRunnerDescriptor::draft_limit` (`src/ext/text.hpp`): the most tokens a
  step drafts, from a runner that chooses its drafter itself. The load log
  reports it. Unset keeps the speculative options as the source.

Migration: none.
