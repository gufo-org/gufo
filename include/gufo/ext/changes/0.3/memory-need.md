# Announced memory need

Additive, for model packages:
- `<gufo/ext/memory_need.hpp>`: `ext::AnnounceNeed(const MemoryNeed&)` reports
  the GPU memory a load will hold once it is ready, before it allocates
  anything. The host logs it beside the memory held at ready and tells it to the
  user's other servers. It is information only. `ext::AnnouncedNeed()` returns
  what the model of this process announced.
- `MemoryNeed::managed_bytes`: the part of `weight_bytes` that goes to managed
  memory, which the kernel does not count for the process. The host corrects it
  once the model is loaded.
- `MemoryNeed::error_bytes`: the largest difference between `gpu_bytes()` and
  the GPU memory held at ready that was measured for the model in this setup. Leave
  it empty for a setup that was not measured.

Migration: none. A model that announces nothing loads as before, and the size of
its weight files stands in for its need.
