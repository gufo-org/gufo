# The peak of a request in a memory need

Additive, for model packages:
- `MemoryNeed::later_bytes` (`<gufo/ext/memory_need.hpp>`): for a model that
  loads on demand, the peak of a default request beside the ready part. 0, the
  default, means that a request takes no more than its buffers.
- `MemoryNeed::peak_bytes()`: `gpu_bytes()` with that peak.
- `hip::LoadCount` (`<gufo/ext/experimental/buffer_sink.hpp>`): counting sinks
  for weights, buffers and state, for a loader that adds up its load.

Migration: none. A package that leaves the field out announces what it did.
