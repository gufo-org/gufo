# One error bound for counted memory needs

Additive, for model packages:
- `ext::kCountedNeedErrorBytes` (`<gufo/ext/memory_need.hpp>`): the value for
  `MemoryNeed::error_bytes` of an engine that counts its need with the code that
  allocates, keeps both equal with a test, and whose measured loads lie within
  half of it.
- `MemoryNeed::error_bytes` is now how far `gpu_bytes()` may be from the GPU
  memory held at ready, no longer the largest difference measured in one setup.
  Empty still means that nothing may rely on the need.
- `hip::kTransferStreamBytes` (`<gufo/ext/component_cache_resources.hpp>`): the
  GPU memory the runtime keeps for one native transfer stream.

Migration: none. A package that sets a measured difference stays valid.
