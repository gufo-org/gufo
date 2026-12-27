# The NPU memory in a memory need

Additive, for model packages:
- `MemoryNeed::npu_bytes` (`<gufo/ext/memory_need.hpp>`): buffers of the NPU
  driver, for an engine that runs on the NPU. The kernel counts them as shared
  memory and not as GPU memory, so `gpu_bytes()` leaves them out and
  `ready_bytes()` has them. The server compares their sum with what the driver
  says it holds for the process. What it tells the other servers as
  `held_bytes` stays GPU memory only; the NPU memory has fields of its own
  (`npu_bytes`, `need_npu_bytes`), and `managed_bytes` includes the need on the
  NPU, so that an older server does not take it for GPU memory.
- `npu::Device::Counting()`, `counting()` and `counted_bytes()`
  (`<gufo/ext/experimental/npu.hpp>`): a device that only adds up what is
  allocated on it, to count a load with the code that allocates.
- `npu::kDriverBytes`: what the driver holds beside a process's buffers.

Migration: none. A package that leaves the field out announces what it did.
