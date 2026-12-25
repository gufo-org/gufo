# How the platform's driver treats the device

Additive (`src/platform/os/pages.hpp`): questions a runner or scheduler can
ask instead of naming an operating system.

- `platform::DeviceStreamsJoinFast()`: whether one hardware queue waiting for
  another costs next to nothing. Where it is false, each fork and join adds 50
  to 150 microseconds, so a small kernel is faster on the main stream than
  beside it.
- `platform::DeviceSleepsDeeply()`: whether a device without work for a few
  hundred milliseconds falls into a sleep that takes about half a second to
  leave. Where it is true, the text scheduler probes an idle device often enough
  to keep it awake for a while after its last work, and
  `ext::DeviceProbe::Poll()` submits its next copy with every answer.
- `platform::NewDevicePagesAreZero()`: whether memory from `hipMemCreate` is
  zero. Where it is not, it can hold the bytes of memory the process freed, and
  its owner clears it before a kernel may read it.

Under Linux streams join fast, the device does not sleep deeply and new pages are
zero; under Windows it is the other way round.

Migration: none. An extension that runs work on a side stream may ask the first
one before it forks.
