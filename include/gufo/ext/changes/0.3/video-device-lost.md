# Lost device of a video runner

- `VideoRunner::DeviceLost()` (`src/ext/video.hpp`, default false) reports that
  a failed generation left the device unusable. The server then shuts down with
  status 75, as it does for `ImageRunner::DeviceLost()`. It may be called from
  any thread, also while a generation runs.

Runners without it behave as before. Rebuild them against the new header.
