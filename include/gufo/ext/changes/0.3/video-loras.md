# LoRAs of a video runner

- `VideoRequest::loras` (`src/ext/video.hpp`) lists `VideoLora` files to apply
  in order, each with a path and a strength. A runner that does not support them
  must report an error when the list is not empty.
- `VideoProvider::check_loras` (default null) says whether the runner can apply
  a list of LoRAs. The host calls it before a server starts, and refuses LoRAs
  for a provider without it.

Requests without LoRAs work as before. Rebuild runners and providers against
the new header.
