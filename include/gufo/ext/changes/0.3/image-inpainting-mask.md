# Image inpainting masks

Image (`src/ext/image.hpp`):
- `ImageMask` holds one byte per pixel, row-major, with its width and height:
  255 repaints the pixel, 0 keeps it; runners may threshold values in between.
- `ImageRequest::mask` (`std::optional<ImageMask>`) selects the region of
  `init_image` to repaint and keeps the rest. It has the start image's size and
  at least one nonzero value, and applies at any `strength` (at 1 the region
  starts from pure noise). The host fills it from the `mask` of
  `/v1/images/edits` (transparent pixels repaint) and `/sdapi/v1/img2img`
  (white pixels repaint).
- `ImageCapabilities::inpainting` declares support. The host refuses `mask`
  with HTTP 400 when the runner does not declare it; legacy runners do not.

The new members have defaults that keep earlier requests unchanged. Runners
must be rebuilt against the new header.
