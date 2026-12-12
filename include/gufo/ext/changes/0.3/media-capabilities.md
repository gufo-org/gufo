# Experimental media capabilities

Add three capability names for media kinds that no other capability covers (`include/gufo/ext/registry.hpp`, `schemas/extension.schema.json`, `cmake/GufoExtension.cmake`):
- `Capability::kAudioGeneration` (`"capability": "audio_generation"`): music, sound effects and foley.
- `Capability::kFramePostprocess` (`"capability": "frame_postprocess"`): image and video upscaling and frame interpolation, one frame step per call.
- `Capability::kObjectGeneration` (`"capability": "object_generation"`): 3D objects from an image or text.

Only the names are stable. The runner, provider, request and result types, and the free functions that register, find and probe providers (`RegisterAudioGenerationProvider`, `RegisterFramePostprocessProvider`, `RegisterObjectGenerationProvider` and their `Find*`/`Probe*` counterparts), live under `include/gufo/ext/experimental/` and carry no compatibility promise. `Registry` gains no member for them; a provider's registration entry calls the free function. Options a provider declares for `serve audio-generation`, `serve frame-postprocess` or `serve object-generation` reach its runner.

Additive; existing extensions rebuild unchanged.
