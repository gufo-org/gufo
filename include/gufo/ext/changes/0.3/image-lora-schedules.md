# Image LoRA schedules

Few-step distilled adapters can carry their own noise schedule (`image.hpp`):
- `ImageLoraSchedule` holds the noise levels, one per denoising step, and
  whether the model's resolution-dependent time shift applies to them.
- `ImageRunner::SetLoraSchedule` gives a registered adapter its schedule after
  `AddLora` and before serving. It is virtual and rejects every schedule by
  default, so existing runners build unchanged after rebuilding.
