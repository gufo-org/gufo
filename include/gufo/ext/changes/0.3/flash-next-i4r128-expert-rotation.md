# Flash-Next I4R128 expert rotation

Additive: `src/models/qwen38_flash_next/weights.hpp` adds `LayerRotation`, the
five sign vectors of a layer whose routed experts are I4R128, as
`LayerWeights::rotation`; `kRotationMarkerKey` and `kRotationMarkerValue`, the
metadata such files carry; and `BindExpertRotation`, which
`ModelWeights::Bind` calls for every layer.

Migration: none.
