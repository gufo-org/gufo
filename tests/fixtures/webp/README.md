# WebP decoder fixtures

`webp_decode_test` reads these files through `core::DecodeImage` and
`core::DecodeImageRgba`; it does not need an encoder at test time. Digests are
64-bit FNV-1a over the packed RGB8 bytes returned by `DecodeImage`.

| File | Container / source | Expected result |
| --- | --- | --- |
| `webp_lossless.webp` | VP8L, solid red 128x128, from `tests/functional/image_inputs.py` | 128x128, RGB digest `f90f1b350b066325` |
| `webp_lossy.webp` | VP8, solid red 128x128, from `tests/functional/image_inputs.py` | 128x128, RGB digest `562fd48d46333365` |
| `extended-alpha-512x512.webp` | VP8X + ALPH, copied from the Qwen Image 2.1 512x512 sample | 512x512, RGB digest `efa90bfccd23cf30` |
| `alpha_lossless.webp` | VP8L, 3x2, lossless RGBA with alpha 0, 128, 255, 64, 1, 254 | Exact RGB `ff0000 00ff00 0000ff 0a141e 28323c 50505a`; RGBA output has alpha 255 |
| `animated.webp` | VP8X + ANIM, 3x2, two lossless frames | Current simple RGB decode rejects it with `invalid WebP image` |
| `corrupt.webp` | Twelve-byte RIFF/WEBP header without an image chunk | `invalid WebP image` |

The first three valid fixtures and the corrupt fixture were captured in audit
revision `072d5398823e15d7e50c181844eb623f3783622e`. The alpha fixture was
written once with libwebp 1.6.0 using lossless encoding and `exact = 1`, so RGB
values under fully transparent pixels are preserved in the fixture. The
animation was written the same way with two different lossless frames. The
extended sample is `docs/internal/models/qwen-image-2.1/samples/image-turbo-512x512.webp`.

The test derives truncation and oversized-dimension cases from the lossless
fixtures in memory. It also checks the core encoded-byte limit without
allocating a decoded image.
