# Formats: parsers of untrusted bytes

This covers `src/formats/`: GGUF, safetensors, tokenizer JSON, UTF-8, JSON,
base64, and the PNG, JPEG, WAV and audio decoders and resampler. Every input
here can be hostile. The `src/formats/**` entries in
`tools/ci/review-checks.json` list the minimum checks.

## Check in the diff

- **Fail cleanly.** Truncated data, oversized dimensions, huge numbers, lone
  surrogates and NUL keys must return a status or error, never undefined
  behavior or an abort. Rust crates use fallible allocation on input-sized
  data (#352, #913, #1380).
- **Error values.**
  - An error return must not be cast into a valid size, such as `pread`
    returning -1 cast to `SIZE_MAX`.
  - fd 0 must not mean "none".
  - mmap offsets align down on every platform.
  - Zero-length or overflowing spans are rejected.
  - Windows send lengths are clamped before narrowing (#711, #734).
- **One surface per concern.**
  - Audio has one API with a status enum, and callers map statuses to their
    own wording. Do not add a second WAV or image decoder (#1118).
  - Header changes need `check-rust-abi.py` and, for promised headers, the
    ext-api record.
- **Keep the formats users rely on.**
  - Ogg Opus stayed. WebP came with alpha, truncation and dimension tests.
  - Dropping a format is a behavior change that needs a line in the
    description, and `!` when it is user-visible (#352, #1118).
- **Replacements are measured.** A new decoder or resampler must match the old
  one's quality against a reference, and comes with a speed table (#913,
  #1118).
- **GGUF reader.** New behavior goes behind a reader option that providers opt
  into, such as `accepts_unsized_tensors`. It must not be a path that skips
  probing. Error messages stay the same as main (#966).
- **JSON.** Check escaping, number spelling, duplicate keys and ownership of
  the value tree (#614, #1294, #1379).
- **Limits.** Tie a size bound to a model fact, such as context times bytes
  per token, not to a transport limit (#288).

## Evidence

- Golden files and round trips still match.
- **GGUF and safetensors:** load every affected model, and run dequantization
  and GEMM parity on gfx1151.
- **Tokenizer and UTF-8:** token goldens for every affected model.
- **Audio:** the ASR and TTS functional suites.
- **Images:** the `image-inputs`, `image-count`, `image-detail` and
  `tool-images` suites (#352).
- **JSON:** run the request and response shape tests. Add a differential or
  mutation fuzz run against the old implementation with 0 differences (#1380:
  about 2M cases), plus hostile bodies.
- **Parser timing:** matched builds and the same build profile on both sides,
  with alternating repeated runs (#1294, #1380).
- **Windows-only code:** a cross-compile is not enough; run it on a Windows
  host (#734).

## Common rejections

- Error returns cast into sizes, and platform paths that diverge (#734).
- A second public decoder surface (#1118).
- Dropping a common format while switching libraries (#1118).
- Missing malformed, truncated or oversized input tests (#352).
