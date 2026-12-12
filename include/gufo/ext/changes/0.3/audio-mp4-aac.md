# MP4 and AAC audio decoding

Audio (`src/formats/audio_decode/cpp/audio.hpp`):
- `AudioFormats::kAll` also reads MP4 (M4A, MOV) AAC-LC, ALAC and Opus, and
  raw AAC in ADTS. MP4 tracks play their edit list, so the encoder delay and
  padding are dropped as FFmpeg drops them; a track without an edit, such as
  a fragmented file's, plays every decoded frame. HE-AAC v1 and v2 decode
  their AAC-LC core, at half the output rate, without SBR or parametric
  stereo. AAC with more than two channels returns `kUnsupportedCodec`. A
  fragmented MP4 whose track runs declare more samples than the file has
  bytes, or point outside it, returns `kMalformedHeader`; a demuxer or
  decoder fault on other malformed data returns `kTruncated`, not an
  internal error.

ASR (`src/ext/asr.hpp`):
- `POST /v1/audio/transcriptions` therefore passes M4A and AAC uploads, such
  as Signal and iPhone voice notes, to every provider as 16 kHz mono PCM
  instead of answering `400 invalid_audio_input`.

Declarations are unchanged; extensions need no source changes.
