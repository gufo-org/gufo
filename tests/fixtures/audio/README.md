# Audio decoder fixtures

These generated mono Vorbis tones exercise chained Ogg decoding in
`audio_decode_test`. The first stream has three audio pages, so damaging the
middle audio page leaves the final page's declared length available for the
truncation check. The second stream uses a different tone and duration.

Generated with FFmpeg 8.1.2 and libvorbis:

```sh
ffmpeg -v error -f lavfi \
  -i 'sine=frequency=440:sample_rate=48000:duration=2.2' \
  -c:a libvorbis -fflags +bitexact -y tests/fixtures/audio/vorbis-first.ogg
ffmpeg -v error -f lavfi \
  -i 'sine=frequency=880:sample_rate=48000:duration=0.2' \
  -c:a libvorbis -fflags +bitexact -y tests/fixtures/audio/vorbis-second.ogg
```

The test concatenates the streams in memory and checks that only the first
stream is returned, matching libsndfile. No encoder is needed to run the test.

## MP4, ADTS and HE-AAC

`aac-lc.m4a`, `aac-lc.aac`, `aac-lc-fragmented.mp4`, `alac.m4a` and
`sine-16k.wav` hold one 0.5-second 440 Hz tone at 16 kHz. The AAC files share
the same packets: the M4A's edit list skips the 1,024 frames of priming and
the end padding that ADTS and the fragmented copy, which have no edit, keep.
`opus.mp4` carries the Ogg Opus packets of `kOpus` in `audio_decode_test`.
Generated with FFmpeg 9.0.2 (its AAC encoder):

```sh
ff='ffmpeg -v error -y'
$ff -f lavfi -i 'sine=frequency=440:sample_rate=16000:duration=0.5' \
  -c:a pcm_s16le sine-16k.wav
$ff -i sine-16k.wav -c:a aac -b:a 32k -fflags +bitexact -flags:a +bitexact \
  -map_metadata -1 aac-lc.m4a
$ff -i aac-lc.m4a -c copy -fflags +bitexact -map_metadata -1 -f adts aac-lc.aac
$ff -i aac-lc.m4a -c copy -fflags +bitexact -map_metadata -1 \
  -movflags frag_keyframe+empty_moov aac-lc-fragmented.mp4
$ff -i sine-16k.wav -c:a alac -fflags +bitexact -map_metadata -1 alac.m4a
$ff -i opus.ogg -c copy -fflags +bitexact -map_metadata -1 opus.mp4
```

`aac-lc-gap.m4a` is the same tone for one second with 0.1 s missing from its
timestamps, so its edit list is longer than its packets, as after a cut with
`-c copy`. Its index comes first, so dropping the file's last bytes drops
audio:

```sh
$ff -f lavfi -i "sine=frequency=440:sample_rate=16000,asetnsamples=160,aselect='not(between(t,0.4,0.495))'" \
  -t 1 -c:a aac -b:a 32k -fflags +bitexact -flags:a +bitexact -map_metadata -1 \
  -movflags +faststart aac-lc-gap.m4a
```

`he-aac.m4a` is a 0.5-second 440 Hz tone at 32 kHz encoded as HE-AAC (SBR
over a 16 kHz AAC-LC core) at 24 kbit/s by libfdk-aac 2.0.3 to ADTS, remuxed
to MP4 with `-c copy`, after which its implicit AudioSpecificConfig `14 08`
was replaced by the explicit HE-AAC form `2c 0a 88 00` (object type 5, core
16 kHz mono, SBR at 32 kHz), with every enclosing box and descriptor length
grown by two bytes. FFmpeg and libfdk-aac read it as HE-AAC.
