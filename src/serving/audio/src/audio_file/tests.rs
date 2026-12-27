use super::*;
use gufo_ffi::testing::refuse_nth;
use std::cell::Cell;

/// A WAV file of `data` with one `fmt ` chunk.
fn wav(format: u16, bits: u16, channels: u16, rate: u32, data: &[u8]) -> Vec<u8> {
    let align = channels * (bits / 8);
    let mut file = b"RIFF".to_vec();
    file.extend((36 + data.len() as u32).to_le_bytes());
    file.extend(b"WAVEfmt ");
    file.extend(16u32.to_le_bytes());
    for value in [format, channels] {
        file.extend(value.to_le_bytes());
    }
    file.extend(rate.to_le_bytes());
    file.extend((rate * u32::from(align)).to_le_bytes());
    for value in [align, bits] {
        file.extend(value.to_le_bytes());
    }
    file.extend(b"data");
    file.extend((data.len() as u32).to_le_bytes());
    file.extend(data);
    file
}

fn pcm16(channels: u16, rate: u32, samples: &[i16]) -> Vec<u8> {
    let data: Vec<u8> = samples.iter().flat_map(|sample| sample.to_le_bytes()).collect();
    wav(1, 16, channels, rate, &data)
}

fn base64(bytes: &[u8]) -> Vec<u8> {
    let mut text = vec![0; gufo_base64::encoded_len(bytes.len()).unwrap()];
    gufo_base64::encode(bytes, &mut text);
    text
}

fn audio(sample_rate: u32, channels: u32, samples: &[f32]) -> Audio {
    Audio { sample_rate, channels, samples: samples.to_vec() }
}

fn transcription(bytes: &[u8]) -> Result<Audio, Unread> {
    decode_transcription(bytes, 1800, &|| false)
}

fn fixture(name: &str) -> Vec<u8> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../tests/fixtures/audio/");
    std::fs::read(format!("{root}{name}")).unwrap()
}

fn refused<T: std::fmt::Debug>(result: Result<T, Unread>, reason: &str) {
    match result {
        Err(Unread::Invalid(text)) => assert_eq!(text, reason),
        other => panic!("{other:?} instead of {reason}"),
    }
}

#[test]
fn a_reference_keeps_its_channels() {
    let file = pcm16(2, 24_000, &[16_384, -32_768, 0, 8_192]);
    let expected = audio(24_000, 2, &[0.5, -1.0, 0.0, 0.25]);
    assert_eq!(decode_wav(&file), Ok(expected.clone()));
    let text = base64(&file);
    assert_eq!(decode_base64_wav(&text), Ok(expected.clone()));
    let url = [b"data:audio/wav;base64,", &text[..]].concat();
    assert_eq!(decode_base64_wav(&url), Ok(expected));
}

#[test]
fn a_reference_is_refused_for_its_reason() {
    let file = pcm16(1, 8_000, &[1; 8]);
    let mut short_format = file.clone();
    short_format[16] = 15;
    let nan = wav(3, 32, 1, 8_000, &f32::NAN.to_le_bytes());
    for (bytes, reason) in [
        (&b"OggS"[..], "reference audio must be a RIFF WAV"),
        (&short_format, "reference WAV fmt is invalid"),
        (&wav(7, 8, 1, 8_000, &[0; 8]), "reference WAV format is unsupported"),
        (&pcm16(9, 8_000, &[0; 9]), "reference WAV format is unsupported"),
        (&pcm16(1, 192_001, &[0; 9]), "reference WAV format is unsupported"),
        (&pcm16(1, 8_000, &[]), "reference WAV format is unsupported"),
        (&wav(1, 24, 1, 8_000, &[0; 6]), "supports PCM16 or float32 interleaved WAV"),
        (&pcm16(1, 100, &[0; 3_001]), "reference WAV must be at most 30 seconds"),
        (&file[..file.len() - 1], "reference WAV is truncated"),
        (&nan, "reference WAV contains non-finite samples"),
    ] {
        refused(decode_wav(bytes), reason);
    }
    assert!(decode_wav(&pcm16(1, 100, &[0; 3_000])).is_ok());
}

#[test]
fn base64_is_refused_before_the_file() {
    let invalid = "reference audio base64 is invalid";
    let padding = "reference audio base64 padding is invalid";
    for (text, reason) in [
        (&b""[..], invalid),
        (b"data:audio/wav;base64,", invalid),
        (b"UklGR", invalid),
        (b"Ukl-", invalid),
        // Only this spelling of the prefix is known.
        (b"data:audio/mpeg;base64,UklG", invalid),
        (b"U===", padding),
        (b"Uk==UklG", padding),
        (b"Uk=G", padding),
        // Bits under the padding do not matter.
        (b"Ul==", "reference audio must be a RIFF WAV"),
    ] {
        refused(decode_base64_wav(text), reason);
    }
    let mut most = vec![b'A'; MAXIMUM_ENCODED_BYTES];
    refused(decode_base64_wav(&most), "reference audio must be a RIFF WAV");
    most.extend(b"AAAA");
    refused(decode_base64_wav(&most), invalid);
}

#[test]
fn a_transcription_file_mixes_down_what_the_strict_reader_does_not_take() {
    // PCM24 keeps its channels.
    let pcm24 = wav(1, 24, 2, 16_000, &[0, 0, 0x40, 0, 0, 0xC0]);
    assert_eq!(transcription(&pcm24), Ok(audio(16_000, 2, &[0.5, -0.5])));
    // PCM8 goes to the shared decoder.
    let pcm8 = wav(1, 8, 2, 16_000, &[0xC0, 0x80, 0x80, 0x80]);
    assert_eq!(transcription(&pcm8), Ok(audio(16_000, 1, &[0.25, 0.0])));
    for name in ["aac-lc.m4a", "alac.m4a", "vorbis-first.ogg", "opus.mp4"] {
        let audio = transcription(&fixture(name)).unwrap();
        assert_eq!(audio.channels, 1, "{name}");
        assert!(audio.samples.iter().any(|sample| sample.abs() > 0.01), "{name}");
    }
}

#[test]
fn a_transcription_file_is_refused_for_its_reason() {
    let formats = "audio must be WAV, FLAC, MP3, Ogg Vorbis, Ogg Opus, WebM or M4A";
    let file = pcm16(1, 8_000, &[1; 8]);
    let mut short_format = file.clone();
    short_format[16] = 15;
    for (bytes, reason) in [
        (&b""[..], formats),
        (b"not audio at all, only a line of text", formats),
        (&short_format, "audio header is invalid"),
        (&pcm16(9, 8_000, &[0; 9]), "audio must have 1 to 8 channels and at most 192 kHz"),
        (&pcm16(1, 8_000, &[]), "audio contains no samples"),
        (&pcm16(1, 1, &[0; 1_801]), "audio must be at most 30 minutes"),
        (&file[..file.len() - 1], "audio is truncated"),
        (&wav(3, 32, 1, 8_000, &f32::INFINITY.to_le_bytes()), "audio contains non-finite samples"),
    ] {
        refused(transcription(bytes), reason);
    }
    let long = pcm16(1, 1, &[0; 1_801]);
    let within = |seconds| decode_transcription(&long, seconds, &|| false);
    assert!(within(1_801).is_ok());
    refused(within(1), "audio must be at most 1 seconds");
    refused(within(0), "maximum transcription duration must be positive");
}

#[test]
fn a_stop_ends_either_decoder() {
    let cancelled = "audio decoding was cancelled";
    let ogg = fixture("vorbis-first.ogg");
    let long = pcm16(1, 48_000, &[0; 40_000]);
    for (file, polls) in [(&long, 0), (&long, 2), (&ogg, 0), (&ogg, 1), (&ogg, 3)] {
        let left = Cell::new(polls);
        let stop = || left.replace(left.get().max(1) - 1) == 0;
        refused(decode_transcription(file, 1800, &stop), cancelled);
    }
}

#[test]
fn channels_are_averaged_in_double_precision() {
    let loud = audio(8_000, 3, &[1e20, -1e20, 3.0, 0.5, 0.25, 0.0]);
    assert_eq!(mono(&loud, 8_000), Ok(vec![1.0, 0.25]));
    // An f32 sum would lose each 1 beside 2^24.
    let three = audio(8_000, 3, &[16_777_216.0, 1.0, 1.0]);
    assert_eq!(mono(&three, 8_000), Ok(vec![5_592_406.0]));
    let silence = mono(&audio(8_000, 1, &[-0.0]), 8_000).unwrap();
    assert_eq!(silence[0].to_bits(), 0);
    assert_eq!(mono(&audio(24_000, 1, &[0.5; 4]), 16_000).map(|out| out.len()), Ok(3));
}

#[test]
fn a_broken_buffer_is_refused() {
    for (broken, rate) in [
        (audio(0, 1, &[1.0]), 8_000),
        (audio(8_000, 0, &[1.0]), 8_000),
        (audio(8_000, 1, &[]), 8_000),
        (audio(8_000, 2, &[1.0; 3]), 8_000),
        (audio(8_000, 1, &[1.0]), 0),
    ] {
        refused(mono(&broken, rate), "audio buffer is invalid");
        refused(for_model(&broken, rate), "audio buffer is invalid");
    }
}

#[test]
fn a_float_wav_keeps_every_bit() {
    let samples = [0.0, -0.0, 0.25, -1.0, f32::from_bits(1)];
    let file = encode_mono_float_wav(&samples, 24_000).unwrap();
    let data: Vec<u8> = samples.iter().flat_map(|sample: &f32| sample.to_le_bytes()).collect();
    assert_eq!(file, wav(3, 32, 1, 24_000, &data));
    let dimensions = "invalid mono float WAV dimensions";
    refused(encode_mono_float_wav(&[], 24_000), dimensions);
    refused(encode_mono_float_wav(&samples, 7_999), dimensions);
    // The dimensions are checked first.
    refused(encode_mono_float_wav(&[f32::NAN], 192_001), dimensions);
    refused(encode_mono_float_wav(&[0.0, f32::NAN], 8_000), "mono float WAV sample is not finite");
}

#[test]
fn a_model_gets_samples_at_16_khz_only() {
    let stereo = audio(16_000, 2, &[0.5, 0.0, -1.0, 0.5]);
    assert_eq!(for_model(&stereo, 16_000), Ok(ModelAudio::Pcm16k(vec![0.25, -0.25])));
    let file = encode_mono_float_wav(&mono(&stereo, 24_000).unwrap(), 24_000).unwrap();
    assert_eq!(for_model(&stereo, 24_000), Ok(ModelAudio::Wav { file, samples: 3 }));
    refused(for_model(&stereo, 7_999), "invalid mono float WAV dimensions");
}

/// Refuses each large block of `call` in turn, which must end in `NoMemory`.
fn every_refusal<T: std::fmt::Debug>(blocks: usize, call: impl Fn() -> Result<T, Unread>) {
    for nth in 1..=blocks {
        let (result, refused) = refuse_nth(nth, &call);
        assert!(refused, "only {} blocks", nth - 1);
        assert!(matches!(result, Err(Unread::NoMemory)), "block {nth}");
    }
    assert!(!refuse_nth(blocks + 1, &call).1);
}

#[test]
fn missing_memory_is_told_apart() {
    let loud = audio(16_000, 2, &[0.5; 4_000]);
    every_refusal(1, || mono(&loud, 16_000));
    every_refusal(1, || encode_mono_float_wav(&loud.samples, 16_000));
    every_refusal(3, || for_model(&loud, 8_000));
    // The text's bytes; the decoder's own block comes next.
    let text = base64(&pcm16(1, 8_000, &[1; 4_000]));
    let (result, _) = refuse_nth(1, || decode_base64_wav(&text));
    assert_eq!(result, Err(Unread::NoMemory));

    let info = Info { sample_rate: 8_000, channels: 2, frames: 2_000 };
    for mono in [false, true] {
        let add = || {
            let audio = Audio { sample_rate: 0, channels: 0, samples: Vec::new() };
            let mut collected = Collected { audio, mono };
            collected.add(&info, &[0.5; 4_000])?;
            Ok(collected.audio)
        };
        every_refusal(1, add);
        assert_eq!(add().map(|audio| audio.samples.len()), Ok(if mono { 2_000 } else { 4_000 }));
    }
}
