//! RIFF WAVE files of the audio a runner made.

use std::io::{self, Write};

/// Frame-interleaved samples.
#[derive(Debug, Clone, Copy)]
pub struct Samples<'a> {
    pub data: &'a [f32],
    pub sample_rate: u32,
    pub channels: u32,
}

#[derive(Debug)]
pub enum WavError {
    /// The samples are no audio a WAVE file holds: not finite, not whole
    /// frames of 1 to 8 channels, or larger than a 32-bit RIFF size.
    Unsupported,
    Write,
}

impl From<io::Error> for WavError {
    fn from(_: io::Error) -> Self {
        Self::Write
    }
}

/// Samples converted at a time.
const CHUNK: usize = 16 << 10;

/// Writes the samples clamped to [-1, 1] as PCM16 or, with `float32`, as IEEE
/// float. Large audio never sits in memory twice.
pub fn write(out: &mut impl Write, samples: &Samples<'_>, float32: bool) -> Result<(), WavError> {
    let Samples { data, sample_rate, channels } = *samples;
    let width: u32 = if float32 { 4 } else { 2 };
    if !(1..=8).contains(&channels)
        || sample_rate == 0
        || !data.len().is_multiple_of(channels as usize)
    {
        return Err(WavError::Unsupported);
    }
    // RIFF sizes are 32-bit: an 8-channel hour at 192 kHz does not fit.
    let data_bytes = u32::try_from(data.len())
        .ok()
        .filter(|&count| count <= (u32::MAX - 64) / width)
        .ok_or(WavError::Unsupported)?
        * width;
    let block_align = channels * width;
    let mut header = Vec::with_capacity(44);
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    header.extend_from_slice(b"WAVEfmt ");
    header.extend_from_slice(&16u32.to_le_bytes());
    // 1 is integer PCM, 3 is IEEE float.
    header.extend_from_slice(&(if float32 { 3u16 } else { 1 }).to_le_bytes());
    header.extend_from_slice(&(channels as u16).to_le_bytes());
    header.extend_from_slice(&sample_rate.to_le_bytes());
    header.extend_from_slice(&sample_rate.wrapping_mul(block_align).to_le_bytes());
    header.extend_from_slice(&(block_align as u16).to_le_bytes());
    header.extend_from_slice(&((width * 8) as u16).to_le_bytes());
    header.extend_from_slice(b"data");
    header.extend_from_slice(&data_bytes.to_le_bytes());
    out.write_all(&header)?;
    let mut buffer = vec![0; CHUNK.min(data.len()) * width as usize];
    for chunk in data.chunks(CHUNK) {
        if !chunk.iter().fold(true, |finite, sample| finite & sample.is_finite()) {
            return Err(WavError::Unsupported);
        }
        let bytes = &mut buffer[..chunk.len() * width as usize];
        if float32 {
            for (bytes, sample) in bytes.as_chunks_mut().0.iter_mut().zip(chunk) {
                *bytes = sample.clamp(-1.0, 1.0).to_le_bytes();
            }
        } else {
            for (bytes, sample) in bytes.as_chunks_mut().0.iter_mut().zip(chunk) {
                *bytes = pcm16(*sample).to_le_bytes();
            }
        }
        out.write_all(bytes)?;
    }
    Ok(())
}

/// A finite sample, rounded half away from zero as `lround` does. The sum is
/// exact in `f64`, and its conversion vectorizes where `round` is a call.
fn pcm16(sample: f32) -> i16 {
    let scaled = f64::from(sample.clamp(-1.0, 1.0) * 32767.0);
    (scaled + 0.5f64.copysign(scaled)) as i32 as i16
}

#[cfg(test)]
mod tests {
    use super::{CHUNK, Samples, WavError, pcm16, write};

    fn encode(data: &[f32], channels: u32, float32: bool) -> Result<Vec<u8>, WavError> {
        let mut out = Vec::new();
        write(&mut out, &Samples { data, sample_rate: 48000, channels }, float32)?;
        Ok(out)
    }

    #[test]
    fn rounds_half_away_from_zero() {
        // Every half, its neighbors and the values between.
        for i in -65_540i32..=65_540 {
            let half = i as f32 / 65534.0;
            for sample in [half, half.next_up(), half.next_down(), half * 0.999_9] {
                let bounded = sample.clamp(-1.0, 1.0) * 32767.0;
                assert_eq!(pcm16(sample), bounded.round() as i16, "{sample}");
            }
        }
        assert_eq!([0.0, -0.0, 1e-40, 7.0, -7.0].map(pcm16), [0, 0, 0, 32767, -32767]);
    }

    #[test]
    fn writes_the_header_and_every_chunk() {
        let samples = vec![0.5; 2 * CHUNK + 2];
        for (float32, width) in [(false, 2), (true, 4)] {
            let wav = encode(&samples, 2, float32).unwrap();
            assert_eq!(wav.len(), 44 + samples.len() * width);
            assert_eq!(wav[40..44], u32::to_le_bytes((samples.len() * width) as u32));
            assert_eq!(wav[wav.len() - width..], wav[44..44 + width]);
        }
    }

    #[test]
    fn refuses_what_a_wave_file_cannot_hold() {
        let mut late = vec![0.0; CHUNK + 1];
        late[CHUNK] = f32::NAN;
        for (data, channels) in
            [(&late[..], 1), (&[f32::INFINITY], 1), (&[0.0; 3], 2), (&[0.0; 9], 9), (&[], 0)]
        {
            assert!(matches!(encode(data, channels, false), Err(WavError::Unsupported)));
        }
        let no_rate = Samples { data: &[], sample_rate: 0, channels: 1 };
        assert!(write(&mut Vec::new(), &no_rate, false).is_err());
        assert!(matches!(
            write(
                &mut &mut [0u8; 50][..],
                &Samples { data: &[0.0; 4], sample_rate: 1, channels: 1 },
                false
            ),
            Err(WavError::Write)
        ));
    }
}
