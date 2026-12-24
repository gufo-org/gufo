//! Little-endian PCM16, the audio of every WebSocket session.

/// Mono samples; a last odd byte is ignored.
pub fn decode(bytes: &[u8]) -> Vec<f32> {
    let (samples, _) = bytes.as_chunks();
    samples.iter().map(|&sample| f32::from(i16::from_le_bytes(sample)) / 32768.0).collect()
}

pub fn encode(samples: &[f32]) -> Result<Vec<u8>, Refused> {
    let mut bytes = Vec::new();
    append(samples, &mut bytes)?;
    Ok(bytes)
}

/// Why samples have no encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    Invalid,
    NoMemory,
}

/// Adds the encoding of `samples` to `bytes`, or a part of it on a failure.
pub fn append(samples: &[f32], bytes: &mut Vec<u8>) -> Result<(), Refused> {
    let len = samples.len().checked_mul(2).ok_or(Refused::NoMemory)?;
    bytes.try_reserve_exact(len).map_err(|_| Refused::NoMemory)?;
    for sample in samples {
        if !sample.is_finite() {
            return Err(Refused::Invalid);
        }
        bytes.extend_from_slice(&((sample.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    Ok(())
}
