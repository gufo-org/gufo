//! Little-endian PCM16, the audio of every WebSocket session.

/// Mono samples; a last odd byte is ignored.
pub fn decode(bytes: &[u8]) -> Vec<f32> {
    let (samples, _) = bytes.as_chunks();
    samples.iter().map(|&sample| f32::from(i16::from_le_bytes(sample)) / 32768.0).collect()
}

/// `None` when a sample is not finite.
pub fn encode(samples: &[f32]) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for sample in samples {
        if !sample.is_finite() {
            return None;
        }
        bytes.extend_from_slice(&((sample.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    Some(bytes)
}
