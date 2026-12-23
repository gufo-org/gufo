//! Appended audio: buffered or pushed to a live stream, and, with server
//! turn detection, speech starts and stops that commit turns themselves.

use gufo_json::{Object, Value};

use super::{Failure, Host, MIN_COMMIT_BYTES, Session, Step, Stop, config, delta, event, text};
use crate::session::{MAX_TURN_BYTES, SAMPLE_RATE, decode_pcm16, num_i64, push_member};

impl<H: Host> Session<H> {
    pub(super) fn append(&mut self, audio: Option<&Value>) -> Step {
        let limit = MAX_TURN_BYTES.saturating_sub(self.audio.len() + self.live_bytes);
        let bytes = audio
            .and_then(Value::as_str)
            .and_then(|text| decode_pcm16(text, limit))
            .ok_or("invalid PCM16 audio or 120-second input buffer exceeded")?;
        let Some(vad) = self.vad.as_mut() else {
            return self.push(&bytes, None);
        };
        // Decoded once; the detector and the live stream share the samples.
        let arrival = samples(&bytes);
        let (turns, speaking) = self.host.detect(&mut vad.detector, &arrival);
        let prefix_ms = vad.settings.prefix_padding_ms as usize;
        let mut cursor = 0;
        for turn in turns {
            let at = bytes.len().min(turn.offset.saturating_mul(2));
            let ms = num_i64((turn.sample * 1000 / u64::from(SAMPLE_RATE)) as i64);
            let (kind, key) = if turn.start {
                ("input_audio_buffer.speech_started", "audio_start_ms")
            } else {
                ("input_audio_buffer.speech_stopped", "audio_end_ms")
            };
            let mut out = Object::new();
            push_member(&mut out, "item_id", text(self.shared.peek_item_id()));
            push_member(&mut out, "type", text(kind));
            push_member(&mut out, key, ms);
            if turn.start {
                self.send(out)?;
                self.ring.extend_from_slice(&bytes[cursor..at]);
                let ring = std::mem::take(&mut self.ring);
                let pushed = self.push(&ring, None);
                self.ring = ring;
                pushed?;
                self.ring.clear();
            } else {
                self.push(&bytes[cursor..at], Some(&arrival[cursor / 2..at / 2]))?;
                self.send(out)?;
                if turn.noise {
                    // Too little speech is noise: drop the utterance.
                    self.clear_input();
                    self.send(event("input_audio_buffer.cleared", []))?;
                } else if self.audio.len() + self.live_bytes >= MIN_COMMIT_BYTES {
                    self.commit()?;
                }
            }
            cursor = at;
        }
        if speaking {
            return self.push(&bytes[cursor..], Some(&arrival[cursor / 2..]));
        }
        // Prefix padding plus the 60 ms that confirm a start.
        self.ring.extend_from_slice(&bytes[cursor..]);
        let keep = (prefix_ms + 60) * SAMPLE_RATE as usize / 1000 * 2;
        let excess = self.ring.len().saturating_sub(keep);
        self.ring.drain(..excess);
        Ok(())
    }

    /// Buffers audio for the commit, or pushes it to the live stream, which
    /// opens with the first audio of an item when the session allows it.
    fn push(&mut self, bytes: &[u8], decoded: Option<&[f32]>) -> Step {
        if bytes.is_empty() {
            return Ok(());
        }
        if self.live.is_none()
            && self.audio.is_empty()
            && self.supports_live
            && self.prompt.is_empty()
            && config::english(&self.language)
        {
            self.live = Some(self.host.live_open(&self.language)?);
        }
        let Some(live) = self.live.as_mut() else {
            self.audio.try_reserve(bytes.len()).map_err(|_| "out of memory")?;
            self.audio.extend_from_slice(bytes);
            return Ok(());
        };
        let item = self.shared.peek_item_id();
        self.live_bytes += bytes.len();
        let owned;
        let samples = match decoded {
            Some(samples) => samples,
            None => {
                owned = samples(bytes);
                &owned
            }
        };
        let (host, shared) = (&self.host, &self.shared);
        let mut sent = true;
        let result = host.live_push(live, samples, &mut |text| {
            sent = host.send_text(&delta(shared, &item, text));
            sent
        });
        match result {
            Ok(_) => Ok(()),
            Err(failure @ (Failure::Threw(_) | Failure::Raised)) => Err(failure.into()),
            Err(Failure::Failed(failure)) => {
                self.clear_input();
                if !sent {
                    return Err(Stop::Closed);
                }
                Err(format!("live transcription failed: {failure}").into())
            }
        }
    }
}

/// Mono floats of little-endian PCM16.
fn samples(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32768.0)
        .collect()
}
