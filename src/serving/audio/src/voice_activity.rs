//! Finds speech in a stream by its energy.

/// A turn with less voiced audio than this is noise.
pub const MINIMUM_SPEECH_MS: u32 = 200;

const FRAME_MS: u32 = 20;
/// Voiced frames that start speech.
const START_FRAMES: u32 = 5;
/// Frame levels kept to find the noise floor: three seconds.
const LEVELS: usize = 150;
const SILENCE_DB: f64 = -50.0;
const GUARDED_DB: f64 = -38.0;
const GUARD_MARGIN_DB: f64 = 12.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
    pub kind: EventKind,
    /// The stream sample where speech started, at its first voiced frame, or
    /// where the turn ends, after the trailing silence.
    pub sample: u64,
    /// `sample` in the pushed piece; 0 when it lies in an earlier one.
    pub offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    Started,
    /// With the turn's voiced audio.
    Stopped {
        voiced_ms: u32,
    },
}

/// A 20 ms frame is voiced when its level is above -50 dBFS and above the
/// noise floor by a margin. The floor is the 10th percentile of the last three
/// seconds: speech always has pauses. Speech starts after 100 ms of voiced
/// frames and stops after a silence. While guarded, because the reply still
/// plays on the client, a start needs 12 dB more and -38 dBFS, so the reply's
/// echo does not start a turn.
#[derive(Debug, Clone)]
pub struct VoiceActivity {
    frame: usize,
    silence_frames: u32,
    margin_db: f64,
    energy: f64,
    levels: [f64; LEVELS],
    /// Samples in the open frame.
    filled: usize,
    /// Frames seen.
    frames: usize,
    /// Stream samples before the piece being pushed.
    position: u64,
    run: u32,
    quiet: u32,
    voiced: u32,
    speaking: bool,
    guarded: bool,
}

impl VoiceActivity {
    /// `threshold` goes from 0, the most sensitive, to 1: the margin above the
    /// noise floor, from 6 to 30 dB.
    pub fn new(threshold: f64, silence_ms: u32, rate: u32) -> Self {
        Self {
            frame: (rate / (1000 / FRAME_MS)) as usize,
            silence_frames: (silence_ms / FRAME_MS).max(1),
            margin_db: 6.0 + 24.0 * threshold.clamp(0.0, 1.0),
            energy: 0.0,
            levels: [0.0; LEVELS],
            filled: 0,
            frames: 0,
            position: 0,
            run: 0,
            quiet: 0,
            voiced: 0,
            speaking: false,
            guarded: false,
        }
    }

    pub fn guard(&mut self, guarded: bool) {
        self.guarded = guarded;
    }

    pub fn speaking(&self) -> bool {
        self.speaking
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<Event> {
        let mut events = Vec::new();
        for (index, &sample) in samples.iter().enumerate() {
            self.energy += f64::from(sample) * f64::from(sample);
            self.filled += 1;
            if self.filled >= self.frame {
                events.extend(self.close_frame(index + 1));
                self.filled = 0;
                self.energy = 0.0;
            }
        }
        self.position += samples.len() as u64;
        events
    }

    /// Judges the frame that ends at `end` in the pushed piece.
    fn close_frame(&mut self, end: usize) -> Option<Event> {
        let level = 10.0 * (self.energy / self.frame as f64 + 1e-12).log10();
        self.levels[self.frames % LEVELS] = level;
        self.frames += 1;
        let floor = self.floor();
        let voiced = level > SILENCE_DB && level > floor + self.margin_db;
        let at = self.position + end as u64;
        if self.speaking {
            self.quiet = if voiced { 0 } else { self.quiet + 1 };
            self.voiced += u32::from(voiced);
            if self.quiet < self.silence_frames {
                return None;
            }
            self.speaking = false;
            self.run = 0;
            let kind = EventKind::Stopped { voiced_ms: self.voiced * FRAME_MS };
            return Some(Event { kind, sample: at, offset: end });
        }
        let loud = !self.guarded
            || (level > GUARDED_DB && level > floor + self.margin_db + GUARD_MARGIN_DB);
        self.run = if voiced && loud { self.run + 1 } else { 0 };
        if self.run < START_FRAMES {
            return None;
        }
        self.speaking = true;
        self.quiet = 0;
        self.voiced = self.run;
        let sample = at - u64::from(self.run) * self.frame as u64;
        let offset = sample.saturating_sub(self.position) as usize;
        Some(Event { kind: EventKind::Started, sample, offset })
    }

    fn floor(&self) -> f64 {
        let filled = self.frames.min(LEVELS);
        let mut levels = self.levels;
        *levels[..filled].select_nth_unstable_by(filled / 10, f64::total_cmp).1
    }
}
