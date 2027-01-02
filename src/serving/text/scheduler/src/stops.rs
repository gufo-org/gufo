//! Stop sequences in generated text.

/// Matches raw accepted output, retaining only a possible stop prefix.
/// The first completed match wins; ties at the same end prefer the longer
/// sequence. This is independent of how token pieces are split into chunks.
#[derive(Default)]
pub struct StopFilter {
    sequences: Vec<Vec<u8>>,
    pending: Vec<u8>,
    matched: Option<usize>,
}

fn find(text: &[u8], sequence: &[u8]) -> Option<usize> {
    text.windows(sequence.len()).position(|window| window == sequence)
}

impl StopFilter {
    /// None of `sequences` is empty.
    pub fn new(sequences: Vec<Vec<u8>>) -> Self {
        Self { sequences, pending: Vec::new(), matched: None }
    }

    pub fn enabled(&self) -> bool {
        !self.sequences.is_empty()
    }

    pub fn stopped(&self) -> bool {
        self.matched.is_some()
    }

    pub fn matched(&self) -> Option<&[u8]> {
        self.matched.map(|index| &self.sequences[index][..])
    }

    /// Adds a piece and returns the text that no stop sequence can claim.
    pub fn push(&mut self, piece: &[u8]) -> Vec<u8> {
        if self.stopped() {
            return Vec::new();
        }
        self.pending.extend_from_slice(piece);
        let first = self
            .sequences
            .iter()
            .enumerate()
            .filter_map(|(index, sequence)| {
                let start = find(&self.pending, sequence)?;
                Some((start + sequence.len(), start, index))
            })
            .min();
        if let Some((_, start, index)) = first {
            self.matched = Some(index);
            let mut safe = std::mem::take(&mut self.pending);
            safe.truncate(start);
            return safe;
        }
        let keep = self.sequences.iter().map(|sequence| self.held(sequence)).max().unwrap_or(0);
        let held = self.pending.split_off(self.pending.len() - keep);
        std::mem::replace(&mut self.pending, held)
    }

    /// How many of the last pending bytes may start `sequence`.
    fn held(&self, sequence: &[u8]) -> usize {
        let longest = self.pending.len().min(sequence.len() - 1);
        (1..=longest).rev().find(|&len| self.pending.ends_with(&sequence[..len])).unwrap_or(0)
    }

    /// Complete characters withheld from the stream as a possible stop prefix.
    /// A prefix ending inside its first character is Some(0), not None.
    pub fn held_characters(&self) -> Option<usize> {
        if self.pending.is_empty() {
            return None;
        }
        Some(self.pending.utf8_chunks().map(|chunk| chunk.valid().chars().count()).sum())
    }

    /// The text still held when generation ended.
    pub fn finish(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.pending)
    }
}
