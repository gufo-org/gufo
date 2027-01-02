//! UTF-8 that arrives in pieces which can split characters.

use crate::host::Raised;
use crate::memory::no_memory;

/// A character's bytes in the input and in the decoded text, `None` when the
/// rest of the character may still come. Malformed bytes become U+FFFD.
fn character(input: &[u8], last: bool) -> Option<(usize, usize)> {
    let (head, _) = input.split_at(input.len().min(4));
    match std::str::from_utf8(head) {
        Ok(text) => text.chars().next().map(|c| (c.len_utf8(), c.len_utf8())),
        Err(error) if error.valid_up_to() > 0 => {
            let text = std::str::from_utf8(&head[..error.valid_up_to()]).unwrap_or_default();
            text.chars().next().map(|c| (c.len_utf8(), c.len_utf8()))
        }
        Err(error) => match error.error_len() {
            Some(bytes) => Some((bytes, 3)),
            None => last.then_some((input.len(), 3)),
        },
    }
}

/// Waits for the rest of a split character and replaces malformed bytes.
#[derive(Default)]
pub struct Decoder {
    pending: Vec<u8>,
}

impl Decoder {
    /// Whether the last piece ended inside a character.
    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Gives `each` every complete character of the input so far, with its
    /// lengths in the input and in the decoded text. `last` ends the input.
    pub fn push(
        &mut self,
        piece: &[u8],
        last: bool,
        mut each: impl FnMut(&[u8], usize, usize) -> Result<(), Raised>,
    ) -> Result<(), Raised> {
        self.pending.try_reserve(piece.len()).map_err(|_| no_memory())?;
        self.pending.extend_from_slice(piece);
        let mut at = 0;
        while let Some(rest) = self.pending.get(at..).filter(|rest| !rest.is_empty()) {
            let Some((input, output)) = character(rest, last) else { break };
            let raw = &rest[..input];
            let text = if std::str::from_utf8(raw).is_ok() { raw } else { REPLACEMENT };
            each(text, input, output)?;
            at += input;
        }
        self.pending.drain(..at);
        Ok(())
    }

    /// The text of the complete characters.
    pub fn text(&mut self, piece: &[u8], last: bool) -> Result<Vec<u8>, Raised> {
        let mut out = Vec::new();
        out.try_reserve(self.pending.len() + piece.len()).map_err(|_| no_memory())?;
        // Most pieces are whole characters and need no copy in between.
        if self.pending.is_empty()
            && let Ok(text) = std::str::from_utf8(piece)
        {
            out.extend_from_slice(text.as_bytes());
            return Ok(out);
        }
        self.pending.try_reserve(piece.len()).map_err(|_| no_memory())?;
        self.pending.extend_from_slice(piece);
        let mut at = 0;
        for chunk in self.pending.utf8_chunks() {
            let (valid, invalid) = (chunk.valid().as_bytes(), chunk.invalid());
            out.try_reserve(valid.len() + REPLACEMENT.len()).map_err(|_| no_memory())?;
            out.extend_from_slice(valid);
            at += valid.len();
            let ends = at + invalid.len() == self.pending.len();
            if ends && !last && character(invalid, false).is_none() {
                break;
            }
            if !invalid.is_empty() {
                out.extend_from_slice(REPLACEMENT);
            }
            at += invalid.len();
        }
        self.pending.drain(..at);
        Ok(out)
    }
}

const REPLACEMENT: &[u8] = "\u{fffd}".as_bytes();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_and_malformed_characters() {
        let whole = b"a\xe2\x82\xac\xffb\xf0\x9f\x98\x80\xe2\x82x\xed\xa0\x80\xf0\x9f";
        let expected = String::from_utf8_lossy(whole).into_owned();
        for size in 1..=whole.len() {
            let mut decoder = Decoder::default();
            let mut text = Vec::new();
            for piece in whole.chunks(size) {
                text.extend(decoder.text(piece, false).unwrap());
            }
            text.extend(decoder.text(b"", true).unwrap());
            assert_eq!(String::from_utf8(text).unwrap(), expected, "{size}");
        }
    }
}
