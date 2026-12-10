//! Token pieces can split a Unicode scalar or contain malformed byte
//! fallback output, as C++ `core::Utf8Decoder` reads them: incomplete valid
//! prefixes wait for the next piece, while malformed subsequences become
//! U+FFFD.

use crate::config::Error;

const REPLACEMENT: &[u8] = "\u{fffd}".as_bytes();

#[derive(Debug, Clone, Default)]
pub struct Decoder {
    pending: Vec<u8>,
}

impl Decoder {
    /// Appends the complete scalars of `pending + bytes` to `output`; with
    /// `last`, an incomplete tail becomes U+FFFD.
    pub fn push(&mut self, bytes: &[u8], last: bool, output: &mut Vec<u8>) -> Result<(), Error> {
        if self.pending.is_empty() {
            if bytes.is_ascii() {
                output.try_reserve(bytes.len())?;
                output.extend_from_slice(bytes);
                return Ok(());
            }
            let used = decode(bytes, last, output)?;
            if used < bytes.len() {
                let tail = &bytes[used..];
                self.pending.try_reserve(tail.len())?;
                self.pending.extend_from_slice(tail);
            }
        } else {
            self.pending.try_reserve(bytes.len())?;
            self.pending.extend_from_slice(bytes);
            let used = decode(&self.pending, last, output)?;
            self.pending.drain(..used);
        }
        Ok(())
    }
}

/// Append valid runs and replacements, leaving any incomplete final scalar for the next piece.
fn decode(bytes: &[u8], last: bool, output: &mut Vec<u8>) -> Result<usize, Error> {
    let mut offset = 0;
    let mut valid_start = 0;
    while offset < bytes.len() {
        let lead = bytes[offset];
        if lead < 0x80 {
            offset += 1;
            continue;
        }
        let length = match lead {
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => 0,
        };
        let mut prefix = 1;
        while prefix < length && offset + prefix < bytes.len() {
            let byte = bytes[offset + prefix];
            if !(0x80..=0xBF).contains(&byte)
                || (prefix == 1
                    && ((lead == 0xE0 && byte < 0xA0)
                        || (lead == 0xED && byte > 0x9F)
                        || (lead == 0xF0 && byte < 0x90)
                        || (lead == 0xF4 && byte > 0x8F)))
            {
                break;
            }
            prefix += 1;
        }
        if prefix == length {
            offset += length;
        } else if length != 0 && offset + prefix == bytes.len() && !last {
            break;
        } else {
            let valid = &bytes[valid_start..offset];
            output.try_reserve(valid.len() + REPLACEMENT.len())?;
            output.extend_from_slice(valid);
            output.extend_from_slice(REPLACEMENT);
            offset += prefix;
            valid_start = offset;
        }
    }
    output.try_reserve(offset - valid_start)?;
    output.extend_from_slice(&bytes[valid_start..offset]);
    Ok(offset)
}

#[cfg(test)]
mod tests {
    use super::Decoder;

    fn decode(pieces: &[&[u8]]) -> Vec<u8> {
        let mut decoder = Decoder::default();
        let mut out = Vec::new();
        for piece in pieces {
            decoder.push(piece, false, &mut out).unwrap();
        }
        decoder.push(&[], true, &mut out).unwrap();
        out
    }

    #[test]
    fn holds_split_scalars_and_replaces_malformed_bytes() {
        assert_eq!(decode(&[b"\xE2\x82", b"\xAC"]), "€".as_bytes());
        assert_eq!(decode(&[b"a\xFFb"]), "a\u{fffd}b".as_bytes());
        assert_eq!(decode(&[b"\xE2\x82"]), "\u{fffd}".as_bytes());
        assert_eq!(decode(&[b"\xED\xA0\x80"]), "\u{fffd}\u{fffd}\u{fffd}".as_bytes());
        assert_eq!(decode(&[b"\xF0\x9F", b"\x98", b"\x80!"]), "😀!".as_bytes());
    }
}
