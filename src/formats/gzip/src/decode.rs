//! One gzip member (RFC 1952) decoded into a buffer of its exact size.

use flate2::bufread::GzDecoder;
use std::io::{ErrorKind, Read};

/// The 10-byte header and the 8-byte CRC32 + ISIZE trailer.
const MIN_MEMBER: usize = 18;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The data ends before the member does.
    Truncated,
    /// Not gzip, a damaged deflate stream, or a CRC32 or ISIZE mismatch.
    Corrupt,
    /// The member decodes to a different length than the output.
    Length,
    /// Bytes follow the member.
    Trailing,
}

/// The decoded length the member's trailer records (ISIZE: modulo 2^32).
pub fn recorded_len(input: &[u8]) -> Result<usize, Error> {
    if input.len() < MIN_MEMBER {
        return Err(Error::Truncated);
    }
    if input[0] != 0x1f || input[1] != 0x8b {
        return Err(Error::Corrupt);
    }
    let tail: [u8; 4] = input[input.len() - 4..].try_into().map_err(|_| Error::Truncated)?;
    usize::try_from(u32::from_le_bytes(tail)).map_err(|_| Error::Length)
}

/// Decodes the single gzip member in `input` into all of `out`. The CRC32
/// and length in the trailer are checked; nothing may follow the member.
pub fn decode(input: &[u8], out: &mut [u8]) -> Result<(), Error> {
    if input.len() < MIN_MEMBER {
        return Err(Error::Truncated);
    }
    let mut rest = input;
    let mut decoder = GzDecoder::new(&mut rest);
    let mut filled = 0;
    // The decoder returns 0 only at the end of a member whose trailer it has
    // checked; input that ends early is an UnexpectedEof error.
    let read = |decoder: &mut GzDecoder<&mut &[u8]>, buffer: &mut [u8]| {
        decoder.read(buffer).map_err(|error| match error.kind() {
            ErrorKind::UnexpectedEof => Error::Truncated,
            _ => Error::Corrupt,
        })
    };
    while filled < out.len() {
        match read(&mut decoder, &mut out[filled..])? {
            0 => return Err(Error::Length),
            n => filled += n,
        }
    }
    if read(&mut decoder, &mut [0u8; 1])? != 0 {
        return Err(Error::Length);
    }
    drop(decoder);
    if rest.is_empty() { Ok(()) } else { Err(Error::Trailing) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{Compression, write::GzEncoder};
    use std::io::Write;

    fn gzip(data: &[u8]) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
        encoder.write_all(data).unwrap();
        encoder.finish().unwrap()
    }

    fn sample() -> Vec<u8> {
        (0..100_000u32).flat_map(|i| (i % 977).to_le_bytes()).collect()
    }

    #[test]
    fn round_trip() {
        let data = sample();
        let packed = gzip(&data);
        assert_eq!(recorded_len(&packed), Ok(data.len()));
        let mut out = vec![0u8; data.len()];
        assert_eq!(decode(&packed, &mut out), Ok(()));
        assert_eq!(out, data);
    }

    #[test]
    fn empty_member() {
        let packed = gzip(&[]);
        assert_eq!(recorded_len(&packed), Ok(0));
        assert_eq!(decode(&packed, &mut []), Ok(()));
    }

    #[test]
    fn truncated() {
        let data = sample();
        let packed = gzip(&data);
        let mut out = vec![0u8; data.len()];
        for cut in [0, 10, MIN_MEMBER - 1, packed.len() / 2, packed.len() - 1] {
            assert_eq!(decode(&packed[..cut], &mut out), Err(Error::Truncated), "cut {cut}");
        }
        assert_eq!(recorded_len(&packed[..5]), Err(Error::Truncated));
    }

    #[test]
    fn corrupt() {
        let data = sample();
        let packed = gzip(&data);
        let mut out = vec![0u8; data.len()];
        let mut bad_magic = packed.clone();
        bad_magic[0] = 0;
        assert_eq!(recorded_len(&bad_magic), Err(Error::Corrupt));
        assert_eq!(decode(&bad_magic, &mut out), Err(Error::Corrupt));
        let mut bad_crc = packed.clone();
        let at = bad_crc.len() - 8;
        bad_crc[at] ^= 1;
        assert_eq!(decode(&bad_crc, &mut out), Err(Error::Corrupt));
        let mut bad_body = packed.clone();
        let at = bad_body.len() / 2;
        bad_body[at] ^= 0x55;
        assert!(matches!(
            decode(&bad_body, &mut out),
            Err(Error::Corrupt | Error::Truncated | Error::Length)
        ));
    }

    #[test]
    fn length() {
        let data = sample();
        let packed = gzip(&data);
        let mut longer = vec![0u8; data.len() + 4];
        assert_eq!(decode(&packed, &mut longer), Err(Error::Length));
        let mut shorter = vec![0u8; data.len() - 4];
        assert_eq!(decode(&packed, &mut shorter), Err(Error::Length));
    }

    #[test]
    fn trailing() {
        let data = sample();
        let mut packed = gzip(&data);
        packed.push(0);
        let mut out = vec![0u8; data.len()];
        assert_eq!(decode(&packed, &mut out), Err(Error::Trailing));
    }
}
