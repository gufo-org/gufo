//! Frames after the handshake: a fixed header, the payload, and a tag.
//!
//! The tag is HMAC-SHA256 under the sending rank's frame key over the frame's
//! position in its direction (a counter both ranks keep, never sent), the
//! header and the payload. A changed, injected, replayed, reordered or dropped
//! frame therefore fails its tag, and the channel refuses every frame after
//! it. A connection that ends cleanly right after a frame looks like an
//! ordinary close: the request/response protocol notices the missing answer.
//!
//! Frames are authenticated, not encrypted: prompts, generated tokens and
//! cache contents cross the link in clear, so it must run on a network both
//! hosts trust (a direct cable, or a private route).

use crate::error::{Error, Result};
use crate::wire::Writer;
use gufo_crypto::hmac::{HmacKey, equal_constant_time};

pub use gufo_crypto::hmac::TAG_BYTES;

pub const HEADER_BYTES: usize = 24;
const FRAME_MAGIC: u32 = 0x3146_5054; // "TPF1"

/// What a frame carries; each kind has its own size bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Each rank's configuration, once.
    Hello = 1,
    /// A request or an instruction, rank 0 to rank 1.
    Command = 2,
    /// A result or an acknowledgement, rank 1 to rank 0.
    Response = 3,
    /// A bulk connection frame.
    Bulk = 4,
    /// The receive queue of a link that leaves the bootstrap connection.
    Link = 5,
}

impl Kind {
    pub fn from_u16(value: u16) -> Option<Self> {
        Some(match value {
            1 => Self::Hello,
            2 => Self::Command,
            3 => Self::Response,
            4 => Self::Bulk,
            5 => Self::Link,
            _ => return None,
        })
    }

    /// The largest payload of the kind: a request carries its images' pixels
    /// (up to 16 images of up to 16 MP), a response up to 2^20 tokens and a
    /// 1 MiB error, a bulk frame rank 0's whole disk-tier listing.
    pub fn max_payload(self) -> usize {
        match self {
            Self::Hello | Self::Link => 256,
            Self::Command => 1 << 30,
            Self::Response => 8 << 20,
            Self::Bulk => crate::bulk::MAX_PAYLOAD_BYTES + crate::bulk::HEADER_BYTES,
        }
    }
}

/// A frame's header fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub kind: Kind,
    pub length: u32,
    pub sequence: u64,
}

impl Header {
    fn encode(&self) -> [u8; HEADER_BYTES] {
        let mut out = [0u8; HEADER_BYTES];
        out[0..4].copy_from_slice(&FRAME_MAGIC.to_le_bytes());
        out[4..6].copy_from_slice(&(self.kind as u16).to_le_bytes());
        out[8..12].copy_from_slice(&self.length.to_le_bytes());
        out[16..24].copy_from_slice(&self.sequence.to_le_bytes());
        out
    }

    /// Checks the header's fixed fields and bounds: nothing it reports is
    /// authenticated until the frame's tag is checked.
    fn decode(bytes: &[u8], expected: Kind) -> Result<Self> {
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        if bytes.len() != HEADER_BYTES
            || word(0) != FRAME_MAGIC
            || word(12) != 0
            || bytes[6..8] != [0, 0]
        {
            return Err(Error::invalid("TP frame header is invalid"));
        }
        let kind = Kind::from_u16(u16::from_le_bytes([bytes[4], bytes[5]]));
        if kind != Some(expected) {
            return Err(Error::invalid("TP frame is not of the kind expected here"));
        }
        let length = word(8);
        if length as usize > expected.max_payload() {
            return Err(Error::invalid("TP frame length is invalid"));
        }
        Ok(Self {
            kind: expected,
            length,
            sequence: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        })
    }
}

fn tag(
    key: &HmacKey,
    counter: u64,
    header: &[u8; HEADER_BYTES],
    payload: &[u8],
) -> [u8; TAG_BYTES] {
    key.tag(&[&counter.to_le_bytes(), header, payload])
}

/// Seals this rank's frames, in order.
pub struct Sealer {
    key: HmacKey,
    counter: u64,
}

impl Sealer {
    pub(crate) fn new(key: HmacKey) -> Self {
        Self { key, counter: 0 }
    }

    /// The whole frame: header, the payload `encode` appends, and tag. The
    /// payload is written in place, so a large request is not copied.
    pub fn seal(
        &mut self,
        kind: Kind,
        sequence: u64,
        encode: impl FnOnce(&mut Writer) -> Result<()>,
    ) -> Result<Vec<u8>> {
        let mut frame = Writer::with_capacity(HEADER_BYTES + TAG_BYTES)?;
        frame.bytes(&[0; HEADER_BYTES]);
        encode(&mut frame)?;
        let length = frame.0.len() - HEADER_BYTES;
        if length > kind.max_payload() {
            return Err(Error::invalid("TP frame is too large"));
        }
        let header = Header { kind, length: length as u32, sequence }.encode();
        frame.0[..HEADER_BYTES].copy_from_slice(&header);
        let tag = tag(&self.key, self.counter, &header, &frame.0[HEADER_BYTES..]);
        frame.reserve(TAG_BYTES)?;
        frame.bytes(&tag);
        self.counter += 1;
        Ok(frame.0)
    }
}

/// Opens the peer's frames, in order. After one failure every later call
/// fails.
pub struct Opener {
    key: HmacKey,
    counter: u64,
    header: Option<([u8; HEADER_BYTES], Header)>,
    failed: bool,
    lost: bool,
}

impl Opener {
    pub(crate) fn new(key: HmacKey) -> Self {
        Self { key, counter: 0, header: None, failed: false, lost: false }
    }

    fn fail<T>(&mut self, error: Error) -> Result<T> {
        self.failed = true;
        Err(error)
    }

    /// Reads a frame's header; returns it and how many bytes follow (payload
    /// and tag).
    pub fn header(&mut self, bytes: &[u8], expected: Kind) -> Result<(Header, usize)> {
        if self.failed || self.header.is_some() {
            return self.fail(Error::State("TP channel refused an earlier frame"));
        }
        match Header::decode(bytes, expected) {
            Ok(header) => {
                self.header = Some((bytes.try_into().unwrap(), header));
                Ok((header, header.length as usize + TAG_BYTES))
            }
            Err(error) => {
                self.lost = true;
                self.fail(error)
            }
        }
    }

    /// Fails once a header was refused: where the next frame starts is
    /// unknown, so nothing more can be read.
    pub fn expects_header(&self) -> Result<()> {
        if self.lost {
            return Err(Error::State("TP channel refused an earlier frame"));
        }
        Ok(())
    }

    /// Checks the tag of the frame whose header came last, and returns its
    /// payload.
    pub fn body<'a>(&mut self, body: &'a [u8]) -> Result<(Header, &'a [u8])> {
        let Some((raw, header)) = self.header.take() else {
            return self.fail(Error::State("TP frame body without its header"));
        };
        if self.failed || body.len() != header.length as usize + TAG_BYTES {
            return self.fail(Error::State("TP frame body does not match its header"));
        }
        let (payload, received) = body.split_at(header.length as usize);
        if !equal_constant_time(received, &tag(&self.key, self.counter, &raw, payload)) {
            return self.fail(Error::Authentication("TP frame failed its integrity check"));
        }
        self.counter += 1;
        Ok((header, payload))
    }

    /// Checks the tag like `body` and decodes the payload with `decode`. The
    /// counter has moved past the frame, so the channel ends unless the
    /// payload decodes, also when `decode` panics.
    pub fn open<T>(
        &mut self,
        body: &[u8],
        decode: impl FnOnce(&[u8], Header) -> Result<T>,
    ) -> Result<T> {
        let (header, payload) = self.body(body)?;
        self.failed = true;
        let decoded = decode(payload, header)?;
        self.failed = false;
        Ok(decoded)
    }

    /// Ends the channel after a payload that passed its tag but not decoding.
    pub fn refuse(&mut self) {
        self.failed = true;
    }
}
