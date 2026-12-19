//! Bulk connection frames: a header and its payload.

use crate::abi::GufoTpBulkHeader;
use crate::error::{Error, Result};
use crate::wire::{Reader, Writer};

pub const HEADER_BYTES: usize = 48;
/// Rank 0's startup listing of a full disk tier: millions of 17-byte files.
pub const MAX_PAYLOAD_BYTES: usize = 64 << 20;

/// `TpBulkKind`; 2 and 3 answered transfers before protocol 24.
fn known_kind(kind: u32) -> bool {
    matches!(kind, 1 | 4 | 5 | 6 | 7 | 8 | 9)
}

pub fn encode(header: &GufoTpBulkHeader, payload: &[u8], out: &mut Writer) -> Result<()> {
    if !known_kind(header.kind)
        || header.is_private > 1
        || header.bytes != payload.len() as u64
        || payload.len() > MAX_PAYLOAD_BYTES
    {
        return Err(Error::invalid("TP bulk frame is invalid"));
    }
    out.reserve(HEADER_BYTES + payload.len())?;
    out.u32(header.kind);
    out.u32(header.state);
    out.u32(header.component);
    out.u32(header.is_private);
    out.u64(header.transfer);
    out.u64(header.first);
    out.u64(header.end);
    out.u64(header.bytes);
    out.bytes(payload);
    Ok(())
}

pub fn decode(frame: &[u8]) -> Result<(GufoTpBulkHeader, &[u8])> {
    let mut read = Reader::new(frame);
    let header = (|| {
        Some(GufoTpBulkHeader {
            kind: read.u32()?,
            state: read.u32()?,
            component: read.u32()?,
            is_private: read.u32()?,
            transfer: read.u64()?,
            first: read.u64()?,
            end: read.u64()?,
            bytes: read.u64()?,
        })
    })()
    .ok_or_else(|| Error::invalid("TP bulk frame is truncated"))?;
    if !known_kind(header.kind) || header.is_private > 1 || header.bytes != read.remaining() as u64
    {
        return Err(Error::invalid("TP bulk frame is invalid"));
    }
    Ok((header, read.take(read.remaining()).unwrap()))
}
