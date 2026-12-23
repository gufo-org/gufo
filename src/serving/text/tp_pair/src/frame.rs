//! Reading one frame from a link.

use crate::Result;
use crate::link::Link;
use gufo_tp_wire::frame::{HEADER_BYTES, Header, Kind, Opener, TAG_BYTES};

/// The largest `smallest` a caller passes to `receive`.
const MAX_SMALLEST: usize = 256;

/// Buffers beyond this are freed once their frame is consumed.
pub const KEPT_BYTES: usize = 16 << 20;

/// Receives the next frame, which must be of `kind`, and leaves its payload
/// and tag in `body`; open them with `Opener::body`.
///
/// `smallest` is the size of the kind's smallest payload. The first receive
/// asks for a frame of that size, so a small frame takes one call and no call
/// reads into the frame behind it. A payload below `smallest` cannot be
/// decoded, so its reader ends the connection there.
pub fn receive(
    link: &dyn Link,
    opener: &mut Opener,
    kind: Kind,
    smallest: usize,
    body: &mut Vec<u8>,
) -> Result<Header> {
    let text = |error: gufo_tp_wire::error::Error| error.message().to_owned();
    opener.expects_header().map_err(text)?;
    let mut first = [0u8; HEADER_BYTES + TAG_BYTES + MAX_SMALLEST];
    let first = &mut first[..HEADER_BYTES + TAG_BYTES + smallest];
    let received = link.receive_some(first, HEADER_BYTES)?;
    let (header, early) = first[..received].split_at(HEADER_BYTES);
    let (header, bytes) = opener.header(header, kind).map_err(text)?;
    // Only growth is zeroed: the receive overwrites the rest.
    if body.len() < bytes {
        if body.try_reserve_exact(bytes - body.len()).is_err() {
            return Err(format!("TP frame of {bytes} bytes does not fit in memory"));
        }
        body.resize(bytes, 0);
    } else {
        body.truncate(bytes);
    }
    let early = &early[..early.len().min(bytes)];
    body[..early.len()].copy_from_slice(early);
    link.receive(&mut body[early.len()..])?;
    Ok(header)
}
