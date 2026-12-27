//! Data URLs (RFC 2397) and their base64.

use std::borrow::Cow;

use gufo_base64::{Error as Base64, decoded_capacity};

use crate::{Budget, Error, GUFO_MEDIA_URL_MAX_BYTES, Kind, invalid};

/// The longest text whose decoded bytes can be within the limit.
const MAX_ENCODED: usize = GUFO_MEDIA_URL_MAX_BYTES.div_ceil(3) * 4;

/// The longest header, with the `data:` that `read` does not get.
const MAX_HEADER: usize = 256 - b"data:".len();

fn supported(kind: Kind) -> &'static [&'static str] {
    match kind {
        Kind::Image => &["image/png", "image/jpeg", "image/jpg", "image/webp"],
        Kind::Audio => {
            &["audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3", "audio/flac", "audio/ogg"]
        }
        Kind::Video => &["video/mp4", "video/webm", "video/x-matroska", "video/quicktime"],
    }
}

/// The bytes of a data URL; `rest` follows its `data:`.
///
/// The header is a media type, parameters and `;base64`, in any case. Clients
/// differ in case, `image/jpg` and parameters such as a file name; the decoder
/// tells the formats apart by their bytes anyway.
pub(crate) fn read(kind: Kind, rest: &[u8], budget: &mut Budget) -> Result<Vec<u8>, Error> {
    let comma = rest.iter().position(|&b| b == b',').filter(|&at| at <= MAX_HEADER);
    let Some(comma) = comma else {
        return invalid("image data URL has no data");
    };
    let header = rest[..comma].to_ascii_lowercase();
    if !header.ends_with(b";base64") {
        return invalid("image data URL must be base64-encoded");
    }
    let media = header.split(|&b| b == b';').next().unwrap_or_default();
    if !supported(kind).iter().any(|name| name.as_bytes() == media) {
        if kind != Kind::Image {
            return invalid("unsupported media data URL type");
        }
        let after = b"\" is not supported; use PNG, JPEG or WebP";
        return Err(Error::Invalid(Cow::Owned([b"image data URL type \"", media, after].concat())));
    }
    decode(&rest[comma + 1..], budget)
}

/// Decodes `text` and takes its bytes from `budget`.
pub(crate) fn decode(text: &[u8], budget: &mut Budget) -> Result<Vec<u8>, Error> {
    // The decoded size is checked before allocating, with the padding.
    let padding = text.iter().rev().take(2).take_while(|&&b| b == b'=').count();
    let capacity = decoded_capacity(text.len());
    if capacity.checked_sub(padding).is_none_or(|size| size > budget.remaining_bytes) {
        return invalid("request image byte budget exceeded");
    }
    if text.is_empty() || !text.len().is_multiple_of(4) || text.len() > MAX_ENCODED {
        return invalid("invalid or oversized base64 image");
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(capacity).map_err(|_| Error::NoMemory)?;
    bytes.resize(capacity, 0);
    match gufo_base64::decode(text, true, GUFO_MEDIA_URL_MAX_BYTES, &mut bytes) {
        Ok(size) => {
            bytes.truncate(size);
            budget.remaining_bytes -= size;
            Ok(bytes)
        }
        Err(Base64::Padding) => invalid("invalid base64 image padding"),
        Err(Base64::NonCanonical) => invalid("noncanonical base64 image"),
        Err(Base64::TooLong) => invalid("image exceeds encoded byte limit"),
        Err(Base64::Length | Base64::AfterPadding | Base64::Character) => {
            invalid("invalid base64 image character")
        }
    }
}
