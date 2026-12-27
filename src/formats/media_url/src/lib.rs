//! Reads the bytes behind an image, audio or video URL of a request: a base64
//! data URL, or a download from a public HTTPS address, within the request's
//! byte and time budget. The messages reach API clients.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod address;
mod data;
mod download;
mod ffi;
#[cfg(test)]
mod tests;

use std::borrow::Cow;

pub use address::is_public;

/// The most bytes one URL can yield.
pub const GUFO_MEDIA_URL_MAX_BYTES: usize = 20 * 1024 * 1024;

/// What a URL is read as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Image,
    Audio,
    Video,
}

/// `GufoMediaUrlBudget`: what the request may still read.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    /// False refuses every URL before it is looked at.
    pub accepts_images: bool,
    /// Reduced by downloaded bytes as they arrive, also when the download then
    /// fails.
    pub remaining_bytes: usize,
    /// Until the request's deadline; 0 or less is past it.
    pub remaining_ms: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The client's URL is refused or its download failed. The message can
    /// quote a media type, which need not be UTF-8.
    Invalid(Cow<'static, [u8]>),
    /// A bug, not a refused or unreachable URL.
    Internal,
    NoMemory,
}

fn invalid<T>(message: &'static str) -> Result<T, Error> {
    Err(Error::Invalid(Cow::Borrowed(message.as_bytes())))
}

/// Whether a download may connect to an address, in network order.
type Allow<'a> = &'a dyn Fn(&[u8]) -> bool;

/// The bytes of `url`, connecting to public addresses only.
pub fn read(kind: Kind, url: &[u8], budget: &mut Budget) -> Result<Vec<u8>, Error> {
    read_from(kind, url, budget, &is_public)
}

/// `read` with the addresses a download may connect to.
fn read_from(kind: Kind, url: &[u8], budget: &mut Budget, allow: Allow) -> Result<Vec<u8>, Error> {
    if !budget.accepts_images {
        return invalid("model does not support image input");
    }
    let millis = u64::try_from(budget.remaining_ms).unwrap_or(0);
    if budget.remaining_bytes == 0 || millis == 0 {
        return invalid("request image byte or time budget exceeded");
    }
    if let Some(rest) = url.strip_prefix(b"data:") {
        return data::read(kind, rest, budget);
    }
    let has_scheme = [&b"https://"[..], b"http://", b"file:"].iter().any(|s| url.starts_with(s));
    if kind != Kind::Image && !has_scheme {
        // Audio and video may come as plain base64. The strict decoder rejects
        // paths and bad padding.
        return data::decode(url, budget);
    }
    download::fetch(url, budget, millis, allow)
}
