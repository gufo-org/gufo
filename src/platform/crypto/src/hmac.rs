//! HMAC-SHA256 (RFC 2104) on the crate's SHA-256, and a comparison whose time
//! does not depend on where two tags first differ.

use sha2::Digest;

const BLOCK_BYTES: usize = 64;
pub const TAG_BYTES: usize = 32;

/// A key prepared once: the inner and outer hash states after their padded
/// key block, so each tag costs two digests of the message and no key work.
#[derive(Clone)]
pub struct HmacKey {
    inner: sha2::Sha256,
    outer: sha2::Sha256,
}

impl HmacKey {
    /// Keys longer than a block are hashed first, as RFC 2104 requires.
    pub fn new(key: &[u8]) -> Self {
        let mut block = [0u8; BLOCK_BYTES];
        if key.len() > BLOCK_BYTES {
            block[..TAG_BYTES].copy_from_slice(&sha2::Sha256::digest(key));
        } else {
            block[..key.len()].copy_from_slice(key);
        }
        let pad = |byte: u8| {
            let mut state = sha2::Sha256::new();
            let padded: [u8; BLOCK_BYTES] = std::array::from_fn(|at| block[at] ^ byte);
            state.update(padded);
            state
        };
        Self { inner: pad(0x36), outer: pad(0x5c) }
    }

    /// Starts a tag over a message given in pieces.
    pub fn start(&self) -> Hmac {
        Hmac { inner: self.inner.clone(), outer: self.outer.clone() }
    }

    /// The tag of the concatenation of `parts`.
    pub fn tag(&self, parts: &[&[u8]]) -> [u8; TAG_BYTES] {
        let mut mac = self.start();
        for part in parts {
            mac.update(part);
        }
        mac.finish()
    }
}

/// One tag in progress.
pub struct Hmac {
    inner: sha2::Sha256,
    outer: sha2::Sha256,
}

impl Hmac {
    pub fn update(&mut self, bytes: &[u8]) {
        self.inner.update(bytes);
    }

    pub fn finish(self) -> [u8; TAG_BYTES] {
        let mut outer = self.outer;
        outer.update(self.inner.finalize());
        outer.finalize().into()
    }
}

/// Whether `a` and `b` hold the same bytes, reading every byte of both when
/// their lengths match, so the time taken does not reveal a matching prefix.
pub fn equal_constant_time(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let difference = a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y));
    std::hint::black_box(difference) == 0
}

#[cfg(test)]
mod tests;
