//! Incremental SHA-256 (FIPS 180-4) over RustCrypto `sha2`, which uses the
//! CPU's SHA extensions when it has them.

use sha2::Digest;

/// The state was already finished; it cannot be updated or finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Finished;

/// An incremental SHA-256 hasher that finishes once. A clone digests a prefix
/// while the original continues; a clone of a finished hasher is finished.
#[derive(Clone)]
pub struct Sha256 {
    state: Option<sha2::Sha256>,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: Some(sha2::Sha256::new()),
        }
    }

    pub fn update(&mut self, bytes: &[u8]) -> Result<(), Finished> {
        self.state.as_mut().ok_or(Finished)?.update(bytes);
        Ok(())
    }

    /// Returns the digest of everything hashed so far and consumes the state.
    pub fn finish(&mut self) -> Result<[u8; 32], Finished> {
        Ok(self.state.take().ok_or(Finished)?.finalize().into())
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
