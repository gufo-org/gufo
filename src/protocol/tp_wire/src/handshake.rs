//! Pairing two ranks that hold the same token, without sending it.
//!
//! The connecting rank (rank 1) and the listening rank (rank 0) exchange
//! hellos that carry fresh 32-byte nonces. Rank 1 then proves the token with
//! HMAC-SHA256 over the channel, its rank and both nonces. Rank 0 answers with
//! its own proof only after checking rank 1's, and closes the connection
//! otherwise, so a stranger that connects to rank 0 learns nothing it could
//! test token guesses against. Both proofs name the sender's rank, so one
//! cannot be reflected back as the other's.
//!
//! Rank 1's proof, like everything else here, crosses the link in clear: an
//! eavesdropper, or an impostor rank 1 connects to, can test guesses against
//! it offline. The token must therefore be random (at least 32 bytes from a
//! secure source), never a passphrase; the length bound cannot check that.
//!
//! Both ranks then derive a session key from the token and both nonces, and
//! one frame key per sending rank from it: every frame after the handshake
//! carries a tag under its sender's key (see `frame`).

use crate::error::{Error, Result};
use crate::frame::{Opener, Sealer};
use gufo_crypto::hmac::{HmacKey, TAG_BYTES, equal_constant_time};

pub const NONCE_BYTES: usize = 32;
pub const HELLO_BYTES: usize = 40;
pub const PROOF_BYTES: usize = TAG_BYTES;
/// A token must carry at least 128 bits even as hexadecimal text.
pub const MIN_TOKEN_BYTES: usize = 32;
pub const MAX_TOKEN_BYTES: usize = 4096;
/// Bumped with every change to the handshake, framing or a payload layout.
pub const VERSION: u16 = 26;
const HELLO_MAGIC: u32 = 0x3148_5054; // "TPH1"

/// Which connection of a pair: each has its own session key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    Control = 1,
    Bulk = 2,
}

impl Channel {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::Control),
            2 => Some(Self::Bulk),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Bulk => "bulk",
        }
    }
}

pub struct Handshake {
    channel: Channel,
    rank: u8,
    token: HmacKey,
    nonce: [u8; NONCE_BYTES],
    peer_nonce: Option<[u8; NONCE_BYTES]>,
    peer_proven: bool,
}

impl Handshake {
    /// `nonce` must be fresh random bytes for this connection.
    pub fn new(channel: Channel, rank: u8, token: &[u8], nonce: [u8; NONCE_BYTES]) -> Result<Self> {
        if rank > 1 {
            return Err(Error::invalid("TP rank must be 0 or 1"));
        }
        if token.len() < MIN_TOKEN_BYTES || token.len() > MAX_TOKEN_BYTES {
            return Err(Error::Invalid(format!(
                "TP token must be {MIN_TOKEN_BYTES} to {MAX_TOKEN_BYTES} bytes, got {}",
                token.len()
            )));
        }
        Ok(Self {
            channel,
            rank,
            token: HmacKey::new(token),
            nonce,
            peer_nonce: None,
            peer_proven: false,
        })
    }

    pub fn hello(&self) -> [u8; HELLO_BYTES] {
        let mut hello = [0u8; HELLO_BYTES];
        hello[0..4].copy_from_slice(&HELLO_MAGIC.to_le_bytes());
        hello[4..6].copy_from_slice(&VERSION.to_le_bytes());
        hello[6] = self.channel as u8;
        hello[7] = self.rank;
        hello[8..].copy_from_slice(&self.nonce);
        hello
    }

    /// Checks the peer's hello and keeps its nonce.
    pub fn peer_hello(&mut self, hello: &[u8]) -> Result<()> {
        if self.peer_nonce.is_some() {
            return Err(Error::State("TP handshake already has the peer's hello"));
        }
        if hello.len() != HELLO_BYTES
            || u32::from_le_bytes(hello[0..4].try_into().unwrap()) != HELLO_MAGIC
        {
            return Err(Error::invalid("TP peer is not a Gufo TP rank"));
        }
        let version = u16::from_le_bytes(hello[4..6].try_into().unwrap());
        if version != VERSION {
            return Err(Error::Invalid(format!(
                "TP protocol version {VERSION} here, {version} on the peer: run the same Gufo on both ranks"
            )));
        }
        if hello[6] != self.channel as u8 {
            return Err(Error::Invalid(format!(
                "TP peer connected to the {} port from its {} channel",
                self.channel.name(),
                Channel::from_u8(hello[6]).map_or("unknown", Channel::name)
            )));
        }
        if hello[7] != 1 - self.rank {
            return Err(Error::Invalid(format!("TP peer is rank {}, as is this rank", hello[7])));
        }
        self.peer_nonce = Some(hello[8..].try_into().unwrap());
        Ok(())
    }

    fn nonces(&self) -> Result<([u8; NONCE_BYTES], [u8; NONCE_BYTES])> {
        let peer = self.peer_nonce.ok_or(Error::State("TP handshake has no peer hello yet"))?;
        Ok(if self.rank == 0 { (self.nonce, peer) } else { (peer, self.nonce) })
    }

    fn proof_of(&self, sender: u8) -> Result<[u8; PROOF_BYTES]> {
        let (rank0, rank1) = self.nonces()?;
        let context =
            [VERSION.to_le_bytes()[0], VERSION.to_le_bytes()[1], self.channel as u8, sender];
        Ok(self.token.tag(&[b"gufo tp2 proof", &context, &rank0, &rank1]))
    }

    /// This rank's proof of the token. Rank 0 sends it only after
    /// `check_proof` accepted rank 1's.
    pub fn proof(&self) -> Result<[u8; PROOF_BYTES]> {
        if self.rank == 0 && !self.peer_proven {
            return Err(Error::State("TP rank 0 proves the token only to a proven peer"));
        }
        self.proof_of(self.rank)
    }

    pub fn check_proof(&mut self, proof: &[u8]) -> Result<()> {
        let expected = self.proof_of(1 - self.rank)?;
        if !equal_constant_time(proof, &expected) {
            return Err(Error::Authentication("TP peer does not hold the token"));
        }
        self.peer_proven = true;
        Ok(())
    }

    /// The frame sealer and opener of the paired channel.
    pub fn finish(&self) -> Result<(Sealer, Opener)> {
        if !self.peer_proven {
            return Err(Error::State("TP handshake has not proven the peer"));
        }
        let (rank0, rank1) = self.nonces()?;
        let context = [VERSION.to_le_bytes()[0], VERSION.to_le_bytes()[1], self.channel as u8];
        let session =
            HmacKey::new(&self.token.tag(&[b"gufo tp2 session", &context, &rank0, &rank1]));
        let key = |sender: u8| HmacKey::new(&session.tag(&[b"gufo tp2 frames", &[sender]]));
        Ok((Sealer::new(key(self.rank)), Opener::new(key(1 - self.rank))))
    }
}
