//! Proving the token over a new connection, all of it by one deadline.

use crate::Result;
use crate::link::milliseconds;
use crate::net::{Failure, Net, Socket};
use gufo_tp_wire::error::Error;
use gufo_tp_wire::frame::{Opener, Sealer};
use gufo_tp_wire::handshake::{Channel, HELLO_BYTES, Handshake, NONCE_BYTES, PROOF_BYTES};
use std::time::{Duration, Instant};

/// The connection while the ranks prove the token: raw bytes. The socket
/// timeout is set to the time left before every call, so a peer that trickles
/// its bytes cannot stretch the deadline.
pub struct Bounded<'a> {
    pub net: &'a dyn Net,
    pub socket: Socket,
    pub deadline: Instant,
    /// The last failure was the deadline passing (not a refusal).
    pub timed_out: bool,
    /// Rank 1: rank 0's hello arrived, so rank 0 is working on this
    /// connection and a new one would race it.
    pub answered: bool,
}

impl<'a> Bounded<'a> {
    pub fn new(net: &'a dyn Net, socket: Socket, deadline: Instant) -> Self {
        Self { net, socket, deadline, timed_out: false, answered: false }
    }

    fn late<T>(&mut self) -> Result<T> {
        self.timed_out = true;
        Err("TP peer did not answer in time".to_owned())
    }

    fn fail<T>(&mut self, failure: Failure, operation: &str) -> Result<T> {
        if failure == Failure::TimedOut {
            return self.late();
        }
        self.timed_out = false;
        Err(self.net.error_text(operation))
    }

    /// Bounds the next call to the time left.
    fn arm(&mut self) -> Result<()> {
        let left = self.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return self.late();
        }
        self.net.set_timeouts(self.socket, milliseconds(left));
        Ok(())
    }

    pub fn send(&mut self, mut bytes: &[u8]) -> Result<()> {
        while !bytes.is_empty() {
            self.arm()?;
            match self.net.send(self.socket, bytes) {
                Ok(0) => return self.fail(Failure::Other, "TP send"),
                Ok(sent) => bytes = &bytes[sent..],
                Err(Failure::Interrupted) => {}
                Err(failure) => return self.fail(failure, "TP send"),
            }
        }
        Ok(())
    }

    pub fn receive(&mut self, bytes: &mut [u8]) -> Result<()> {
        let mut filled = 0;
        while filled < bytes.len() {
            self.arm()?;
            match self.net.receive(self.socket, &mut bytes[filled..]) {
                Ok(0) => return Err("TP peer closed the connection".to_owned()),
                Ok(received) => filled += received,
                Err(Failure::Interrupted) => {}
                Err(failure) => return self.fail(failure, "TP receive"),
            }
        }
        Ok(())
    }
}

/// Rank 1 waits its turn at rank 0, so once rank 0 answered, the connection
/// gets `timeout` from there, up to `cap`.
#[derive(Clone, Copy)]
pub struct Extension {
    pub timeout: Duration,
    pub cap: Instant,
}

fn refused(error: Error) -> String {
    format!("TP pairing: {}", error.message())
}

/// Proves the token in both directions; rank 0 answers only a peer that
/// proved it first.
pub fn prove(
    io: &mut Bounded,
    channel: Channel,
    rank: u8,
    token: &[u8],
    extension: Extension,
) -> Result<(Sealer, Opener)> {
    let mut nonce = [0u8; NONCE_BYTES];
    if !io.net.random(&mut nonce) {
        return Err("TP nonce generation failed".to_owned());
    }
    let mut handshake =
        Handshake::new(channel, rank, token, nonce).map_err(|error| error.message().to_owned())?;
    let mut hello = [0u8; HELLO_BYTES];
    let mut proof = [0u8; PROOF_BYTES];
    if rank == 1 {
        io.send(&handshake.hello())?;
        io.receive(&mut hello)?;
        io.answered = true;
        io.deadline = io.deadline.max((Instant::now() + extension.timeout).min(extension.cap));
        handshake.peer_hello(&hello).map_err(refused)?;
        io.send(&handshake.proof().map_err(refused)?)?;
        if let Err(closed) = io.receive(&mut proof) {
            return Err(if io.timed_out {
                closed
            } else {
                format!(
                    "TP rank 0 refused this rank's token ({closed}): both ranks need the same token"
                )
            });
        }
        handshake.check_proof(&proof).map_err(refused)?;
    } else {
        io.receive(&mut hello)?;
        handshake.peer_hello(&hello).map_err(refused)?;
        io.send(&handshake.hello())?;
        io.receive(&mut proof)?;
        handshake.check_proof(&proof).map_err(refused)?;
        io.send(&handshake.proof().map_err(refused)?)?;
    }
    handshake.finish().map_err(refused)
}
