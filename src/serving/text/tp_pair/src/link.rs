//! A paired connection's byte stream, and the TCP connection as one.

use crate::Result;
use crate::net::{Failure, Net, Socket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// One thread may send while another receives; `shut_down` may come from any
/// thread and fails both directions.
pub trait Link: Send + Sync {
    /// Sends all of `bytes`, waiting at most the link's send timeout.
    fn send(&self, bytes: &[u8]) -> Result<()>;
    /// Fills `bytes`.
    fn receive(&self, bytes: &mut [u8]) -> Result<()>;
    /// Receives at least `least` bytes, and more of `bytes` only when they
    /// are already there; returns how many.
    fn receive_some(&self, bytes: &mut [u8], least: usize) -> Result<usize> {
        self.receive(&mut bytes[..least])?;
        Ok(least)
    }
    /// Bounds each later receive; zero waits without a limit.
    fn set_receive_timeout(&self, timeout: Duration);
    fn shut_down(&self);
    /// Waits until the peer has every byte sent, before an orderly end; false
    /// when it does not within `timeout`. The kernel delivers what a TCP
    /// connection sent after it closes.
    fn drain(&self, _timeout: Duration) -> bool {
        true
    }
    /// The TCP connection that reports a lost peer.
    fn watch_socket(&self) -> Socket;
    /// Every send so far completed; false once one failed part way, which
    /// leaves the peer reading a cut frame.
    fn intact(&self) -> bool;
}

/// A timeout for a socket call, which takes at most 2^30 milliseconds.
pub fn milliseconds(duration: Duration) -> i32 {
    duration.as_nanos().div_ceil(1_000_000).min(1 << 30) as i32
}

pub struct TcpLink {
    net: &'static dyn Net,
    socket: Socket,
    owned: bool,
    shut: AtomicBool,
    broken: AtomicBool,
}

impl TcpLink {
    /// `owned`: close the socket with the link; a borrowed socket is only
    /// read and written. The send timeout bounds each call, so a peer that
    /// stops reading fails the sender instead of blocking it.
    pub fn new(net: &'static dyn Net, socket: Socket, send_timeout: Duration, owned: bool) -> Self {
        net.set_timeouts(socket, milliseconds(send_timeout));
        net.set_receive_timeout(socket, 0);
        Self { net, socket, owned, shut: AtomicBool::new(false), broken: AtomicBool::new(false) }
    }
}

impl Link for TcpLink {
    fn send(&self, mut bytes: &[u8]) -> Result<()> {
        while !bytes.is_empty() {
            let error = if self.shut.load(Ordering::Acquire) {
                "TP connection is shut down".to_owned()
            } else {
                match self.net.send(self.socket, bytes) {
                    Ok(sent) if sent > 0 => {
                        bytes = &bytes[sent..];
                        continue;
                    }
                    Err(Failure::Interrupted) => continue,
                    Err(Failure::TimedOut) => {
                        "TP send timed out: the peer stopped reading".to_owned()
                    }
                    _ => self.net.error_text("TP send"),
                }
            };
            self.broken.store(true, Ordering::Release);
            return Err(error);
        }
        Ok(())
    }

    fn receive(&self, bytes: &mut [u8]) -> Result<()> {
        self.receive_some(bytes, bytes.len()).map(|_| ())
    }

    fn receive_some(&self, bytes: &mut [u8], least: usize) -> Result<usize> {
        let mut filled = 0;
        while filled < least {
            match self.net.receive(self.socket, &mut bytes[filled..]) {
                Ok(0) => return Err("TP peer closed the connection".to_owned()),
                Ok(received) => filled += received,
                Err(Failure::Interrupted) if !self.shut.load(Ordering::Acquire) => {}
                Err(Failure::TimedOut) => return Err("TP receive timed out".to_owned()),
                Err(_) => return Err(self.net.error_text("TP receive")),
            }
        }
        Ok(filled)
    }

    fn set_receive_timeout(&self, timeout: Duration) {
        self.net.set_receive_timeout(self.socket, milliseconds(timeout));
    }

    fn shut_down(&self) {
        if !self.shut.swap(true, Ordering::AcqRel) {
            self.net.shut_down(self.socket);
        }
    }

    fn watch_socket(&self) -> Socket {
        self.socket
    }

    fn intact(&self) -> bool {
        !self.broken.load(Ordering::Acquire)
    }
}

impl Drop for TcpLink {
    fn drop(&mut self) {
        if self.owned {
            self.shut_down();
            self.net.close(self.socket);
        }
    }
}
