//! The second connection of a pair, next to the control channel: completions
//! of stashes and loads, and rank 0's releases.

use crate::Result;
use crate::frame::{self, KEPT_BYTES};
use crate::link::Link;
use crate::net::Socket;
use crate::turn::Turns;
use gufo_tp_wire::abi::GufoTpBulkHeader;
use gufo_tp_wire::bulk;
use gufo_tp_wire::frame::{Kind, Opener, Sealer};
use std::time::Duration;

struct Received {
    opener: Opener,
    /// The current frame's body, with its payload at `next..end`. The tag is
    /// checked before any of it is handed out.
    body: Vec<u8>,
    next: usize,
    end: usize,
}

impl Received {
    fn drop_body(&mut self) {
        (self.next, self.end) = (0, 0);
        if self.body.capacity() > KEPT_BYTES {
            self.body = Vec::new();
        }
    }
}

/// One thread may send while another receives; sends go out in the order
/// their callers came.
pub struct BulkSocket {
    link: Box<dyn Link>,
    sender: Turns<Sealer>,
    receiver: Turns<Received>,
}

impl BulkSocket {
    pub fn new(link: Box<dyn Link>, sealer: Sealer, opener: Opener) -> Self {
        let received = Received { opener, body: Vec::new(), next: 0, end: 0 };
        Self { link, sender: Turns::new(sealer), receiver: Turns::new(received) }
    }

    /// Sends a header and its payload as one frame. A send that fails part
    /// way closes the connection: the peer would read the next frame from
    /// inside the cut one.
    pub fn send(&self, header: &GufoTpBulkHeader, payload: &[u8]) -> Result<()> {
        if header.bytes != payload.len() as u64 {
            return Err("TP bulk header size does not match its payload".to_owned());
        }
        let mut sealer = self.sender.take().map_err(|_| "TP connection is shut down".to_owned())?;
        let frame = sealer
            .seal(Kind::Bulk, 0, |out| bulk::encode(header, payload, out))
            .map_err(|error| error.message().to_owned())?;
        let sent = self.link.send(&frame);
        if sent.is_err() && !self.link.intact() {
            self.shut_down();
        }
        sent
    }

    /// Waits for the next frame and checks it before reporting its header.
    pub fn receive_header(&self) -> Result<GufoTpBulkHeader> {
        let mut turn = self.receiver.take().map_err(|_| "TP connection is shut down".to_owned())?;
        let received = &mut *turn;
        if received.next != received.end {
            self.shut_down();
            return Err("TP bulk payload was not consumed".to_owned());
        }
        frame::receive(
            &*self.link,
            &mut received.opener,
            Kind::Bulk,
            bulk::HEADER_BYTES,
            &mut received.body,
        )?;
        let opened = received.opener.open(&received.body, |payload, _| {
            bulk::decode(payload).map(|(header, payload)| (header, payload.len()))
        });
        match opened {
            Ok((header, bytes)) => {
                received.next = bulk::HEADER_BYTES;
                received.end = bulk::HEADER_BYTES + bytes;
                Ok(header)
            }
            Err(error) => {
                received.drop_body();
                self.shut_down();
                Err(format!("TP bulk frame: {}", error.message()))
            }
        }
    }

    /// Hands out the frame's payload, all of it in one or several calls.
    pub fn receive_payload(&self, out: &mut [u8]) -> Result<()> {
        let mut turn = self.receiver.take().map_err(|_| "TP connection is shut down".to_owned())?;
        let received = &mut *turn;
        if out.len() > received.end - received.next {
            return Err("TP bulk payload read past the frame".to_owned());
        }
        if out.is_empty() {
            return Ok(());
        }
        out.copy_from_slice(&received.body[received.next..received.next + out.len()]);
        received.next += out.len();
        if received.next == received.end {
            received.drop_body();
        }
        Ok(())
    }

    /// Bounds each later receive; zero waits without a limit.
    pub fn set_receive_timeout(&self, timeout: Duration) {
        self.link.set_receive_timeout(timeout);
    }

    /// The TCP connection that reports a lost peer.
    pub fn watch_socket(&self) -> Socket {
        self.link.watch_socket()
    }

    /// Waits until the peer has every frame sent, before an orderly end.
    pub fn drain(&self, timeout: Duration) -> bool {
        self.link.drain(timeout)
    }

    /// Wakes both directions. Frames that arrived before stay readable, so
    /// only the senders' turns close: a receiver sees the end of the stream.
    pub fn shut_down(&self) {
        self.sender.close();
        self.link.shut_down();
    }

    #[cfg(test)]
    pub fn senders(&self) -> usize {
        self.sender.callers()
    }
}
