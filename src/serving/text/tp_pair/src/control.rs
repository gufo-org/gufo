//! The ordered control channel: requests and instructions from rank 0,
//! responses from rank 1, once both ranks compared their configurations.

use crate::Result;
use crate::frame::{self, KEPT_BYTES};
use crate::link::Link;
use crate::mismatch::mismatch;
use crate::net::Net;
use crate::turn::Turns;
use crate::watch::Watch;
use gufo_tp_wire::abi::GufoTpConfig;
use gufo_tp_wire::command::{self, Command};
use gufo_tp_wire::config;
use gufo_tp_wire::error::Error;
use gufo_tp_wire::frame::{Kind, Opener, Sealer};
use gufo_tp_wire::response::{self, Response};
use gufo_tp_wire::wire::Writer;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::Duration;

/// How long the goodbye may take to arrive.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(1);
const CLOSED: &str = "TP control channel is closed";
const COMMAND_ROLE: &str = "TP control command role is invalid";
const RESPONSE_ROLE: &str = "TP control response role is invalid";

struct Receiver {
    opener: Opener,
    body: Vec<u8>,
}

/// What the ranks agreed on in the handshake.
#[derive(Clone, Copy)]
pub struct Agreement {
    max_context: usize,
    /// The narrower of the ranks' decode widths; zero for no limit.
    pub decode_rows: u32,
}

/// Receives have no timeout once the ranks agreed: a worker waits for its
/// next command, and rank 0 for its next response, as long as the server
/// stays idle. Each send is bounded by the link's send timeout.
pub struct ControlChannel {
    net: &'static dyn Net,
    rank: u32,
    link: Box<dyn Link>,
    sender: Turns<Sealer>,
    receiver: Turns<Receiver>,
    agreement: OnceLock<Agreement>,
    watch: Mutex<Option<Watch>>,
}

impl ControlChannel {
    pub fn new(
        net: &'static dyn Net,
        rank: u32,
        link: Box<dyn Link>,
        sealer: Sealer,
        opener: Opener,
    ) -> Self {
        Self {
            net,
            rank,
            link,
            sender: Turns::new(sealer),
            receiver: Turns::new(Receiver { opener, body: Vec::new() }),
            agreement: OnceLock::new(),
            watch: Mutex::new(None),
        }
    }

    pub fn rank(&self) -> u32 {
        self.rank
    }

    /// Calls `on_lost` once, from a thread of its own, if the peer goes away
    /// before this rank begins the handshake. Does nothing when a watch
    /// already ran or the ranks agreed.
    pub fn watch_peer(&self, on_lost: impl FnOnce(String) + Send + 'static) -> Result<()> {
        let mut watch = self.watch.lock().unwrap_or_else(PoisonError::into_inner);
        if watch.is_none() && self.agreement.get().is_none() {
            *watch = Some(Watch::start(self.net, self.link.watch_socket(), on_lost)?);
        }
        Ok(())
    }

    fn stop_watch(&self) {
        let watch = self.watch.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(watch) = watch {
            watch.stop();
        }
    }

    /// Exchanges and compares both ranks' configurations. The peer may still
    /// load its model: its configuration must arrive within `timeout`, or
    /// the connection is shut down.
    pub fn handshake(&self, mine: &GufoTpConfig, timeout: Duration) -> Result<Agreement> {
        // The exchange reports a lost peer itself, with the reason.
        self.stop_watch();
        if mine.world_size != 2
            || mine.rank != self.rank
            || mine.rank > 1
            || mine.max_context == 0
            || mine.prefill_chunk_tokens == 0
            || mine.sessions == 0
            || self.agreement.get().is_some()
            || (mine.use_mtp != 0 && mine.max_draft_tokens == 0)
        {
            return Err("TP control configuration is invalid".to_owned());
        }
        let peer = self.exchange(mine, timeout)?;
        if let Some(mismatch) = mismatch(mine, &peer) {
            return Err(format!("TP control configuration mismatch: {mismatch}"));
        }
        let decode_rows = if mine.decode_rows == 0 || peer.decode_rows == 0 {
            mine.decode_rows.max(peer.decode_rows)
        } else {
            mine.decode_rows.min(peer.decode_rows)
        };
        let agreement = Agreement { max_context: mine.max_context as usize, decode_rows };
        Ok(*self.agreement.get_or_init(|| agreement))
    }

    fn exchange(&self, mine: &GufoTpConfig, timeout: Duration) -> Result<GufoTpConfig> {
        let shut = |_| "TP connection is shut down".to_owned();
        let mut sealer = self.sender.take().map_err(shut)?;
        let mut turn = self.receiver.take().map_err(shut)?;
        let Receiver { opener, body } = &mut *turn;
        let expired = AtomicBool::new(false);
        let received = thread::scope(|scope| {
            let (done, finished) = channel::<()>();
            let expired = &expired;
            let bound = move || {
                if finished.recv_timeout(timeout) == Err(RecvTimeoutError::Timeout) {
                    expired.store(true, Ordering::Release);
                    self.link.shut_down();
                }
            };
            thread::Builder::new()
                .spawn_scoped(scope, bound)
                .map_err(|error| format!("TP handshake cannot start: {error}"))?;
            let received = (|| {
                let frame = sealer
                    .seal(Kind::Hello, 0, |out| config::encode(mine, out))
                    .map_err(|error| error.message().to_owned())?;
                self.link.send(&frame)?;
                frame::receive(&*self.link, opener, Kind::Hello, config::BYTES, body)
            })();
            drop(done);
            received
        });
        if expired.load(Ordering::Acquire) {
            return Err(format!(
                "the peer's TP configuration did not arrive within {} ms (it may still be loading)",
                timeout.as_millis()
            ));
        }
        received?;
        opener
            .open(body, |payload, header| match header.sequence {
                0 => config::decode(payload),
                _ => Err(Error::invalid("TP control hello sequence is invalid")),
            })
            .map_err(|error| format!("TP control configuration: {}", error.message()))
    }

    /// What the ranks agreed on, for a call that `rank` makes.
    fn agreed(&self, rank: u32, error: &str) -> Result<Agreement> {
        match self.agreement.get() {
            Some(agreement) if self.rank == rank => Ok(*agreement),
            _ => Err(error.to_owned()),
        }
    }

    /// Whether this rank may send a command with `prompt_tokens` tokens.
    pub fn check_command(&self, prompt_tokens: usize) -> Result<()> {
        if prompt_tokens > self.agreed(0, COMMAND_ROLE)?.max_context {
            return Err("TP control command exceeds the negotiated context".to_owned());
        }
        Ok(())
    }

    pub fn send_command(&self, command: &Command) -> Result<()> {
        self.check_command(command.prompt_tokens.len())?;
        self.send(Kind::Command, command.sequence, |out| command::encode(command, out))?;
        if command.kind == command::KIND_GOODBYE {
            // The last command: this rank exits next, and rank 1 must still
            // get it.
            self.link.drain(DRAIN_TIMEOUT);
        }
        Ok(())
    }

    pub fn send_response(&self, response: &Response) -> Result<()> {
        self.agreed(1, RESPONSE_ROLE)?;
        self.send(Kind::Response, response.sequence, |out| response::encode(response, out))
    }

    fn send(
        &self,
        kind: Kind,
        sequence: u64,
        encode: impl FnOnce(&mut Writer) -> gufo_tp_wire::error::Result<()>,
    ) -> Result<()> {
        let mut sealer = self.sender.take().map_err(|_| CLOSED.to_owned())?;
        let frame =
            sealer.seal(kind, sequence, encode).map_err(|error| error.message().to_owned())?;
        self.link.send(&frame).map_err(|error| {
            if self.link.intact() {
                return error;
            }
            // A frame cut part way leaves the peer reading garbage: nothing
            // may follow it on this channel.
            self.interrupt();
            error + " (TP control channel closed)"
        })
    }

    /// Hands the next command to `deliver`. A command it does not take ends
    /// the channel, with an empty error: the caller knows why.
    pub fn receive_command(&self, deliver: impl FnOnce(&Command) -> bool) -> Result<()> {
        let agreement = self.agreed(1, COMMAND_ROLE)?;
        self.receive(Kind::Command, command::SMALLEST_BYTES, |payload, sequence| {
            let command = command::decode(payload, sequence)?;
            if command.prompt_tokens.len() > agreement.max_context {
                // The peer broke the agreement, not the protocol: the channel
                // goes on.
                return Ok(Err("TP control command exceeds the negotiated context".to_owned()));
            }
            if deliver(&command) { Ok(Ok(())) } else { Err(Error::invalid("")) }
        })
    }

    /// As `receive_command`, for the next response.
    pub fn receive_response(&self, deliver: impl FnOnce(&Response) -> bool) -> Result<()> {
        self.agreed(0, RESPONSE_ROLE)?;
        self.receive(Kind::Response, response::SMALLEST_BYTES, |payload, sequence| {
            let response = response::decode(payload, sequence)?;
            if deliver(&response) { Ok(Ok(())) } else { Err(Error::invalid("")) }
        })
    }

    fn receive(
        &self,
        kind: Kind,
        smallest: usize,
        open: impl FnOnce(&[u8], u64) -> gufo_tp_wire::error::Result<Result<()>>,
    ) -> Result<()> {
        let mut turn = self.receiver.take().map_err(|_| CLOSED.to_owned())?;
        let Receiver { opener, body } = &mut *turn;
        frame::receive(&*self.link, opener, kind, smallest, body)?;
        let opened = opener.open(body, |payload, header| open(payload, header.sequence));
        // A request with images can carry a gigabyte.
        if body.capacity() > KEPT_BYTES {
            *body = Vec::new();
        }
        opened.map_err(|error| error.message().to_owned())?
    }

    /// Ends the channel, from any thread: every wait and later call fails.
    pub fn interrupt(&self) {
        self.sender.close();
        self.receiver.close();
        self.link.shut_down();
    }

    #[cfg(test)]
    pub fn senders(&self) -> usize {
        self.sender.callers()
    }

    #[cfg(test)]
    pub fn receivers(&self) -> usize {
        self.receiver.callers()
    }

    /// As after a handshake.
    #[cfg(test)]
    pub fn agree(&self, max_context: usize) {
        self.agreement.get_or_init(|| Agreement { max_context, decode_rows: 0 });
    }
}

impl Drop for ControlChannel {
    fn drop(&mut self) {
        self.stop_watch();
        self.interrupt();
    }
}
