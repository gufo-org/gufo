//! Pairing: rank 0 listens until a connection proves the token, rank 1
//! connects until rank 0 answers; then the connection moves to its transport.

use crate::Result;
use crate::frame;
use crate::link::{Link, TcpLink, milliseconds};
use crate::net::{NO_SOCKET, Net, Owned, Socket, Wait};
use crate::proof::{Bounded, Extension, prove};
use gufo_tp_wire::abi::GufoTpLinkInfo;
use gufo_tp_wire::frame::{Kind, Opener, Sealer};
use gufo_tp_wire::handshake::{Channel, MAX_TOKEN_BYTES, MIN_TOKEN_BYTES};
use gufo_tp_wire::link as link_info;
use std::time::{Duration, Instant};

/// Where and how one connection of the pair is made.
pub struct Settings<'a> {
    pub bind_address: &'a [u8],
    pub host: &'a [u8],
    pub port: u16,
    pub token: &'a [u8],
    /// Rank 0 waits this long for rank 1; rank 1 retries this long.
    pub pair_timeout: Duration,
    /// Each connection finishes its proof within this.
    pub proof_timeout: Duration,
    /// Bounds each send once paired.
    pub send_timeout: Duration,
    /// The connection moves to RDMA on this device; `None` keeps it on TCP.
    pub rdma_device: Option<Vec<u8>>,
}

/// An RDMA link whose queue pair is not connected yet.
pub trait UnconnectedLink {
    fn connect(self: Box<Self>, peer: &GufoTpLinkInfo) -> Result<Box<dyn Link>>;
}

/// What the owner of the connection adds to pairing.
pub trait Hooks {
    /// Runs once on the proven connection, under its frame keys, before the
    /// connection moves to the RDMA device it returns, or stays on TCP.
    fn settle(
        &self,
        link: Box<dyn Link>,
        sealer: Sealer,
        opener: Opener,
    ) -> Result<(Option<Vec<u8>>, Sealer, Opener)>;
    /// Whether `settle` does anything.
    fn settles(&self) -> bool;
    /// Makes this rank's half of the RDMA link, which owns `socket` from the
    /// call on, also when it fails.
    fn prepare_rdma(
        &self,
        device: &[u8],
        socket: Socket,
    ) -> Result<(GufoTpLinkInfo, Box<dyn UnconnectedLink>)>;
}

pub struct Pairing {
    pub link: Box<dyn Link>,
    pub sealer: Sealer,
    pub opener: Opener,
    /// The port rank 0 listened on (useful with port 0).
    pub port: u16,
}

fn check(token: &[u8], rdma_device: Option<&[u8]>) -> Result<()> {
    if !(MIN_TOKEN_BYTES..=MAX_TOKEN_BYTES).contains(&token.len()) {
        return Err(format!(
            "TP token must be {MIN_TOKEN_BYTES} to {MAX_TOKEN_BYTES} bytes, not {}",
            token.len()
        ));
    }
    if rdma_device.is_some_and(<[u8]>::is_empty) {
        return Err("TP RDMA transport needs a device".to_owned());
    }
    Ok(())
}

/// Rank 0's listener, on the settings' address and port.
pub fn bind(net: &dyn Net, settings: &Settings) -> Result<Socket> {
    check(settings.token, settings.rdma_device.as_deref())?;
    if settings.bind_address.is_empty() {
        return Err("TP rank 0 needs an address to listen on".to_owned());
    }
    net.listen(settings.bind_address, settings.port, 8)
}

/// Rank 0: accepts connections until one proves the token, closing every
/// other one. Closes `listener` on return.
pub fn accept(
    net: &'static dyn Net,
    settings: &Settings,
    hooks: &dyn Hooks,
    channel: Channel,
    listener: Socket,
) -> Result<Pairing> {
    let listener = Owned::new(net, listener);
    let port = net.local_port(listener.get());
    let deadline = Instant::now() + settings.pair_timeout;
    let mut last_refusal = String::new();
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            let mut error = "TP rank 1 did not pair within the timeout".to_owned();
            if !last_refusal.is_empty() {
                error += &format!(" (last refused connection: {last_refusal})");
            }
            return Err(error);
        }
        match net.wait_readable(listener.get(), milliseconds(left)) {
            Wait::TimedOut => continue,
            Wait::Failed => return Err(net.error_text("TP accept")),
            Wait::Ready => {}
        }
        let socket = net.accept(listener.get());
        if socket == NO_SOCKET {
            // Reset before it was accepted, or out of descriptors: the latter
            // keeps the listener readable, so pause instead of spinning.
            std::thread::sleep(Duration::from_millis(10));
            continue;
        }
        let socket = Owned::new(net, socket);
        net.configure(socket.get());
        // A connection that does not prove the token in time is dropped; the
        // next one gets its own chance. The whole proof shares one deadline.
        let proof_deadline = deadline.min(Instant::now() + settings.proof_timeout);
        let mut io = Bounded::new(net, socket.get(), proof_deadline);
        let extension = Extension { timeout: Duration::ZERO, cap: proof_deadline };
        match prove(&mut io, channel, 0, settings.token, extension) {
            Ok(session) => return establish(net, settings, hooks, 0, socket, session, port),
            Err(refusal) => {
                net.warn(&format!("event=tp_pairing_refused reason=\"{refusal}\""));
                last_refusal = refusal;
            }
        }
    }
}

/// Rank 1: connects to the settings' host and port and proves the token.
pub fn connect(
    net: &'static dyn Net,
    settings: &Settings,
    hooks: &dyn Hooks,
    channel: Channel,
) -> Result<Pairing> {
    check(settings.token, settings.rdma_device.as_deref())?;
    if settings.host.is_empty() {
        return Err("TP rank 1 needs rank 0's address".to_owned());
    }
    let deadline = Instant::now() + settings.pair_timeout;
    loop {
        let socket = loop {
            match net.connect(settings.host, settings.port, 1000) {
                Ok(socket) => break Owned::new(net, socket),
                Err(failure) if Instant::now() >= deadline => {
                    return Err(format!("TP rank 0 is not reachable: {failure}"));
                }
                Err(_) => std::thread::sleep(Duration::from_millis(100)),
            }
        };
        net.configure(socket.get());
        // Rank 0 proves one connection at a time, each for up to the proof
        // timeout, so this one may wait behind strangers; when rank 0 has not
        // started on it in time, connect again until the pairing deadline.
        // Once rank 0 answered, a timeout or a refused token fails at once.
        let first = deadline.min(Instant::now() + settings.proof_timeout * 3);
        let mut io = Bounded::new(net, socket.get(), first);
        let extension = Extension { timeout: settings.proof_timeout, cap: deadline };
        match prove(&mut io, channel, 1, settings.token, extension) {
            Ok(session) => return establish(net, settings, hooks, 1, socket, session, 0),
            Err(_) if io.timed_out && !io.answered && Instant::now() < deadline => {}
            Err(error) => return Err(error),
        }
    }
}

/// Moves a proven connection onto its transport.
fn establish(
    net: &'static dyn Net,
    settings: &Settings,
    hooks: &dyn Hooks,
    rank: u8,
    socket: Owned,
    (mut sealer, mut opener): (Sealer, Opener),
    port: u16,
) -> Result<Pairing> {
    let borrowed = |socket: Socket| {
        let link = TcpLink::new(net, socket, settings.proof_timeout, false);
        link.set_receive_timeout(settings.proof_timeout);
        link
    };
    let mut device = settings.rdma_device.clone();
    if hooks.settles() {
        (device, sealer, opener) =
            hooks.settle(Box::new(borrowed(socket.get())), sealer, opener)?;
        check(settings.token, device.as_deref())?;
    }
    let Some(device) = device else {
        let link = Box::new(TcpLink::new(net, socket.hand_on(), settings.send_timeout, true));
        return Ok(Pairing { link, sealer, opener, port });
    };
    // Each rank describes its receive queue over the proven TCP connection,
    // under the session's frame keys, then both connect their queue pairs and
    // meet once more over TCP so neither sends before the other can receive.
    let socket = socket.hand_on();
    let (local, unconnected) = hooks.prepare_rdma(&device, socket)?;
    let bootstrap = borrowed(socket);
    let mut send = || {
        let frame = sealer.seal(Kind::Link, 0, |out| link_info::encode(&local, out));
        bootstrap.send(&frame.map_err(|error| error.message().to_owned())?)
    };
    let mut receive = || {
        let mut body = Vec::new();
        frame::receive(&bootstrap, &mut opener, Kind::Link, 0, &mut body)?;
        let opened = opener.open(&body, |payload, _| link_info::decode(payload));
        opened.map_err(|error| format!("TP RDMA link: {}", error.message()))
    };
    let exchanged = if rank == 0 {
        receive().and_then(|peer| send().map(|()| peer))
    } else {
        send().and_then(|()| receive())
    };
    let peer = exchanged.map_err(|error| error + " (RDMA link setup)")?;
    let link = unconnected.connect(&peer)?;
    let mut io = Bounded::new(net, socket, Instant::now() + settings.proof_timeout);
    let mut ready = [1u8];
    io.send(&ready)?;
    io.receive(&mut ready)?;
    link.set_receive_timeout(settings.proof_timeout);
    stage(&*link, rank).map_err(|error| error + " (first RDMA messages)")?;
    link.set_receive_timeout(Duration::ZERO);
    Ok(Pairing { link, sealer, opener, port })
}

/// Longer than a page for every cable, and not a whole number of pages: the
/// driver copies such a message through a buffer of each cable.
const STAGED_BYTES: usize = (64 << 10) - 32;

/// Sends one long message each way before the ranks load. The USB4 driver
/// allocates 2 MiB of contiguous memory per cable and direction for the first
/// message that needs it, and keeps it. A rank that streams experts fills its
/// memory, so a first long prompt would find none and break the connection.
fn stage(link: &dyn Link, rank: u8) -> Result<()> {
    let mut bytes = vec![0u8; STAGED_BYTES];
    if rank == 0 {
        link.receive(&mut bytes)?;
        link.send(&bytes)
    } else {
        link.send(&bytes)?;
        link.receive(&mut bytes)
    }
}
