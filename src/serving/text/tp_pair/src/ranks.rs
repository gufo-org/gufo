//! Pairing a serving rank's three connections with its peer: the control
//! channel, the bulk connection, and the bootstrap of the tensor transport.

use crate::Result;
use crate::bulk::BulkSocket;
use crate::control::ControlChannel;
use crate::decision::{Choice, decide, name};
use crate::frame;
use crate::link::Link;
use crate::net::{Net, Owned, Socket};
use crate::pairing::{self, Hooks, Pairing, Settings, UnconnectedLink};
use gufo_tp_wire::abi::{GufoTpBulkHeader, GufoTpLinkInfo};
use gufo_tp_wire::bulk;
use gufo_tp_wire::error::Error;
use gufo_tp_wire::frame::{Kind, Opener, Sealer};
use gufo_tp_wire::handshake::Channel;
use gufo_tp_wire::transport::{self, Decision, Offer, Transport};
use std::cell::RefCell;
use std::sync::Arc;
use std::time::Duration;

/// The `--tp-*` options of one rank.
pub struct RankSettings<'a> {
    pub rank: u32,
    pub world_size: u32,
    /// Rank 0: `ADDR:PORT` to listen on, and on the two ports after it.
    pub bind: &'a [u8],
    /// Rank 1: rank 0's `HOST:PORT`.
    pub peer: &'a [u8],
    pub token: &'a [u8],
    pub transport: Option<Transport>,
    pub rdma_device: &'a [u8],
    pub pair_timeout: Duration,
    pub proof_timeout: Duration,
    pub send_timeout: Duration,
}

/// This rank's RDMA devices.
pub trait Devices {
    /// Adds the devices that have the TP port, or why they cannot be listed.
    fn list(&self, offer: &mut Offer);
    /// Selects a device pair for both ranks' offers.
    fn select(&self, rank0: &Offer, rank1: &Offer) -> Result<Choice>;
    /// `Hooks::prepare_rdma`.
    fn prepare_rdma(
        &self,
        device: &[u8],
        socket: Socket,
    ) -> Result<(GufoTpLinkInfo, Box<dyn UnconnectedLink>)>;
}

pub struct Ranks {
    pub control: Arc<ControlChannel>,
    /// The port of the control channel on rank 0.
    pub port: u16,
    pub bulk: BulkSocket,
    pub bootstrap: BulkSocket,
    pub decision: Decision,
}

/// Splits `HOST:PORT` (`[V6]:PORT` too); `None` when either part is missing.
pub fn split_address(text: &[u8]) -> Option<(&[u8], u16)> {
    let colon = text.iter().rposition(|&byte| byte == b':')?;
    let (host, digits) = (&text[..colon], &text[colon + 1..]);
    let host = host.strip_prefix(b"[").and_then(|host| host.strip_suffix(b"]")).unwrap_or(host);
    let mut port = 0u16;
    for digit in digits {
        let digit = digit.is_ascii_digit().then(|| u16::from(digit - b'0'))?;
        port = port.checked_mul(10)?.checked_add(digit)?;
    }
    (!host.is_empty() && port != 0).then_some((host, port))
}

/// Settles the transport on the control connection for all three.
struct Settling<'a> {
    options: &'a RankSettings<'a>,
    devices: &'a dyn Devices,
    decision: RefCell<Option<Decision>>,
}

fn send(link: &dyn Link, sealer: &mut Sealer, payload: &[u8]) -> Result<()> {
    let header = GufoTpBulkHeader {
        kind: transport::FRAME_KIND,
        bytes: payload.len() as u64,
        ..GufoTpBulkHeader::default()
    };
    let frame = sealer
        .seal(Kind::Bulk, 0, |out| bulk::encode(&header, payload, out))
        .map_err(|error| error.message().to_owned())?;
    link.send(&frame)
}

fn receive<T>(
    link: &dyn Link,
    opener: &mut Opener,
    decode: impl FnOnce(&[u8]) -> gufo_tp_wire::error::Result<T>,
) -> Result<T> {
    let mut body = Vec::new();
    frame::receive(link, opener, Kind::Bulk, bulk::HEADER_BYTES, &mut body)?;
    opener
        .open(&body, |payload, _| {
            let (header, payload) = bulk::decode(payload)?;
            if header.kind != transport::FRAME_KIND {
                return Err(Error::invalid("unexpected TP transport frame"));
            }
            decode(payload)
        })
        .map_err(|error| error.message().to_owned())
}

impl Settling<'_> {
    fn offer(&self) -> Offer {
        let mut offer = Offer {
            transport: self.options.transport,
            rdma_device: self.options.rdma_device.to_vec(),
            ..Offer::default()
        };
        // --tp-transport tcp needs no device; skip opening every verbs device.
        if offer.transport != Some(Transport::Tcp) {
            self.devices.list(&mut offer);
            // What the peer sees of this rank's devices is what counts here.
            offer.devices.truncate(transport::MAX_DEVICES);
            for device in &mut offer.devices {
                device.node_desc.truncate(transport::NAME_BYTES - 1);
            }
        }
        offer
    }

    /// Rank 0 receives rank 1's offer, decides and announces; rank 1 sends
    /// its offer and follows.
    fn exchange(
        &self,
        link: &dyn Link,
        sealer: &mut Sealer,
        opener: &mut Opener,
    ) -> Result<Decision> {
        let mine = self.offer();
        if self.options.rank == 0 {
            let theirs = receive(link, opener, transport::decode_offer)?;
            let decision = decide(&mine, &theirs, |zero, one| self.devices.select(zero, one));
            send(link, sealer, &transport::encode_decision(&decision))?;
            return Ok(decision);
        }
        send(link, sealer, &transport::encode_offer(&mine))?;
        let mut decision = receive(link, opener, transport::decode_decision)?;
        // Rank 0 already refused a conflicting --tp-transport; this rank
        // checks the answer against its own all the same.
        if let Some(given) = self.options.transport
            && !decision.failed
            && given != decision.transport
        {
            decision.failed = true;
            decision.text = format!(
                "TP rank 0 chose --tp-transport {}, this rank was given {}",
                name(decision.transport),
                name(given)
            )
            .into_bytes();
        }
        Ok(decision)
    }

    /// The device this rank uses, once the transport is RDMA.
    fn device(&self, decision: &Decision) -> Option<Vec<u8>> {
        (decision.transport == Transport::Rdma)
            .then(|| decision.rdma_device[self.options.rank as usize].clone())
    }
}

impl Hooks for Settling<'_> {
    fn settles(&self) -> bool {
        self.decision.borrow().is_none()
    }

    fn settle(
        &self,
        link: Box<dyn Link>,
        mut sealer: Sealer,
        mut opener: Opener,
    ) -> Result<(Option<Vec<u8>>, Sealer, Opener)> {
        let decision = self.exchange(&*link, &mut sealer, &mut opener)?;
        if decision.failed {
            return Err(String::from_utf8_lossy(&decision.text).into_owned());
        }
        let device = self.device(&decision);
        self.decision.replace(Some(decision));
        Ok((device, sealer, opener))
    }

    fn prepare_rdma(
        &self,
        device: &[u8],
        socket: Socket,
    ) -> Result<(GufoTpLinkInfo, Box<dyn UnconnectedLink>)> {
        self.devices.prepare_rdma(device, socket)
    }
}

pub fn bulk_socket(pairing: Pairing) -> BulkSocket {
    BulkSocket::new(pairing.link, pairing.sealer, pairing.opener)
}

/// Pairs this rank's three connections. Once the control connection proved
/// the token, rank 1 sends its offer over it and rank 0 decides the
/// transport; that connection and then the other two move to it.
pub fn pair_ranks(
    net: &'static dyn Net,
    options: &RankSettings,
    devices: &dyn Devices,
) -> Result<Ranks> {
    if options.rank >= options.world_size {
        return Err("--tp-rank must be below --tp-world-size".to_owned());
    }
    let listens = options.rank == 0;
    let address = split_address(if listens { options.bind } else { options.peer });
    let (host, port) = address.filter(|&(_, port)| port <= 65533).ok_or_else(|| {
        if listens {
            "--tp-bind needs ADDR:PORT, with PORT below 65534"
        } else {
            "--tp-peer needs HOST:PORT, with PORT below 65534"
        }
        .to_owned()
    })?;
    let hooks = Settling { options, devices, decision: RefCell::new(None) };
    let at = |offset: u16| Settings {
        bind_address: if listens { host } else { b"" },
        host: if listens { b"" } else { host },
        port: port + offset,
        token: options.token,
        pair_timeout: options.pair_timeout,
        proof_timeout: options.proof_timeout,
        send_timeout: options.send_timeout,
        // TCP until rank 0 decides over the proven control connection.
        rdma_device: hooks.decision.borrow().as_ref().and_then(|decision| hooks.device(decision)),
    };
    let channels = [
        (Channel::Control, "TP control channel"),
        (Channel::Bulk, "TP bulk connection"),
        (Channel::Bulk, "TP transport bootstrap"),
    ];
    // Listen on all three ports before accepting, so rank 1 never finds one
    // closed and backs off.
    let mut listeners = Vec::new();
    if listens {
        for offset in 0..3 {
            let listener = pairing::bind(net, &at(offset))
                .map_err(|error| format!("TP listen on port {} failed: {error}", port + offset))?;
            listeners.push(Owned::new(net, listener));
        }
        let bind = String::from_utf8_lossy(options.bind);
        net.info(&format!("event=tp_pair_waiting bind={bind}"));
    }
    let mut listeners = listeners.into_iter();
    let mut pair = |offset: u16| {
        let (channel, what) = channels[usize::from(offset)];
        let settings = at(offset);
        match listeners.next() {
            Some(listener) => pairing::accept(net, &settings, &hooks, channel, listener.hand_on()),
            None => pairing::connect(net, &settings, &hooks, channel),
        }
        .map_err(|error| format!("{what}: {error}"))
    };
    let control = pair(0)?;
    let port = control.port;
    let control =
        ControlChannel::new(net, options.rank, control.link, control.sealer, control.opener);
    let bulk = bulk_socket(pair(1)?);
    let bootstrap = bulk_socket(pair(2)?);
    drop(pair);
    let decision =
        hooks.decision.take().ok_or("TP control channel: the transport is not settled")?;
    let mut paired =
        format!("event=tp_paired rank={} transport={}", options.rank, name(decision.transport));
    if decision.transport == Transport::Rdma {
        let device = |rank: u32| String::from_utf8_lossy(&decision.rdma_device[rank as usize]);
        paired += &format!(
            " device={} peer_device={} by_cable={}",
            device(options.rank),
            device(1 - options.rank),
            u8::from(decision.by_cable)
        );
    } else {
        paired += &format!(" reason=\"{}\"", String::from_utf8_lossy(&decision.text));
    }
    net.info(&paired);
    Ok(Ranks { control: Arc::new(control), port, bulk, bootstrap, decision })
}
