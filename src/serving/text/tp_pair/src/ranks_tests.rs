//! Both ranks through `pair_ranks`, over loopback and a stand-in RDMA link.

use crate::Result;
use crate::decision::Choice;
use crate::link::{Link, TcpLink, milliseconds};
use crate::net::{Failure, NO_SOCKET, Net, Socket, Wait};
use crate::pairing::UnconnectedLink;
use crate::ranks::{Devices, RankSettings, Ranks, pair_ranks, split_address};
use gufo_tp_wire::abi::GufoTpLinkInfo;
use gufo_tp_wire::transport::{Device, NAME_BYTES, Offer, Transport};
use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, LazyLock, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const SECOND: Duration = Duration::from_secs(1);

/// Where the listener of each of the tests' ports really listens. The system
/// picks those ports, so nothing can take one before its rank listens on it.
static LISTENING: LazyLock<Mutex<HashMap<u16, SocketAddr>>> = LazyLock::new(Mutex::default);

/// The standard library's sockets, and the information that was logged.
#[derive(Default)]
struct Loopback {
    streams: Mutex<HashMap<Socket, Arc<TcpStream>>>,
    listeners: Mutex<HashMap<Socket, Arc<TcpListener>>>,
    log: Mutex<Vec<String>>,
}

impl Loopback {
    fn stream(&self, socket: Socket) -> Arc<TcpStream> {
        self.streams.lock().unwrap()[&socket].clone()
    }
    fn listener(&self, socket: Socket) -> Arc<TcpListener> {
        self.listeners.lock().unwrap()[&socket].clone()
    }
    fn add(&self, stream: TcpStream) -> Socket {
        let mut streams = self.streams.lock().unwrap();
        let socket = 1000 + streams.len() as Socket;
        streams.insert(socket, Arc::new(stream));
        socket
    }
}

fn limit(milliseconds: i32) -> Option<Duration> {
    (milliseconds > 0).then(|| Duration::from_millis(milliseconds as u64))
}

fn failure(error: std::io::Error) -> Failure {
    match error.kind() {
        ErrorKind::Interrupted => Failure::Interrupted,
        ErrorKind::WouldBlock | ErrorKind::TimedOut => Failure::TimedOut,
        _ => Failure::Other,
    }
}

impl Net for Loopback {
    fn send(&self, socket: Socket, bytes: &[u8]) -> std::result::Result<usize, Failure> {
        (&*self.stream(socket)).write(bytes).map_err(failure)
    }
    fn receive(&self, socket: Socket, bytes: &mut [u8]) -> std::result::Result<usize, Failure> {
        (&*self.stream(socket)).read(bytes).map_err(failure)
    }
    fn error_text(&self, operation: &str) -> String {
        operation.to_owned()
    }
    fn set_timeouts(&self, socket: Socket, milliseconds: i32) {
        let stream = self.stream(socket);
        stream.set_write_timeout(limit(milliseconds)).expect("timeout");
        stream.set_read_timeout(limit(milliseconds)).expect("timeout");
    }
    fn set_receive_timeout(&self, socket: Socket, milliseconds: i32) {
        self.stream(socket).set_read_timeout(limit(milliseconds)).expect("timeout");
    }
    fn shut_down(&self, socket: Socket) {
        let _ = self.stream(socket).shutdown(Shutdown::Both);
    }
    fn close(&self, socket: Socket) {
        if self.listeners.lock().unwrap().remove(&socket).is_none() {
            self.shut_down(socket);
        } else {
            LISTENING.lock().unwrap().remove(&(socket as u16));
        }
    }
    fn listen(&self, _: &[u8], port: u16, _: i32) -> Result<Socket> {
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|error| error.to_string())?;
        listener.set_nonblocking(true).expect("listener");
        LISTENING.lock().unwrap().insert(port, listener.local_addr().expect("address"));
        self.listeners.lock().unwrap().insert(port.into(), Arc::new(listener));
        Ok(port.into())
    }
    fn local_port(&self, listener: Socket) -> u16 {
        listener as u16
    }
    fn wait_readable(&self, socket: Socket, milliseconds: i32) -> Wait {
        // Only listeners are waited for: a pending connection shows in accept.
        thread::sleep(Duration::from_millis(5).min(limit(milliseconds).unwrap_or(SECOND)));
        let _ = self.listener(socket);
        Wait::Ready
    }
    fn peer_closed(&self, _: Socket, _: i32) -> Option<String> {
        None
    }
    fn accept(&self, listener: Socket) -> Socket {
        self.listener(listener).accept().map_or(NO_SOCKET, |(stream, _)| {
            stream.set_nonblocking(false).expect("stream");
            self.add(stream)
        })
    }
    fn connect(&self, _: &[u8], port: u16, _: i32) -> Result<Socket> {
        // Refused here: Windows takes two seconds to refuse a closed port.
        let address = LISTENING.lock().unwrap().get(&port).copied().ok_or("not listening")?;
        let stream = TcpStream::connect(address).map_err(|error| error.to_string())?;
        Ok(self.add(stream))
    }
    fn configure(&self, _: Socket) {}
    fn random(&self, bytes: &mut [u8]) -> bool {
        bytes.fill(9);
        true
    }
    fn warn(&self, _: &str) {}
    fn info(&self, message: &str) {
        self.log.lock().unwrap().push(message.to_owned());
    }
}

/// Where a rank stops answering, until the other rank gave up.
#[derive(Clone, Copy, PartialEq)]
enum Phase {
    List,
    Prepare,
    Connect,
}

struct Stall {
    phase: Phase,
    given_up: Mutex<Receiver<()>>,
}

impl Stall {
    /// Bounded, so that a rank which waits for ever fails its test.
    fn at(stall: &Option<Arc<Self>>, phase: Phase) {
        if let Some(stall) = stall.as_ref().filter(|stall| stall.phase == phase) {
            let _ = stall.given_up.lock().unwrap().recv_timeout(10 * SECOND);
        }
    }
}

/// Stands in for the RDMA link: the TCP connection itself.
struct Direct(TcpLink, Option<Arc<Stall>>);

impl UnconnectedLink for Direct {
    fn connect(self: Box<Self>, _: &GufoTpLinkInfo) -> Result<Box<dyn Link>> {
        Stall::at(&self.1, Phase::Connect);
        Ok(Box::new(self.0))
    }
}

/// A rank with one device, and what it was asked.
struct Rank {
    net: &'static Loopback,
    name: &'static str,
    description: Vec<u8>,
    offers: Mutex<Vec<[Vec<Device>; 2]>>,
    prepared: Mutex<Vec<Vec<u8>>>,
    stall: Option<Arc<Stall>>,
}

impl Devices for Rank {
    fn list(&self, offer: &mut Offer) {
        Stall::at(&self.stall, Phase::List);
        offer.devices = vec![Device {
            name: self.name.into(),
            node_desc: self.description.clone(),
            active: true,
        }];
    }
    fn select(&self, rank0: &Offer, rank1: &Offer) -> Result<Choice> {
        self.offers.lock().unwrap().push([rank0.devices.clone(), rank1.devices.clone()]);
        let device = [rank0, rank1].map(|offer| offer.devices[0].name.clone());
        Ok(Choice { device, by_cable: true })
    }
    fn prepare_rdma(
        &self,
        device: &[u8],
        socket: Socket,
    ) -> Result<(GufoTpLinkInfo, Box<dyn UnconnectedLink>)> {
        self.prepared.lock().unwrap().push(device.to_vec());
        Stall::at(&self.stall, Phase::Prepare);
        let info = GufoTpLinkInfo {
            gid: [1; 16],
            qp_number: 1,
            slots: 16,
            slot_bytes: 65536,
            mtu: 5,
            credit_address: 8,
            credit_key: 1,
            ..GufoTpLinkInfo::default()
        };
        Ok((
            info,
            Box::new(Direct(TcpLink::new(self.net, socket, SECOND, true), self.stall.clone())),
        ))
    }
}

/// The first of three ports that no other test uses.
fn port() -> u16 {
    static NEXT: AtomicU16 = AtomicU16::new(20000);
    NEXT.fetch_add(3, Ordering::Relaxed)
}

#[test]
fn addresses_split_into_host_and_port() {
    for (text, host, port) in [
        ("192.0.2.1:29600", "192.0.2.1", 29600),
        ("[2001:db8::1]:1", "2001:db8::1", 1),
        ("peer.example:65535", "peer.example", 65535),
        ("host:1", "host", 1),
        ("host:65535", "host", 65535),
        ("host:00080", "host", 80),
        ("[::1]:80", "::1", 80),
        ("::1:80", "::1", 80),
        ("a:b:80", "a:b", 80),
        ("[host:80", "[host", 80),
        ("]:80", "]", 80),
    ] {
        assert_eq!(split_address(text.as_bytes()), Some((host.as_bytes(), port)), "{text}");
    }
    for bad in [
        "",
        "192.0.2.1",
        "192.0.2.1:",
        ":29600",
        "192.0.2.1:0",
        "192.0.2.1:65536",
        "192.0.2.1:99999999999",
        "192.0.2.1:29a",
        "192.0.2.1:-1",
        "[]:29600",
        "host:65536",
        "host:0",
        "host:",
        ":80",
        "host",
        "[]:80",
        "[::1]",
        "host:8 0",
        "host:+80",
        "host:-1",
        "host:99999999999999999999",
    ] {
        assert_eq!(split_address(bad.as_bytes()), None, "{bad}");
    }
}

#[test]
fn ranks_move_all_connections_to_the_devices_rank_0_chose() {
    assert_eq!(milliseconds(SECOND), 1000);
    let address = format!("127.0.0.1:{}", port());
    let ranks =
        [("left0", vec![b'l'; 100]), ("right0", b"right".to_vec())].map(|(name, description)| {
            Rank {
                net: Box::leak(Box::default()),
                name,
                description,
                offers: Mutex::default(),
                prepared: Mutex::default(),
                stall: None,
            }
        });
    let pair = |rank: usize| -> Result<Ranks> {
        let address = address.as_bytes();
        let options = RankSettings {
            rank: rank as u32,
            world_size: 2,
            bind: if rank == 0 { address } else { b"" },
            peer: if rank == 0 { b"" } else { address },
            token: &[7; 32],
            transport: None,
            rdma_device: b"",
            pair_timeout: 10 * SECOND,
            proof_timeout: 5 * SECOND,
            send_timeout: 5 * SECOND,
        };
        pair_ranks(ranks[rank].net, &options, &ranks[rank])
    };
    let started = Instant::now();
    let paired = thread::scope(|scope| {
        let other = scope.spawn(|| pair(1));
        [pair(0), other.join().expect("rank 1")]
    });
    let elapsed = started.elapsed();
    let errors = [&paired[0], &paired[1]].map(|rank| rank.as_ref().err());
    assert_eq!(errors, [None, None], "after {elapsed:?}");
    assert!(elapsed < 10 * SECOND, "{elapsed:?}");
    for (rank, (own, peer)) in [("left0", "right0"), ("right0", "left0")].into_iter().enumerate() {
        let decision = &paired[rank].as_ref().map_err(String::clone).expect("paired").decision;
        assert_eq!(decision.transport, Transport::Rdma);
        assert_eq!(decision.rdma_device, [b"left0".to_vec(), b"right0".to_vec()]);
        assert_eq!(*ranks[rank].prepared.lock().unwrap(), vec![own.as_bytes().to_vec(); 3]);
        let line = format!(
            "event=tp_paired rank={rank} transport=rdma device={own} peer_device={peer} by_cable=1"
        );
        assert_eq!(ranks[rank].net.log.lock().unwrap().last(), Some(&line));
    }
    // Rank 0 chose from its own description as cut for the peer.
    let offers = ranks[0].offers.lock().unwrap();
    assert_eq!(offers.len(), 1);
    assert_eq!(offers[0][0][0].node_desc, vec![b'l'; NAME_BYTES - 1]);
    assert_eq!(offers[0][1][0].node_desc, b"right");
    assert!(ranks[1].offers.lock().unwrap().is_empty());
}

/// Rank 0's error when rank 1 stalls in `phase`.
fn stalled(address: &str, phase: Phase) -> Option<String> {
    let (give_up, given_up) = channel();
    let stall = Arc::new(Stall { phase, given_up: Mutex::new(given_up) });
    let ranks = [("left0", None), ("right0", Some(stall))].map(|(name, stall)| Rank {
        net: Box::leak(Box::default()),
        name,
        description: Vec::new(),
        offers: Mutex::default(),
        prepared: Mutex::default(),
        stall,
    });
    let pair = |rank: usize| {
        let address = address.as_bytes();
        let options = RankSettings {
            rank: rank as u32,
            world_size: 2,
            bind: if rank == 0 { address } else { b"" },
            peer: if rank == 0 { b"" } else { address },
            token: &[7; 32],
            transport: None,
            rdma_device: b"",
            // Rank 1 may get past the stall and then look for its next
            // connection.
            pair_timeout: if rank == 0 { 10 * SECOND } else { SECOND },
            proof_timeout: SECOND,
            send_timeout: 5 * SECOND,
        };
        pair_ranks(ranks[rank].net, &options, &ranks[rank]).err()
    };
    thread::scope(|scope| {
        scope.spawn(|| pair(1));
        let error = pair(0);
        let _ = give_up.send(());
        error
    })
}

#[test]
fn a_peer_that_stalls_after_its_proof_is_given_up() {
    let phases = [
        (Phase::List, "TP control channel: TP receive timed out"),
        (Phase::Prepare, "TP control channel: TP receive timed out (RDMA link setup)"),
        (Phase::Connect, "TP control channel: TP peer did not answer in time"),
    ];
    thread::scope(|scope| {
        for (phase, expected) in phases {
            scope.spawn(move || {
                let error = stalled(&format!("127.0.0.1:{}", port()), phase);
                assert_eq!(error.as_deref(), Some(expected));
            });
        }
    });
}
