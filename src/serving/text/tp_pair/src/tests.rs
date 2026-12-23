use crate::bulk::BulkSocket;
use crate::frame;
use crate::link::{Link, TcpLink};
use crate::net::{Failure, NO_SOCKET, Net, Socket, Wait};
use crate::proof::{Bounded, Extension, prove};
use crate::turn::{Closed, Turns};
use gufo_tp_wire::abi::GufoTpBulkHeader;
use gufo_tp_wire::bulk;
use gufo_tp_wire::frame::{HEADER_BYTES, Kind, Opener, Sealer, TAG_BYTES};
use gufo_tp_wire::handshake::{Channel, HELLO_BYTES, Handshake};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// The smallest bulk frame: a header and tag around an empty payload.
const EMPTY_FRAME: usize = HEADER_BYTES + bulk::HEADER_BYTES + TAG_BYTES;

/// Each rank's keys, as pairing leaves them.
fn sessions() -> [(Sealer, Opener); 2] {
    let token = [7u8; 32];
    let mut ranks = [0u8, 1]
        .map(|rank| Handshake::new(Channel::Bulk, rank, &token, [rank; 32]).expect("handshake"));
    let hellos = [ranks[0].hello(), ranks[1].hello()];
    ranks[0].peer_hello(&hellos[1]).expect("hello");
    ranks[1].peer_hello(&hellos[0]).expect("hello");
    let proof = ranks[1].proof().expect("proof");
    ranks[0].check_proof(&proof).expect("proof");
    let proof = ranks[0].proof().expect("proof");
    ranks[1].check_proof(&proof).expect("proof");
    ranks.map(|rank| rank.finish().expect("session"))
}

fn header(transfer: u64, bytes: usize) -> GufoTpBulkHeader {
    GufoTpBulkHeader {
        kind: 4,
        state: 0,
        component: 0,
        is_private: 0,
        transfer,
        first: 0,
        end: 0,
        bytes: bytes as u64,
    }
}

fn seal(sealer: &mut Sealer, transfer: u64, payload: &[u8]) -> Vec<u8> {
    let header = header(transfer, payload.len());
    sealer.seal(Kind::Bulk, 0, |out| bulk::encode(&header, payload, out)).expect("frame")
}

/// A link whose incoming bytes are given and arrive at most `at_once` per
/// call, and which records how far each receive could have read.
#[derive(Default)]
struct Script {
    incoming: Mutex<VecDeque<u8>>,
    at_once: usize,
    asked: Mutex<Vec<usize>>,
}

impl Link for Arc<Script> {
    fn send(&self, _: &[u8]) -> crate::Result<()> {
        Ok(())
    }
    fn receive(&self, bytes: &mut [u8]) -> crate::Result<()> {
        self.receive_some(bytes, bytes.len()).map(|_| ())
    }
    fn receive_some(&self, bytes: &mut [u8], least: usize) -> crate::Result<usize> {
        let mut filled = 0;
        while filled < least {
            self.asked.lock().unwrap().push(bytes.len() - filled);
            let mut incoming = self.incoming.lock().unwrap();
            if incoming.is_empty() {
                return Err("TP peer closed the connection".to_owned());
            }
            let take = (bytes.len() - filled).min(self.at_once).min(incoming.len());
            for (byte, next) in bytes[filled..filled + take].iter_mut().zip(incoming.drain(..take))
            {
                *byte = next;
            }
            filled += take;
        }
        Ok(filled)
    }
    fn set_receive_timeout(&self, _: Duration) {}
    fn shut_down(&self) {}
    fn watch_socket(&self) -> Socket {
        -1
    }
    fn intact(&self) -> bool {
        true
    }
}

fn script(at_once: usize, frames: &[&[u8]]) -> Arc<Script> {
    let incoming = Mutex::new(frames.concat().into());
    Arc::new(Script { incoming, at_once, asked: Mutex::default() })
}

#[test]
fn an_empty_frame_takes_one_receive_and_leaves_the_next_alone() {
    let [(mut sealer, _), (_, mut opener)] = sessions();
    let (first, second) = (seal(&mut sealer, 1, &[]), seal(&mut sealer, 2, &[9; 5]));
    let link = script(usize::MAX, &[&first, &second]);
    let mut body = Vec::new();
    frame::receive(&link, &mut opener, Kind::Bulk, bulk::HEADER_BYTES, &mut body).expect("first");
    assert_eq!(*link.asked.lock().unwrap(), [EMPTY_FRAME]);
    assert_eq!(link.incoming.lock().unwrap().len(), second.len());
    opener.body(&body).expect("tag");
    frame::receive(&link, &mut opener, Kind::Bulk, bulk::HEADER_BYTES, &mut body).expect("second");
    assert_eq!(*link.asked.lock().unwrap(), [EMPTY_FRAME, EMPTY_FRAME, 5]);
    assert!(link.incoming.lock().unwrap().is_empty());
    let (_, payload) = opener.body(&body).expect("tag");
    assert_eq!(bulk::decode(payload).expect("frame").1, [9; 5]);
}

#[test]
fn no_receive_asks_for_bytes_of_the_next_frame() {
    for at_once in [1, 7, HEADER_BYTES, HEADER_BYTES + 1, EMPTY_FRAME, 4096, usize::MAX] {
        for size in [0usize, 1, 31, 32, 33, 5000] {
            let [(mut sealer, _), (_, mut opener)] = sessions();
            let payload = vec![3; size];
            let frame = seal(&mut sealer, 1, &payload);
            let link = script(at_once, &[&frame, &[0xee; 200]]);
            let mut body = vec![1; 64];
            frame::receive(&link, &mut opener, Kind::Bulk, bulk::HEADER_BYTES, &mut body)
                .expect("frame");
            assert_eq!(link.incoming.lock().unwrap().len(), 200, "{at_once} {size}");
            let mut left = frame.len();
            for asked in link.asked.lock().unwrap().iter() {
                assert!(*asked <= left, "asked {asked} with {left} left ({at_once}, {size})");
                left -= (*asked).min(at_once);
            }
            let (_, opened) = opener.body(&body).expect("tag");
            assert_eq!(bulk::decode(opened).expect("frame").1, payload);
        }
    }
}

#[test]
fn a_payload_comes_in_pieces_and_must_be_read_to_the_end() {
    let [(mut sealer, _), (own, opener)] = sessions();
    let frames = [seal(&mut sealer, 1, b"payload"), seal(&mut sealer, 2, &[])];
    let link = script(usize::MAX, &[&frames[0], &frames[1]]);
    let socket = BulkSocket::new(Box::new(link), own, opener);
    assert_eq!(socket.receive_header().expect("header").transfer, 1);
    let mut piece = [0u8; 4];
    socket.receive_payload(&mut piece).expect("piece");
    assert_eq!(&piece, b"payl");
    let past = socket.receive_payload(&mut piece).unwrap_err();
    assert_eq!(past, "TP bulk payload read past the frame");
    assert_eq!(socket.receive_header().unwrap_err(), "TP bulk payload was not consumed");
    assert_eq!(socket.send(&header(1, 0), &[]).unwrap_err(), "TP connection is shut down");
}

#[test]
fn turns_come_in_order() {
    let turns = Arc::new(Turns::new(Vec::new()));
    let first = turns.take().expect("open");
    let waiters: Vec<_> = (0..8)
        .map(|index| {
            let waiter = Arc::clone(&turns);
            let thread = thread::spawn(move || waiter.take().expect("open").push(index));
            while turns.callers() <= index + 1 {
                thread::yield_now();
            }
            thread
        })
        .collect();
    drop(first);
    for waiter in waiters {
        waiter.join().unwrap();
    }
    assert_eq!(*turns.take().expect("open"), [0, 1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn closing_ends_every_wait_and_leaves_the_turn_alone() {
    let turns = Arc::new(Turns::new(1));
    let mut held = turns.take().expect("open");
    let waiters: Vec<_> = (0..3)
        .map(|_| {
            let turns = Arc::clone(&turns);
            thread::spawn(move || turns.take().map(|_| ()))
        })
        .collect();
    while turns.callers() < 4 {
        thread::yield_now();
    }
    turns.close();
    for waiter in waiters {
        assert_eq!(waiter.join().unwrap(), Err(Closed));
    }
    *held += 1;
    drop(held);
    assert_eq!(turns.take().map(|_| ()), Err(Closed));
}

#[test]
fn a_turn_ends_when_its_caller_panics() {
    let turns = Turns::new(1);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _turn = turns.take().expect("open");
        panic!("in a turn");
    }));
    assert!(panicked.is_err());
    assert_eq!(*turns.take().expect("open"), 1);
}

/// A link whose sends wait for an outcome, or for `shut_down`.
struct Stuck {
    entered: Mutex<Sender<Vec<u8>>>,
    outcome: Mutex<Option<crate::Result<()>>>,
    changed: Condvar,
    shut: AtomicBool,
    broken: AtomicBool,
}

impl Link for Arc<Stuck> {
    fn send(&self, bytes: &[u8]) -> crate::Result<()> {
        self.entered.lock().unwrap().send(bytes.to_vec()).unwrap();
        let mut outcome = self.outcome.lock().unwrap();
        loop {
            let result = if self.shut.load(Ordering::Acquire) {
                Err("TP connection is shut down".to_owned())
            } else if let Some(result) = outcome.take() {
                result
            } else {
                outcome = self.changed.wait(outcome).unwrap();
                continue;
            };
            if result.is_err() {
                self.broken.store(true, Ordering::Release);
            }
            return result;
        }
    }
    fn receive(&self, _: &mut [u8]) -> crate::Result<()> {
        Err("TP peer closed the connection".to_owned())
    }
    fn set_receive_timeout(&self, _: Duration) {}
    fn shut_down(&self) {
        let _outcome = self.outcome.lock().unwrap();
        self.shut.store(true, Ordering::Release);
        self.changed.notify_all();
    }
    fn watch_socket(&self) -> Socket {
        -1
    }
    fn intact(&self) -> bool {
        !self.broken.load(Ordering::Acquire)
    }
}

type Senders = Vec<thread::JoinHandle<crate::Result<()>>>;

/// A socket with one sender on the wire and three that wait, in order.
fn waiting_senders() -> (Arc<BulkSocket>, Arc<Stuck>, Receiver<Vec<u8>>, Senders, Opener) {
    let [(sealer, own), (_, peer)] = sessions();
    let (entered, sends) = channel();
    let link = Arc::new(Stuck {
        entered: Mutex::new(entered),
        outcome: Mutex::new(None),
        changed: Condvar::new(),
        shut: AtomicBool::new(false),
        broken: AtomicBool::new(false),
    });
    let socket = Arc::new(BulkSocket::new(Box::new(Arc::clone(&link)), sealer, own));
    let senders = (0..4)
        .map(|index| {
            let sender = Arc::clone(&socket);
            let thread = thread::spawn(move || sender.send(&header(index, 0), &[]));
            while socket.senders() <= index as usize {
                thread::yield_now();
            }
            thread
        })
        .collect();
    (socket, link, sends, senders, peer)
}

fn results(senders: Senders) -> Vec<crate::Result<()>> {
    senders.into_iter().map(|sender| sender.join().unwrap()).collect()
}

fn finish(link: &Stuck, result: crate::Result<()>) {
    *link.outcome.lock().unwrap() = Some(result);
    link.changed.notify_all();
}

#[test]
fn frames_go_out_in_the_order_of_their_callers() {
    let (_, link, sends, senders, mut opener) = waiting_senders();
    for transfer in 0..4 {
        let frame = sends.recv().unwrap();
        let (head, body) = frame.split_at(HEADER_BYTES);
        opener.header(head, Kind::Bulk).expect("header");
        let (_, payload) = opener.body(body).expect("tag");
        assert_eq!(bulk::decode(payload).expect("frame").0.transfer, transfer);
        finish(&link, Ok(()));
    }
    assert_eq!(results(senders), vec![Ok(()); 4]);
}

#[test]
fn waiting_senders_are_released_when_the_sender_ahead_fails() {
    for reason in
        ["TP send: Connection reset by peer", "TP send timed out: the peer stopped reading"]
    {
        let (_, link, sends, senders, _) = waiting_senders();
        sends.recv().unwrap();
        finish(&link, Err(reason.to_owned()));
        let shut = Err("TP connection is shut down".to_owned());
        assert_eq!(results(senders), [Err(reason.to_owned()), shut.clone(), shut.clone(), shut],);
        assert!(sends.try_recv().is_err(), "a waiting sender reached the wire");
    }
}

#[test]
fn shutting_down_releases_every_sender() {
    let (socket, _, sends, senders, _) = waiting_senders();
    sends.recv().unwrap();
    socket.shut_down();
    assert_eq!(results(senders), vec![Err("TP connection is shut down".to_owned()); 4]);
    assert!(sends.try_recv().is_err(), "a waiting sender reached the wire");
}

#[test]
fn a_refused_frame_ends_the_connection() {
    let [(mut sealer, _), (own, opener)] = sessions();
    let mut frame = seal(&mut sealer, 1, b"payload");
    *frame.last_mut().unwrap() ^= 1;
    let socket = BulkSocket::new(Box::new(script(usize::MAX, &[&frame])), own, opener);
    assert_eq!(
        socket.receive_header().unwrap_err(),
        "TP bulk frame: TP frame failed its integrity check"
    );
    let unread = socket.receive_payload(&mut [0]).unwrap_err();
    assert_eq!(unread, "TP bulk payload read past the frame");
    assert_eq!(socket.send(&header(1, 0), &[]).unwrap_err(), "TP connection is shut down");
}

/// Rank 0 behind a socket: answers rank 1's hello and proof at once, and
/// records every timeout set.
struct Rank0 {
    handshake: Mutex<Handshake>,
    replies: Mutex<VecDeque<u8>>,
    both: Mutex<Vec<i32>>,
    receive: Mutex<Vec<i32>>,
}

impl Rank0 {
    fn new() -> Self {
        let handshake = Handshake::new(Channel::Bulk, 0, &[7; 32], [1; 32]).expect("handshake");
        Self {
            handshake: Mutex::new(handshake),
            replies: Mutex::default(),
            both: Mutex::default(),
            receive: Mutex::default(),
        }
    }
}

impl Net for Rank0 {
    fn send(&self, _: Socket, bytes: &[u8]) -> Result<usize, Failure> {
        let mut handshake = self.handshake.lock().unwrap();
        let mut replies = self.replies.lock().unwrap();
        if bytes.len() == HELLO_BYTES {
            handshake.peer_hello(bytes).expect("hello");
            replies.extend(handshake.hello());
        } else {
            handshake.check_proof(bytes).expect("proof");
            replies.extend(handshake.proof().expect("proof"));
        }
        Ok(bytes.len())
    }
    fn receive(&self, _: Socket, bytes: &mut [u8]) -> Result<usize, Failure> {
        let mut replies = self.replies.lock().unwrap();
        let take = bytes.len().min(replies.len());
        bytes[..take].copy_from_slice(&replies.drain(..take).collect::<Vec<_>>());
        Ok(take)
    }
    fn error_text(&self, operation: &str) -> String {
        operation.to_owned()
    }
    fn set_timeouts(&self, _: Socket, milliseconds: i32) {
        self.both.lock().unwrap().push(milliseconds);
    }
    fn set_receive_timeout(&self, _: Socket, milliseconds: i32) {
        self.receive.lock().unwrap().push(milliseconds);
    }
    fn shut_down(&self, _: Socket) {}
    fn close(&self, _: Socket) {}
    fn listen(&self, _: &[u8], _: u16, _: i32) -> crate::Result<Socket> {
        Err(String::new())
    }
    fn local_port(&self, _: Socket) -> u16 {
        0
    }
    fn wait_readable(&self, _: Socket, _: i32) -> Wait {
        Wait::Failed
    }
    fn accept(&self, _: Socket) -> Socket {
        NO_SOCKET
    }
    fn connect(&self, _: &[u8], _: u16, _: i32) -> crate::Result<Socket> {
        Err(String::new())
    }
    fn configure(&self, _: Socket) {}
    fn random(&self, bytes: &mut [u8]) -> bool {
        bytes.fill(5);
        true
    }
    fn warn(&self, _: &str) {}
}

#[test]
fn rank_1_gets_a_new_deadline_once_rank_0_answers() {
    // The time left, in seconds, before each call: send the hello, receive
    // it, send the proof, receive it.
    for (timeout, cap, left) in [(60, 600, [10, 10, 60, 60]), (60, 30, [10, 10, 30, 30])] {
        let net = Rank0::new();
        let now = Instant::now();
        let mut io = Bounded::new(&net, 3, now + Duration::from_secs(10));
        let extension = Extension {
            timeout: Duration::from_secs(timeout),
            cap: now + Duration::from_secs(cap),
        };
        prove(&mut io, Channel::Bulk, 1, &[7; 32], extension).expect("paired");
        assert!(io.answered);
        let armed: Vec<_> = net.both.lock().unwrap().iter().map(|ms| (ms + 999) / 1000).collect();
        assert_eq!(armed, left);
    }
}

#[test]
fn a_tcp_link_bounds_sends_and_not_receives() {
    let net: &'static Rank0 = Box::leak(Box::new(Rank0::new()));
    let link = TcpLink::new(net, 3, Duration::from_millis(1234), true);
    assert_eq!(*net.both.lock().unwrap(), [1234]);
    assert_eq!(*net.receive.lock().unwrap(), [0]);
    link.set_receive_timeout(Duration::from_micros(1500));
    assert_eq!(*net.receive.lock().unwrap(), [0, 2]);
}
