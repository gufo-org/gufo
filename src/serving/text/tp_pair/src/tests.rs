use crate::broker::ResponseBroker;
use crate::bulk::BulkSocket;
use crate::control::ControlChannel;
use crate::frame;
use crate::link::{Link, TcpLink};
use crate::net::{Failure, NO_SOCKET, Net, Socket, Wait};
use crate::proof::{Bounded, Extension, prove};
use crate::turn::{Closed, Turns};
use crate::watch::Watch;
use gufo_tp_wire::abi::{GufoTpBulkHeader, GufoTpConfig};
use gufo_tp_wire::bulk;
use gufo_tp_wire::command::{self, Command};
use gufo_tp_wire::frame::{HEADER_BYTES, Kind, Opener, Sealer, TAG_BYTES};
use gufo_tp_wire::handshake::{Channel, HELLO_BYTES, Handshake};
use gufo_tp_wire::response::{KIND_ACKNOWLEDGEMENT, KIND_RESULT, Response};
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
    fn peer_closed(&self, _: Socket, _: i32) -> Option<String> {
        None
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
    fn info(&self, _: &str) {}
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

#[test]
fn nothing_is_received_after_a_refused_header() {
    let [_, (_, mut opener)] = sessions();
    let link = script(usize::MAX, &[&[0xee; 400]]);
    let mut body = Vec::new();
    let mut receive = || frame::receive(&link, &mut opener, Kind::Bulk, 48, &mut body).unwrap_err();
    assert_eq!(receive(), "TP frame header is invalid");
    assert_eq!(receive(), "TP channel refused an earlier frame");
    assert_eq!(link.asked.lock().unwrap().len(), 1);
}

/// The bytes under way in one direction, and whether it was shut down.
type Stream = (Mutex<(VecDeque<u8>, bool)>, Condvar);

/// One end of an in-memory connection.
struct Pipe {
    incoming: Arc<Stream>,
    outgoing: Arc<Stream>,
}

fn pipe() -> [Pipe; 2] {
    let (one, other) = (Arc::default(), Arc::default());
    [
        Pipe { incoming: Arc::clone(&one), outgoing: Arc::clone(&other) },
        Pipe { incoming: other, outgoing: one },
    ]
}

impl Link for Pipe {
    fn send(&self, bytes: &[u8]) -> crate::Result<()> {
        let mut outgoing = self.outgoing.0.lock().unwrap();
        if outgoing.1 {
            return Err("TP connection is shut down".to_owned());
        }
        outgoing.0.extend(bytes);
        self.outgoing.1.notify_all();
        Ok(())
    }
    fn receive(&self, bytes: &mut [u8]) -> crate::Result<()> {
        let mut incoming = self.incoming.0.lock().unwrap();
        while incoming.0.len() < bytes.len() {
            if incoming.1 {
                return Err("TP peer closed the connection".to_owned());
            }
            incoming = self.incoming.1.wait(incoming).unwrap();
        }
        let length = bytes.len();
        for (byte, next) in bytes.iter_mut().zip(incoming.0.drain(..length)) {
            *byte = next;
        }
        Ok(())
    }
    fn set_receive_timeout(&self, _: Duration) {}
    fn shut_down(&self) {
        for (state, changed) in [&*self.incoming, &*self.outgoing] {
            state.lock().unwrap().1 = true;
            changed.notify_all();
        }
    }
    fn watch_socket(&self) -> Socket {
        -1
    }
    fn intact(&self) -> bool {
        true
    }
}

fn rank0_net() -> &'static Rank0 {
    Box::leak(Box::new(Rank0::new()))
}

fn config(rank: u32) -> GufoTpConfig {
    GufoTpConfig {
        rank,
        world_size: 2,
        max_context: 16,
        prefill_chunk_tokens: 4,
        sessions: 1,
        ..GufoTpConfig::default()
    }
}

/// Both ranks' channels once they agreed.
fn channels() -> [Arc<ControlChannel>; 2] {
    let [(sealer0, opener0), (sealer1, opener1)] = sessions();
    let [link0, link1] = pipe();
    let ranks = [
        Arc::new(ControlChannel::new(rank0_net(), 0, Box::new(link0), sealer0, opener0)),
        Arc::new(ControlChannel::new(rank0_net(), 1, Box::new(link1), sealer1, opener1)),
    ];
    thread::scope(|scope| {
        for (rank, channel) in ranks.iter().enumerate() {
            scope.spawn(move || {
                channel.handshake(&config(rank as u32), Duration::from_secs(20)).expect("agreed");
            });
        }
    });
    ranks
}

fn goodbye(sequence: u64) -> Command<'static> {
    Command { sequence, kind: command::KIND_GOODBYE, ..Command::default() }
}

/// Rank 0's agreed channel over a stuck link, with one sender on the wire
/// and three that wait, in order.
fn waiting_commands() -> (Arc<ControlChannel>, Arc<Stuck>, Receiver<Vec<u8>>, Senders) {
    let [(sealer, own), _] = sessions();
    let (entered, sends) = channel();
    let link = Arc::new(Stuck {
        entered: Mutex::new(entered),
        outcome: Mutex::new(None),
        changed: Condvar::new(),
        shut: AtomicBool::new(false),
        broken: AtomicBool::new(false),
    });
    let control =
        Arc::new(ControlChannel::new(rank0_net(), 0, Box::new(Arc::clone(&link)), sealer, own));
    control.agree(16);
    let senders = (0..4)
        .map(|index| {
            let sender = Arc::clone(&control);
            let thread = thread::spawn(move || sender.send_command(&instruction(index + 1)));
            while control.senders() <= index as usize {
                thread::yield_now();
            }
            thread
        })
        .collect();
    (control, link, sends, senders)
}

fn instruction(index: u64) -> Command<'static> {
    let mut command =
        Command { sequence: 7, kind: command::KIND_INSTRUCTION, ..Command::default() };
    (command.instruction.op, command.instruction.index) = (command::op::ADVANCE, index);
    command
}

#[test]
fn commands_go_out_in_order_and_wait_for_the_one_ahead() {
    let (_control, link, sends, senders) = waiting_commands();
    let [_, (_, mut opener)] = sessions();
    for index in 1..=4 {
        let frame = sends.recv().unwrap();
        let (head, body) = frame.split_at(HEADER_BYTES);
        opener.header(head, Kind::Command).expect("header");
        let sent = opener
            .open(body, |payload, header| {
                command::decode(payload, header.sequence).map(|command| command.instruction.index)
            })
            .expect("command");
        assert_eq!(sent, index);
        assert!(sends.try_recv().is_err(), "a waiting sender passed the one ahead");
        finish(&link, Ok(()));
    }
    assert_eq!(results(senders), vec![Ok(()); 4]);
}

#[test]
fn waiting_commands_are_released_when_the_channel_ends() {
    let closed = Err("TP control channel is closed".to_owned());
    for reason in
        ["TP send: Connection reset by peer", "TP send timed out: the peer stopped reading"]
    {
        let (_control, link, sends, senders) = waiting_commands();
        sends.recv().unwrap();
        finish(&link, Err(reason.to_owned()));
        let failed = Err(format!("{reason} (TP control channel closed)"));
        assert_eq!(results(senders), [failed, closed.clone(), closed.clone(), closed.clone()]);
        assert!(sends.try_recv().is_err(), "a waiting sender reached the wire");
    }
    let (control, _link, sends, senders) = waiting_commands();
    sends.recv().unwrap();
    control.interrupt();
    let failed = Err("TP connection is shut down (TP control channel closed)".to_owned());
    assert_eq!(results(senders), [failed, closed.clone(), closed.clone(), closed]);
}

#[test]
fn an_interrupt_releases_a_waiting_receiver() {
    let [control, _peer] = channels();
    let receivers: Vec<_> = (0..3)
        .map(|index| {
            let receiver = Arc::clone(&control);
            let thread = thread::spawn(move || receiver.receive_response(|_| true));
            while control.receivers() <= index {
                thread::yield_now();
            }
            thread
        })
        .collect();
    control.interrupt();
    let closed = Err("TP control channel is closed".to_owned());
    assert_eq!(
        results(receivers),
        [Err("TP peer closed the connection".to_owned()), closed.clone(), closed]
    );
}

#[test]
fn a_command_nobody_takes_ends_the_channel() {
    let [control, worker] = channels();
    control.send_command(&goodbye(0)).expect("sent");
    assert_eq!(worker.receive_command(|_| false), Err(String::new()));
    control.send_command(&goodbye(0)).expect("sent");
    let refused = worker.receive_command(|_| true).unwrap_err();
    assert_eq!(refused, "TP channel refused an earlier frame");
}

#[test]
fn concurrent_requests_get_their_own_results() {
    const REQUESTS: u64 = 8;
    const ROUNDS: u64 = 200;
    let [control, worker] = channels();
    // As rank 1 does, acknowledge each instruction, and answer a request only
    // once rank 0 asked for its result.
    let answering = thread::spawn(move || {
        for _ in 0..2 * REQUESTS * ROUNDS {
            let mut asked = (0, 0);
            worker.receive_command(|command| {
                asked = (command.kind, command.sequence);
                true
            })?;
            let (kind, sequence) = asked;
            let response = if kind == command::KIND_INSTRUCTION {
                Response {
                    sequence,
                    kind: KIND_ACKNOWLEDGEMENT,
                    instruction_index: sequence,
                    ..Response::default()
                }
            } else {
                Response {
                    sequence,
                    kind: KIND_RESULT,
                    tokens: vec![sequence as i32; 3].into(),
                    error: b"text",
                    ..Response::default()
                }
            };
            worker.send_response(&response)?;
        }
        Ok::<_, String>(worker)
    });
    let broker = ResponseBroker::new(Arc::clone(&control), REQUESTS as usize).expect("broker");
    let one_at_a_time = Mutex::new(());
    thread::scope(|scope| {
        for request in 1..=REQUESTS {
            let (broker, control, turn) = (&broker, &control, &one_at_a_time);
            scope.spawn(move || {
                for round in 0..ROUNDS {
                    let sequence = round * REQUESTS + request;
                    broker.register_response(sequence).expect("registered");
                    {
                        let _turn = turn.lock().unwrap();
                        broker.register_instruction(sequence, sequence).expect("registered");
                        let mut command = instruction(sequence);
                        command.sequence = sequence;
                        control.send_command(&command).expect("sent");
                        broker.wait_for_instruction().expect("acknowledged");
                    }
                    let ask = Command {
                        sequence,
                        kind: command::KIND_REQUEST,
                        max_tokens: 1,
                        prompt_tokens: vec![1].into(),
                        ..Command::default()
                    };
                    control.send_command(&ask).expect("sent");
                    let reply = broker.wait_for_response(sequence).expect("answered");
                    assert_eq!(*reply.response().tokens, [sequence as i32; 3]);
                    assert_eq!(reply.response().error, b"text");
                }
            });
        }
    });
    assert_eq!(broker.failure(), None);
    assert!(answering.join().unwrap().is_ok());
}

#[test]
fn stopping_the_broker_releases_every_waiter() {
    let [control, _worker] = channels();
    let broker = ResponseBroker::new(control, 4).expect("broker");
    for sequence in 1..=3 {
        broker.register_response(sequence).expect("registered");
    }
    broker.register_instruction(1, 9).expect("registered");
    thread::scope(|scope| {
        let mut waiters: Vec<_> = (1..=3)
            .map(|sequence| {
                let broker = &broker;
                scope.spawn(move || broker.wait_for_response(sequence).map(|_| ()))
            })
            .collect();
        waiters.push(scope.spawn(|| broker.wait_for_instruction()));
        broker.fail_all("rank 0 stops".to_owned());
        for waiter in waiters {
            assert_eq!(waiter.join().unwrap(), Err("rank 0 stops".to_owned()));
        }
    });
    broker.fail_all("a later reason".to_owned());
    assert_eq!(broker.failure().as_deref(), Some("rank 0 stops"));
}

#[test]
fn a_response_nobody_awaits_ends_the_channel() {
    let [control, worker] = channels();
    let _broker = ResponseBroker::new(control, 4).expect("broker");
    let unknown = Response { sequence: 8, kind: KIND_RESULT, ..Response::default() };
    worker.send_response(&unknown).expect("sent");
    // Returns only because rank 0 closed the connection.
    let closed = worker.receive_command(|_| true).unwrap_err();
    assert_eq!(closed, "TP peer closed the connection");
}

/// Sockets whose peer closes when the test says so.
struct Closing {
    looking: Mutex<Sender<()>>,
    closed: Mutex<Receiver<()>>,
}

impl Net for Closing {
    fn send(&self, _: Socket, _: &[u8]) -> Result<usize, Failure> {
        unreachable!()
    }
    fn receive(&self, _: Socket, _: &mut [u8]) -> Result<usize, Failure> {
        unreachable!()
    }
    fn error_text(&self, _: &str) -> String {
        unreachable!()
    }
    fn set_timeouts(&self, _: Socket, _: i32) {}
    fn set_receive_timeout(&self, _: Socket, _: i32) {}
    fn shut_down(&self, _: Socket) {}
    fn close(&self, _: Socket) {}
    fn listen(&self, _: &[u8], _: u16, _: i32) -> crate::Result<Socket> {
        unreachable!()
    }
    fn local_port(&self, _: Socket) -> u16 {
        unreachable!()
    }
    fn wait_readable(&self, _: Socket, _: i32) -> Wait {
        unreachable!()
    }
    fn peer_closed(&self, _: Socket, _: i32) -> Option<String> {
        self.looking.lock().unwrap().send(()).unwrap();
        self.closed.lock().unwrap().recv().unwrap();
        Some("closed".to_owned())
    }
    fn accept(&self, _: Socket) -> Socket {
        unreachable!()
    }
    fn connect(&self, _: &[u8], _: u16, _: i32) -> crate::Result<Socket> {
        unreachable!()
    }
    fn configure(&self, _: Socket) {}
    fn random(&self, _: &mut [u8]) -> bool {
        unreachable!()
    }
    fn warn(&self, _: &str) {}
    fn info(&self, _: &str) {}
}

/// A net, what tells that a watch looks at it, and what closes the peer.
fn closing() -> (&'static Closing, Receiver<()>, Sender<()>) {
    let ((looking, looks), (close, closed)) = (channel(), channel());
    let net = Closing { looking: Mutex::new(looking), closed: Mutex::new(closed) };
    (Box::leak(Box::new(net)), looks, close)
}

#[test]
fn a_stopped_watch_reports_no_lost_peer() {
    let (net, looks, close) = closing();
    let (lost, reports) = channel();
    let watch = Watch::start(net, 1, move |reason| lost.send(reason).unwrap()).expect("watch");
    looks.recv().unwrap();
    let stop = watch.stopping();
    let stopping = thread::spawn(move || watch.stop());
    while !stop.load(Ordering::Acquire) {
        thread::yield_now();
    }
    // The peer goes away after the stop, during the last look.
    close.send(()).unwrap();
    stopping.join().unwrap();
    assert!(reports.recv().is_err(), "a stopped watch reported");
}

#[test]
fn a_lost_peer_may_release_the_channel() {
    let (net, looks, close) = closing();
    let [(sealer, opener), _] = sessions();
    let [link, _other] = pipe();
    let control = Arc::new(ControlChannel::new(net, 0, Box::new(link), sealer, opener));
    let owner = Arc::new(Mutex::new(Some(Arc::clone(&control))));
    let (lost, reports) = channel();
    let released = Arc::clone(&owner);
    control
        .watch_peer(move |reason| {
            // The last owner goes, on the watch's own thread.
            drop(released.lock().unwrap().take());
            lost.send(reason).unwrap();
        })
        .expect("watch");
    drop(control);
    looks.recv().unwrap();
    close.send(()).unwrap();
    let reason = reports.recv_timeout(Duration::from_secs(20)).expect("released");
    assert_eq!(reason, "TP control peer went away before the handshake: closed");
}

/// A pipe whose first send fails before a byte left.
struct Refusing(Pipe, AtomicBool);

impl Link for Refusing {
    fn send(&self, bytes: &[u8]) -> crate::Result<()> {
        if !self.1.swap(true, Ordering::AcqRel) {
            return Err("no room".to_owned());
        }
        self.0.send(bytes)
    }
    fn receive(&self, bytes: &mut [u8]) -> crate::Result<()> {
        self.0.receive(bytes)
    }
    fn set_receive_timeout(&self, _: Duration) {}
    fn shut_down(&self) {
        self.0.shut_down();
    }
    fn watch_socket(&self) -> Socket {
        -1
    }
    fn intact(&self) -> bool {
        true
    }
}

#[test]
fn a_send_that_left_the_link_intact_keeps_the_channel() {
    let [(sealer, opener), _] = sessions();
    let [link, _other] = pipe();
    let link = Refusing(link, AtomicBool::new(false));
    let control = ControlChannel::new(rank0_net(), 0, Box::new(link), sealer, opener);
    control.agree(16);
    assert_eq!(control.send_command(&instruction(1)), Err("no room".to_owned()));
    assert_eq!(control.send_command(&instruction(2)), Ok(()));
}

#[test]
fn a_stopped_broker_hands_out_no_result() {
    let [control, worker] = channels();
    let broker = ResponseBroker::new(control, 4).expect("broker");
    broker.register_response(5).expect("registered");
    broker.register_instruction(0, 1).expect("registered");
    let answer = |sequence, kind, instruction_index| {
        let response = Response { sequence, kind, instruction_index, ..Response::default() };
        worker.send_response(&response).expect("sent");
    };
    answer(5, KIND_RESULT, 0);
    answer(0, KIND_ACKNOWLEDGEMENT, 1);
    // The acknowledgement came after the result, which therefore waits.
    broker.wait_for_instruction().expect("acknowledged");
    broker.fail_all("rank 0 stops".to_owned());
    assert_eq!(broker.wait_for_response(5).map(|_| ()), Err("rank 0 stops".to_owned()));
}

#[test]
fn lora_mismatch_is_named_by_count_and_identity() {
    let mut rank0 = config(0);
    let mut rank1 = config(1);
    assert_eq!(crate::mismatch::mismatch(&rank0, &rank1), None);
    rank0.lora_count = 1;
    rank0.lora_identity = [1; 32];
    let count = crate::mismatch::mismatch(&rank0, &rank1).expect("count mismatch");
    assert!(count.contains("LoRA adapters (--lora) 1 here, 0 on the peer"), "{count}");
    rank1.lora_count = 1;
    rank1.lora_identity = [2; 32];
    let identity = crate::mismatch::mismatch(&rank0, &rank1).expect("identity mismatch");
    assert!(
        identity.contains("different LoRA adapters (files, order, kinds, or scales)"),
        "{identity}"
    );
    rank1.lora_identity = [1; 32];
    assert_eq!(crate::mismatch::mismatch(&rank0, &rank1), None);
}
