//! The protocol and the bus within one process. What real processes do to
//! each other, killed and stopped, is in tests/cli/src/serve/peers_program_test.py.

use crate::bus::{self, Place};
use crate::fit::shortage;
use crate::message::{
    self, LIST_BYTES, List, MAX_CONNECTIONS, Malformed, Message, Peer, STATUS_BYTES, Status,
};
use crate::server::{CgroupCheck, END_WAIT, Started, announce, launch, within};
use crate::weights::weight_bytes;
use crate::{Config, Log, Machine, Memory, Need, State};
use gufo_machine_inventory::CgroupRoom;
use gufo_testing::TempDir;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant, SystemTime};

const GIB: u64 = 1 << 30;

fn status(id: &str) -> Status {
    Status {
        id: id.to_owned(),
        pid: 7,
        version: "1.2".to_owned(),
        kind: "llm".to_owned(),
        model: "m".to_owned(),
        state: "ready".to_owned(),
        held_bytes: 84 * GIB + 1,
        npu_bytes: 4 * GIB,
        need_npu_bytes: 6 * GIB,
        expected_bytes: 3,
        need_bytes: 80 * GIB,
        managed_bytes: 30 * GIB,
        need_error_bytes: Some(GIB / 2),
        later_bytes: 5 * GIB,
        releasable_bytes: Some(2 * GIB),
    }
}

fn read_status(line: &str) -> Result<Message, Malformed> {
    message::read(line.as_bytes(), false)
}

fn list(peers: impl IntoIterator<Item = Peer>) -> List {
    let peers = peers.into_iter().map(|peer| (peer.status.id.clone(), peer)).collect();
    List { host: "a1".to_owned(), peers }
}

fn read_list(line: &str) -> List {
    match message::read(line.trim_end().as_bytes(), true) {
        Ok(Message::Members(list)) => list,
        other => panic!("{line}: {other:?}"),
    }
}

fn peer(line: &str) -> Peer {
    match read_status(line) {
        Ok(Message::Status(peer)) => peer,
        other => panic!("{line}: {other:?}"),
    }
}

#[test]
fn a_status_and_a_list_come_back_as_sent() {
    let sent = Peer::from(status("a1"));
    assert_eq!(peer(&sent.raw), sent);
    let silent = Peer { responding: false, ..Peer::from(status("b2")) };
    let sent = list([sent, silent]);
    assert_eq!(read_list(&sent.line()), sent);
}

#[test]
fn other_versions_are_understood() {
    // An older or odd one: what is missing or has another type is empty.
    let old = peer(r#"{"type":"status","id":"a","pid":"x","held_bytes":-5}"#).status;
    assert_eq!((old.pid, old.held_bytes, old.model.as_str()), (0, 0, ""));
    assert_eq!((old.later_bytes, old.npu_bytes, old.need_npu_bytes), (0, 0, 0));
    // That its caches give nothing back is another answer than none.
    assert_eq!(old.releasable_bytes, None);
    let odd = peer(r#"{"type":"status","id":"a","releasable_bytes":"x"}"#).status;
    assert_eq!(odd.releasable_bytes, None);
    let none = peer(r#"{"type":"status","id":"a","releasable_bytes":0}"#).status;
    assert_eq!(none.releasable_bytes, Some(0));
    // A newer one: unknown fields stay for those who know them.
    let new = peer(r#"{"type":"status","id":"a","state":"draining","claim":{"bytes":5}}"#);
    assert_eq!(new.status.state, "draining");
    let line = list([new]).line();
    assert!(line.contains(r#""claim":{"bytes":5}"#), "{line}");
    for unknown in [r#"{"type":"claim","id":"a"}"#, r#"{"a":1}"#, r#"{"type":3}"#] {
        assert_eq!(read_status(unknown), Ok(Message::Other), "{unknown}");
        assert_eq!(message::read(unknown.as_bytes(), true), Ok(Message::Other), "{unknown}");
    }
    // Neither side takes the messages of the other.
    assert_eq!(read_status(&list([]).line()), Ok(Message::Other));
}

#[test]
fn garbage_is_refused_and_texts_are_cleaned() {
    for line in [
        "",
        "\u{1}\u{2}",
        "[]",
        "3",
        r#"{"type":"status","id":"a""#,
        r#"{"type":"status"}"#,
        r#"{"type":"status","id":""}"#,
        r#"{"type":"status","id":"a\"b"}"#,
        r#"{"type":"status","id":"../x"}"#,
    ] {
        assert_eq!(read_status(line), Err(Malformed), "{line}");
    }
    assert_eq!(message::read(b"\xff\xfe", false), Err(Malformed));
    for line in [r#"{"type":"members"}"#, r#"{"type":"members","members":[{}]}"#] {
        assert_eq!(message::read(line.as_bytes(), true), Err(Malformed), "{line}");
    }
    let model = format!(r#"{{"type":"status","id":"a","model":"a b\n\u202e{}"}}"#, "é".repeat(500));
    let model = peer(&model).status.model;
    assert!(model.starts_with("a_b__é") && model.chars().count() == 128, "{model}");
}

/// The longest statuses of all connections fit a list.
#[test]
fn a_full_list_fits() {
    let id = |at: usize| format!("{at:032}");
    let peers = (0..2 * message::MAX_CONNECTIONS + 1).map(|at| {
        let mut peer = Peer::from(status(&id(at)));
        let end = peer.raw.pop().unwrap();
        peer.raw += r#","x":""#;
        peer.raw += &"x".repeat(STATUS_BYTES - peer.raw.len() - 2);
        peer.raw.push('"');
        peer.raw.push(end);
        assert_eq!(peer.raw.len(), STATUS_BYTES);
        peer
    });
    let list = list(peers);
    let line = list.line();
    assert!(line.len() <= LIST_BYTES, "{}", line.len());
    assert_eq!(read_list(&line), list);
}

#[test]
fn weights_are_the_files_of_the_model() {
    let directory = TempDir::new("peers-weights");
    let file = |name: &str, size: usize| directory.write(name, vec![0; size]);
    let first = file("a-00001-of-00002.gguf", 1);
    file("a-00002-of-00002.gguf", 2);
    let other = file("b-00001-of-00002.gguf", 4);
    let single = file("vae/c.safetensors", 8);
    file("tokenizer.json", 16);
    assert_eq!(weight_bytes(&first), 3);
    assert_eq!(weight_bytes(&other), 4);
    assert_eq!(weight_bytes(&single), 8);
    assert_eq!(weight_bytes(&directory), 15);
    assert_eq!(weight_bytes(Path::new("/no/such/model")), 0);
}

fn need(gib: u64) -> Need {
    let bytes = gib * GIB;
    Need {
        bytes,
        error_bytes: Some(0),
        weight_bytes: bytes,
        state_bytes: 0,
        managed_bytes: 0,
        npu_bytes: 0,
        host_bytes: 0,
        later_bytes: 0,
    }
}

/// A process on the bus, as a thread.
struct Process {
    started: Started,
    log: Receiver<String>,
    held: Arc<AtomicU64>,
    /// The part of `held` on the NPU.
    npu: Arc<AtomicU64>,
    managed: Arc<AtomicU64>,
    available: Arc<AtomicU64>,
    promised: Arc<AtomicU64>,
    releasable: Arc<AtomicU64>,
    need: Arc<Mutex<Option<Need>>>,
    /// Holds up every reading of the memory while it is locked; a reading
    /// that began counts itself in `readings`.
    driver: Arc<Mutex<()>>,
    readings: Arc<AtomicU64>,
    /// The room below the memory limit of the cgroup, if it tells one.
    room: Arc<Mutex<Option<CgroupRoom>>>,
    cgroup: CgroupCheck,
}

impl Process {
    fn new(base: &Path, model: &str, beat: Duration) -> Self {
        Self::on("boot", base, model, beat)
    }

    /// A process on the machine with the boot ID `boot`.
    fn on(boot: &str, base: &Path, model: &str, beat: Duration) -> Self {
        let (line, log) = channel();
        let (held, promised) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(GIB)));
        let (driver, readings) = (Arc::new(Mutex::new(())), Arc::new(AtomicU64::new(0)));
        let memory = (held.clone(), promised.clone(), driver.clone(), readings.clone());
        let releasable = Arc::new(AtomicU64::new(0));
        let caches = releasable.clone();
        let need = Arc::new(Mutex::new(None));
        let announced = need.clone();
        let managed = Arc::new(AtomicU64::new(0));
        let taken = managed.clone();
        let npu = Arc::new(AtomicU64::new(0));
        let on_npu = npu.clone();
        let booked = held.clone();
        let available = Arc::new(AtomicU64::new(120 * GIB));
        let left = available.clone();
        let room = Arc::new(Mutex::new(None));
        let told = room.clone();
        let write: Arc<Log> = Arc::new(move |level, text| {
            let text = std::str::from_utf8(text).unwrap();
            let _ = line.send(format!("level={level} {text} "));
        });
        let cgroup: Arc<dyn Fn() -> Option<CgroupRoom> + Send + Sync> =
            Arc::new(move || *told.lock().unwrap());
        let check = CgroupCheck::new(write.clone(), cgroup.clone());
        let config = Config {
            data: base.to_owned(),
            version: "test".to_owned(),
            kind: "llm",
            model: model.to_owned(),
            beat,
            log: write,
            memory: Arc::new(move || {
                let found = Memory {
                    held_bytes: memory.0.load(Ordering::Relaxed),
                    npu_bytes: on_npu.load(Ordering::Relaxed),
                    managed_bytes: taken.load(Ordering::Relaxed),
                    promised_bytes: memory.1.load(Ordering::Relaxed),
                    need: *announced.lock().unwrap(),
                    releasable_bytes: caches.load(Ordering::Relaxed),
                };
                memory.3.fetch_add(1, Ordering::SeqCst);
                drop(memory.2.lock());
                found
            }),
            // Books what this process takes; the pages have not followed yet.
            machine: Arc::new(move || {
                Some(Machine {
                    total_bytes: 128 * GIB,
                    available_bytes: left.load(Ordering::Relaxed),
                    gpu_used_bytes: booked.load(Ordering::Relaxed),
                    gpu_pending_bytes: 0,
                    gpu_free_bytes: 20 * GIB,
                    hidden_cache: false,
                })
            }),
            cgroup,
        };
        let started = launch(config, boot.to_owned(), 10 * GIB).unwrap();
        Self {
            started,
            log,
            held,
            npu,
            managed,
            available,
            promised,
            releasable,
            need,
            driver,
            readings,
            room,
            cgroup: check,
        }
    }

    fn announce(&self, need: Need) {
        *self.need.lock().unwrap() = Some(need);
        announce(&self.cgroup, Some(&self.started), Some(need));
    }

    fn set_state(&self, state: State) {
        self.started.bus.set_state(state);
    }

    /// The next line of the log, which must have all `parts`.
    fn logs(&self, parts: &[&str]) {
        let line = self.log.recv_timeout(SOON).unwrap_or_else(|_| panic!("no line for {parts:?}"));
        assert!(parts.iter().all(|part| line.contains(part)), "{line} without {parts:?}");
    }

    /// The next warning, whatever else is told before it.
    fn warning(&self) -> String {
        loop {
            let line = self.log.recv_timeout(SOON).expect("a warning");
            if line.starts_with("level=2 ") {
                return line;
            }
        }
    }
}

/// Nothing happens by itself between two such beats.
const LONG: Duration = Duration::from_secs(60);
const BEAT: Duration = Duration::from_millis(100);
/// Longer than anything takes that happens at all.
const SOON: Duration = Duration::from_secs(10);

/// The directory of the bus, for what is there before any process.
fn directory(base: &Path) -> PathBuf {
    let directory = base.join("gufo/peers");
    std::fs::create_dir_all(&directory).unwrap();
    directory
}

fn dial(base: &Path) -> std::io::Result<BufReader<UnixStream>> {
    let stream = UnixStream::connect(base.join("gufo/peers/bus-boot.sock"))?;
    stream.set_read_timeout(Some(SOON))?;
    Ok(BufReader::new(stream))
}

/// The bus in `base` on the machine with the boot ID `boot`.
fn place(base: &Path, boot: &str) -> Place {
    Place { data: base.to_owned(), boot: boot.to_owned() }
}

/// The list, as a process hears it that only connects.
fn heard(base: &Path) -> Option<List> {
    let mut line = String::new();
    dial(base).ok()?.read_line(&mut line).ok()?;
    (!line.is_empty()).then(|| read_list(&line))
}

/// The list once it is as wanted.
fn until(base: &Path, wanted: impl Fn(&List) -> bool) -> List {
    let deadline = Instant::now() + SOON;
    loop {
        let list = heard(base).unwrap_or_default();
        if wanted(&list) {
            return list;
        }
        assert!(Instant::now() < deadline, "{list:?}");
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// The names on the bus once there are `count`.
fn models(base: &Path, count: usize) -> Vec<String> {
    let list = until(base, |list| list.peers.len() == count);
    let mut names: Vec<_> = list.peers.into_values().map(|peer| peer.status.model).collect();
    names.sort();
    names
}

/// Whether the host ends the connection; a reset ends it too.
fn ended(mut stream: BufReader<UnixStream>) -> bool {
    let deadline = Instant::now() + SOON;
    while Instant::now() < deadline {
        match stream.read_until(b'\n', &mut Vec::new()) {
            Ok(0) => return true,
            Ok(_) => {}
            Err(error) => return error.kind() == std::io::ErrorKind::ConnectionReset,
        }
    }
    false
}

#[test]
fn a_member_hears_states_and_memory() {
    let base = TempDir::new("peers");
    let first = Process::new(&base, "first", LONG);
    assert_eq!(models(&base, 1), ["first"]);
    // Read when somebody listens.
    first.held.store(4 * GIB, Ordering::Relaxed);
    let second = Process::new(&base, &format!("second{}", "x".repeat(STATUS_BYTES)), LONG);
    second.logs(&["peer_joined", "model=first", "state=loading", "expected_mib=10240"]);
    second.logs(&["level=0", "peer_changed", "held_mib=4096", "expected_mib=6144"]);
    first.logs(&["level=1", "peer_joined", "model=second"]);
    second.held.store(4 * GIB, Ordering::Relaxed);
    second.set_state(State::Ready);
    first.logs(&["level=1", "peer_changed", "state=ready", "held_mib=4096", "expected_mib=1024"]);
    // Too little to tell alone, but the new state brings it along.
    second.held.store(4 * GIB + (100 << 20), Ordering::Relaxed);
    second.set_state(State::Stopping);
    first.logs(&["peer_changed", "state=stopping", "held_mib=4196", "expected_mib=0"]);
    drop(second);
    first.logs(&["level=1", "peer_left", "model=second", "peers=0"]);
    let mode = |name| {
        let data = std::fs::metadata(directory(&base).join(name)).unwrap();
        data.permissions().mode() & 0o777
    };
    assert_eq!((mode(""), mode("bus-boot.sock"), mode("bus-boot.lock")), (0o700, 0o600, 0o600));
    // The next host does not wait for the last one to come back.
    let _third = Process::new(&base, "third", LONG);
    models(&base, 2);
    drop(first);
    assert_eq!(models(&base, 1), ["third"]);
}

#[test]
fn memory_is_told_when_it_moves() {
    let base = TempDir::new("peers");
    let host = Process::new(&base, "host", BEAT);
    models(&base, 1);
    let member = Process::new(&base, "member", BEAT);
    member.set_state(State::Ready);
    until(&base, |list| list.peers.values().any(|peer| peer.status.state == "ready"));
    member.held.store(2 * GIB, Ordering::Relaxed);
    until(&base, |list| list.peers.values().any(|peer| peer.status.held_bytes == 2 * GIB));
    member.promised.store(3 * GIB, Ordering::Relaxed);
    until(&base, |list| list.peers.values().any(|peer| peer.status.expected_bytes == 3 * GIB));
    member.releasable.store(GIB, Ordering::Relaxed);
    until(&base, |list| list.peers.values().any(|peer| peer.status.releasable_bytes == Some(GIB)));
    drop(member);
    let lines: Vec<_> = host.log.try_iter().collect();
    assert_eq!(lines.iter().filter(|line| line.starts_with("level=0 ")).count(), 3, "{lines:?}");
}

/// The size of the files (10 GiB here) counts only until the model tells more.
#[test]
fn an_announced_need_replaces_the_size_of_the_files() {
    let base = TempDir::new("peers");
    let _host = Process::new(&base, "host", BEAT);
    models(&base, 1);
    let member = Process::new(&base, "member", BEAT);
    let told = |expected: u64, need: u64, error: Option<u64>| {
        until(&base, |list| {
            list.peers.values().map(|peer| &peer.status).any(|status| {
                status.model == "member"
                    && status.expected_bytes == expected
                    && (status.need_bytes, status.need_error_bytes) == (need, error)
            })
        });
    };
    member.held.store(2 * GIB, Ordering::Relaxed);
    told(8 * GIB, 0, None);
    *member.need.lock().unwrap() = Some(Need { error_bytes: None, ..need(14) });
    told(12 * GIB, 14 * GIB, None);
    *member.need.lock().unwrap() = Some(Need { error_bytes: Some(GIB), ..need(14) });
    told(12 * GIB, 14 * GIB, Some(GIB));
    // Managed weights are part of the need, but held_bytes never shows them.
    *member.need.lock().unwrap() =
        Some(Need { error_bytes: Some(GIB), managed_bytes: 9 * GIB, ..need(14) });
    until(&base, |list| list.peers.values().any(|peer| peer.status.managed_bytes == 9 * GIB));
    told(12 * GIB, 14 * GIB, Some(GIB));
    member.managed.store(9 * GIB, Ordering::Relaxed);
    told(3 * GIB, 14 * GIB, Some(GIB));
    // Ready, it is expected to take what it promised, and the need stays.
    member.set_state(State::Ready);
    told(GIB, 14 * GIB, Some(GIB));
}

/// State or buffers can go to managed memory that nobody planned. The available
/// memory lacks that part already, so another server must not count it again.
#[test]
fn what_falls_back_while_loading_counts_once() {
    let base = TempDir::new("peers");
    let _host = Process::new(&base, "host", BEAT);
    models(&base, 1);
    let member = Process::new(&base, "member", BEAT);
    member.managed.store(10 * GIB, Ordering::Relaxed);
    member.held.store(30 * GIB, Ordering::Relaxed);
    member.announce(need(45));
    let list = until(&base, |list| {
        list.peers
            .values()
            .any(|peer| (peer.status.need_bytes, peer.status.held_bytes) == (45 * GIB, 30 * GIB))
    });
    // Of 128, 40 are the member's and 6 the system's. It takes 5 more, and 70
    // of the other 77 are needed.
    let machine = Machine {
        total_bytes: 128 * GIB,
        available_bytes: 82 * GIB,
        gpu_used_bytes: 30 * GIB,
        gpu_pending_bytes: 0,
        gpu_free_bytes: 90 * GIB,
        hidden_cache: false,
    };
    let own = |bytes| Memory { need: Some(need(bytes)), ..Memory::default() };
    let others = list.peers.values().filter(|peer| peer.status.model == "member");
    assert_eq!(shortage("llm", &own(70), &machine, others.clone()), None);
    let found = shortage("llm", &own(80), &machine, others).unwrap();
    assert_eq!(found.missing_bytes, 3 * GIB);
    // Once ready, the corrected need says it. More is only passing.
    *member.need.lock().unwrap() = Some(Need { managed_bytes: 9 * GIB, ..need(45) });
    member.set_state(State::Ready);
    let list = until(&base, |list| list.peers.values().any(|peer| peer.status.state == "ready"));
    assert!(list.peers.values().any(|peer| peer.status.managed_bytes == 9 * GIB), "{list:?}");
}

/// Nothing else happens by itself here, so each part follows from the last.
#[test]
fn a_load_that_does_not_fit_is_warned_about_once() {
    let base = TempDir::new("peers");
    let first = Process::new(&base, "first", LONG);
    models(&base, 1);
    // Alone, nothing but the need itself starts the check.
    let alone = TempDir::new("peers");
    let huge = Process::new(&alone, "huge", LONG);
    models(&alone, 1);
    huge.announce(need(130));
    huge.logs(&["level=2", "about 10.0 GiB more"]);
    // Managed weights count like all others, once the need was measured.
    let alone = TempDir::new("peers");
    let placed = Process::new(&alone, "placed", LONG);
    models(&alone, 1);
    let managed = Need { managed_bytes: 125 * GIB, ..need(125) };
    placed.announce(Need { error_bytes: None, ..managed });
    placed.announce(managed);
    placed.logs(&["level=2", "about 5.0 GiB more than can be made free"]);
    // It fits, alone and hosting.
    first.announce(need(70));
    until(&base, |list| list.peers.values().any(|peer| peer.status.need_bytes == 70 * GIB));
    let second = Process::new(&base, "second", LONG);
    second.logs(&["peer_joined", "model=first"]);
    second.announce(need(60));
    second.logs(&["level=2", "needs 60.0 GiB, about 10.0 GiB more", "first (PID"]);
    second.announce(need(61));
    let shows = |bytes: u64, state: &str| {
        until(&base, |list| {
            list.peers
                .values()
                .map(|peer| &peer.status)
                .any(|status| (status.need_bytes, status.state.as_str()) == (bytes * GIB, state))
        });
    };
    shows(61, "loading");
    second.set_state(State::Ready);
    shows(61, "ready");
    // Nothing is left to warn about once the model is loaded.
    let late = Process::new(&base, "late", LONG);
    late.set_state(State::Ready);
    late.announce(need(129));
    shows(129, "ready");
    late.set_state(State::Stopping);
    shows(129, "stopping");
    // Unless it loads on demand: then it is ready before anybody looks.
    let alone = TempDir::new("peers");
    let demand = Process::new(&alone, "demand", LONG);
    models(&alone, 1);
    demand.set_state(State::Ready);
    demand.announce(Need { later_bytes: 129 * GIB, ..need(1) });
    demand.logs(&["level=2", "needs 130.0 GiB, about 10.0 GiB more"]);
    // Also when it needs nothing before the first request.
    let alone = TempDir::new("peers");
    let empty = Process::new(&alone, "empty", LONG);
    models(&alone, 1);
    empty.set_state(State::Ready);
    empty.announce(Need { later_bytes: 130 * GIB, ..need(0) });
    empty.logs(&["level=2", "needs 130.0 GiB, about 10.0 GiB more"]);
    // A third one, too large for the machine whatever the others do.
    let third = Process::new(&base, "third", LONG);
    models(&base, 4);
    third.announce(need(130));
    let warned = |process: &Process, wait| loop {
        match process.log.recv_timeout(wait) {
            Ok(line) if line.starts_with("level=2 ") => return true,
            Ok(_) => {}
            Err(_) => return false,
        }
    };
    assert!(warned(&third, SOON));
    // By now the others would have.
    assert!(!warned(&first, Duration::ZERO));
    assert!(!warned(&second, Duration::ZERO));
    assert!(!warned(&late, Duration::ZERO));
}

/// A server that is alone hears nothing from others, so what comes during a
/// reading has to start the next one.
#[test]
fn what_comes_during_a_reading_is_not_lost() {
    let base = TempDir::new("peers");
    let process = Process::new(&base, "demand", LONG);
    models(&base, 1);
    let reads = |process: &Process, count| {
        let deadline = Instant::now() + SOON;
        while process.readings.load(Ordering::SeqCst) < count {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_micros(200));
        }
    };
    let stuck = process.driver.lock().unwrap();
    process.set_state(State::Ready);
    reads(&process, 1);
    process.announce(Need { later_bytes: 130 * GIB, ..need(0) });
    drop(stuck);
    process.logs(&["level=2", "needs 130.0 GiB, about 10.0 GiB more"]);

    // The others hear the need before the machine is read for it.
    let base = TempDir::new("peers");
    let process = Process::new(&base, "early", LONG);
    models(&base, 1);
    *process.need.lock().unwrap() = Some(need(130));
    process.set_state(State::Loading);
    until(&base, |list| list.peers.values().any(|peer| peer.status.need_bytes == 130 * GIB));
    reads(&process, 2);
    process.set_state(State::Loading);
    reads(&process, 3);
    process.started.bus.need_announced();
    process.logs(&["level=2", "needs 130.0 GiB, about 10.0 GiB more"]);
}

/// The next server hears at once what a request took, also from a server that
/// was alone at that time.
#[test]
fn a_model_that_loads_on_demand_is_read_while_alone() {
    let base = TempDir::new("peers");
    let process = Process::new(&base, "demand", BEAT);
    process.announce(Need { later_bytes: 80 * GIB, ..need(0) });
    process.set_state(State::Ready);
    let held = |gib: u64| {
        until(&base, |list| {
            list.peers.values().any(|peer| {
                peer.status.later_bytes == 80 * GIB && peer.status.held_bytes == gib * GIB
            })
        });
    };
    held(0);
    for gib in [80, 0] {
        process.held.store(gib * GIB, Ordering::Relaxed);
        held(gib);
    }
}

/// What a request took on the NPU is not to come any more. It is in the memory
/// held, but the others take only the GPU's from what they expect.
#[test]
fn what_a_request_took_on_the_npu_is_no_longer_to_come() {
    let base = TempDir::new("peers");
    let process = Process::new(&base, "media", BEAT);
    process.announce(Need { npu_bytes: 2 * GIB, later_bytes: GIB, ..need(2) });
    process.set_state(State::Ready);
    for (held, later) in [(2, 1), (3, 0), (4, 0), (2, 1)] {
        process.npu.store(held * GIB, Ordering::Relaxed);
        process.held.store(held * GIB, Ordering::Relaxed);
        until(&base, |list| {
            list.peers.values().any(|peer| {
                peer.status.npu_bytes == held * GIB && peer.status.later_bytes == later * GIB
            })
        });
    }
}

/// The driver books a large allocation at once, before its pages are taken.
/// Memory booked right after the announcement is not memory to get back.
#[test]
fn what_is_booked_after_the_announcement_hides_no_shortage() {
    let base = TempDir::new("peers");
    let process = Process::new(&base, "huge", LONG);
    models(&base, 1);
    let stuck = process.driver.lock().unwrap();
    process.announce(need(130));
    process.held.store(60 * GIB, Ordering::Relaxed);
    drop(stuck);
    process.logs(&["level=2", "needs 130.0 GiB, about 10.0 GiB more"]);
}

/// The other servers count as they were when the machine was read, however
/// long the check has to wait for the driver.
#[test]
fn others_count_as_when_the_machine_was_read() {
    let base = TempDir::new("peers");
    let own = Process::new(&base, "own", LONG);
    models(&base, 1);
    // Takes most of its need while the check waits.
    let loading = Process::new(&base, "loading", LONG);
    own.logs(&["peer_joined", "model=loading"]);
    loading.announce(need(70));
    own.logs(&["peer_changed", "model=loading"]);
    let stuck = own.driver.lock().unwrap();
    own.announce(need(60));
    loading.held.store(60 * GIB, Ordering::Relaxed);
    loading.set_state(State::Loading);
    until(&base, |list| list.peers.values().any(|peer| peer.status.held_bytes == 60 * GIB));
    drop(stuck);
    let warning = own.warning();
    assert!(warning.contains("needs 60.0 GiB, about 10.0 GiB more"), "{warning}");
}

/// A server that nobody knew when the machine was read, and that took most of
/// its need before the check: as it loads, or for a request.
#[test]
fn a_server_that_joins_after_the_machine_was_read_hides_nothing() {
    let on_demand = Need { later_bytes: 69 * GIB, ..need(1) };
    for (state, needed) in [(State::Loading, need(70)), (State::Ready, on_demand)] {
        let base = TempDir::new("peers");
        let own = Process::new(&base, "own", LONG);
        models(&base, 1);
        let stuck = own.driver.lock().unwrap();
        own.announce(need(60));
        let late = Process::new(&base, "late", LONG);
        late.held.store(60 * GIB, Ordering::Relaxed);
        late.announce(needed);
        late.set_state(state);
        until(&base, |list| {
            list.peers.values().any(|peer| {
                let told = &peer.status;
                told.held_bytes == 60 * GIB && told.has_need() && told.state == state.name()
            })
        });
        drop(stuck);
        let warning = own.warning();
        assert!(warning.contains("needs 60.0 GiB, about 10.0 GiB more"), "{warning}");
    }
}

/// The same with a model on the NPU. What it has is gone from the available
/// memory and in no number of the machine, so it counts as held and only once.
#[test]
fn npu_memory_of_a_server_that_joins_late_counts_once() {
    for (own_need, missing) in [(60, None), (70, Some("about 10.0 GiB more"))] {
        let base = TempDir::new("peers");
        let own = Process::new(&base, "own", LONG);
        models(&base, 1);
        own.available.store(60 * GIB, Ordering::Relaxed);
        let stuck = own.driver.lock().unwrap();
        own.announce(need(own_need));
        let late = Process::new(&base, "late", LONG);
        late.held.store(5 * GIB, Ordering::Relaxed);
        late.npu.store(5 * GIB, Ordering::Relaxed);
        late.announce(Need { npu_bytes: 5 * GIB, ..need(5) });
        late.set_state(State::Loading);
        until(&base, |list| list.peers.values().any(|peer| peer.status.npu_bytes == 5 * GIB));
        let readings = own.readings.load(Ordering::SeqCst);
        drop(stuck);
        if let Some(missing) = missing {
            let warning = own.warning();
            assert!(warning.contains(missing), "{warning}");
            assert!(warning.contains(") 5.0 GiB"), "{warning}");
            continue;
        }
        // The check ran before the next reading.
        own.set_state(State::Loading);
        let deadline = Instant::now() + SOON;
        while own.readings.load(Ordering::SeqCst) == readings {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        let lines: Vec<_> = own.log.try_iter().collect();
        assert!(!lines.iter().any(|line| line.starts_with("level=2 ")), "{lines:?}");
    }
}

/// The kernel counts no managed memory for a process, so what a server had
/// that ended since the machine was read is known from the bus alone.
#[test]
fn what_a_server_had_that_ends_meanwhile_is_free() {
    let base = TempDir::new("peers");
    let own = Process::new(&base, "own", LONG);
    models(&base, 1);
    let ending = Process::new(&base, "ending", LONG);
    own.logs(&["peer_joined", "model=ending"]);
    ending.announce(Need { managed_bytes: 70 * GIB, ..need(70) });
    own.logs(&["peer_changed", "model=ending"]);
    ending.set_state(State::Ready);
    own.logs(&["peer_changed", "state=ready"]);
    own.available.store(50 * GIB, Ordering::Relaxed);
    let stuck = own.driver.lock().unwrap();
    own.announce(need(125));
    drop(ending);
    own.logs(&["peer_left", "model=ending"]);
    drop(stuck);
    // Without the 70 GiB that came back it would miss 75.
    own.logs(&["level=2", "needs 125.0 GiB, about 5.0 GiB more"]);
}

/// Of two that load together at least one counts the other.
#[test]
fn two_loads_at_once_do_not_miss_each_other() {
    for _ in 0..20 {
        let base = TempDir::new("peers");
        let pair = ["a", "b"].map(|name| Process::new(&base, name, LONG));
        for process in &pair {
            process.announce(need(70));
        }
        let deadline = Instant::now() + SOON;
        let warned = |process: &Process| process.log.try_iter().any(|l| l.starts_with("level=2 "));
        while !pair.iter().any(warned) {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// A state set while a reading runs does not go with its older numbers.
#[test]
fn a_new_state_comes_with_newer_memory() {
    let base = TempDir::new("peers");
    let host = Process::new(&base, "host", LONG);
    models(&base, 1);
    let member = Process::new(&base, "member", LONG);
    host.logs(&["peer_joined", "model=member"]);
    // Wrong numbers can be replaced before the host hears them, hence often.
    for round in 1..=20 {
        let before = member.readings.load(Ordering::SeqCst);
        let driver = member.driver.lock().unwrap();
        member.set_state(State::Stopping);
        let deadline = Instant::now() + SOON;
        // One that runs already may end first.
        while member.readings.load(Ordering::SeqCst) == before {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        member.held.store(round * GIB, Ordering::Relaxed);
        let state = if round % 2 == 0 { State::Loading } else { State::Ready };
        member.set_state(state);
        drop(driver);
        let wanted = format!("state={} ", state.name());
        let line = loop {
            let line = host.log.recv_timeout(SOON).unwrap();
            if line.contains(&wanted) {
                break line;
            }
        };
        assert!(line.contains(&format!("held_mib={} ", round * 1024)), "{line}");
    }
}

/// The driver can hold up a reading for good.
#[test]
fn a_stuck_reading_holds_up_neither_the_state_nor_the_end() {
    let base = TempDir::new("peers");
    let host = Process::new(&base, "host", LONG);
    models(&base, 1);
    let member = Process::new(&base, "member", LONG);
    let driver = member.driver.clone();
    let stuck = driver.lock().unwrap();
    member.set_state(State::Ready);
    host.logs(&["peer_joined", "model=member"]);
    host.logs(&["peer_changed", "state=ready"]);
    let begin = Instant::now();
    drop(member);
    assert!(begin.elapsed() < END_WAIT, "{:?}", begin.elapsed());
    host.logs(&["peer_left", "model=member"]);
    drop(stuck);
}

#[test]
fn the_end_waits_only_a_moment_for_a_stuck_thread() {
    let (release, held_up) = channel::<()>();
    let (reached, stuck) = channel();
    let held_up = Mutex::new(held_up);
    let config = Config {
        data: PathBuf::new(),
        version: String::new(),
        kind: "llm",
        model: String::new(),
        beat: BEAT,
        log: Arc::new(move |_, _| {
            reached.send(()).unwrap();
            let _ = held_up.lock().unwrap().recv_timeout(SOON);
        }),
        memory: Arc::new(Memory::default),
        machine: Arc::new(|| None),
        cgroup: Arc::new(|| None),
    };
    let started = launch(config, "boot".to_owned(), 0).unwrap();
    stuck.recv_timeout(SOON).unwrap();
    let begin = Instant::now();
    drop(started);
    assert!(begin.elapsed() < SOON / 2, "{:?}", begin.elapsed());
    drop(release);
}

#[test]
fn processes_that_start_at_once_meet() {
    for round in 0..20 {
        let base = TempDir::new("peers");
        if round % 2 == 0 {
            // What a killed host leaves.
            drop(UnixListener::bind(directory(&base).join("bus-boot.sock")).unwrap());
            drop(UnixListener::bind(directory(&base).join("bus-boot.new")).unwrap());
        }
        let barrier = Barrier::new(5);
        let processes: Vec<_> = std::thread::scope(|scope| {
            let start = |name: usize| {
                let (barrier, base) = (&barrier, &base);
                scope.spawn(move || {
                    barrier.wait();
                    Process::new(base, &name.to_string(), LONG)
                })
            };
            let threads: Vec<_> = (0..5).map(start).collect();
            threads.into_iter().map(|thread| thread.join().unwrap()).collect()
        });
        assert_eq!(models(&base, 5), ["0", "1", "2", "3", "4"]);
        drop(processes);
    }
}

#[test]
fn the_host_ends_only_the_connection_of_who_sends_garbage() {
    let base = TempDir::new("peers");
    let host = Process::new(&base, "host", LONG);
    models(&base, 1);
    let _member = Process::new(&base, "member", LONG);
    host.logs(&["peer_joined", "model=member"]);
    let taken = status(&heard(&base).unwrap().host).json() + "\n";
    let huge = "x".repeat(STATUS_BYTES + 2);
    let two = format!("{}\n{}\n", status("abc").json(), status("abd").json());
    // One connection cannot speak for two, which it does last.
    for garbage in ["\n", "\u{0}\u{1}\n", "{\"type\":\n", &huge, &taken, &two] {
        let mut stream = dial(&base).unwrap();
        // The host may end the connection before it took everything.
        let _ = stream.get_mut().write_all(garbage.as_bytes());
        assert!(ended(stream), "{garbage}");
    }
    host.logs(&["peer_joined", "model=m "]);
    host.logs(&["peer_left", "model=m "]);
    // Cut in the middle.
    let mut cut = dial(&base).unwrap();
    cut.get_mut().write_all(&taken.as_bytes()[..20]).unwrap();
    cut.get_mut().shutdown(std::net::Shutdown::Write).unwrap();
    assert!(ended(cut));
    // Many messages take their time.
    let mut hasty = dial(&base).unwrap();
    let begin = Instant::now();
    for at in 1..=11 {
        let line = Status { pid: at, ..status("abc") }.json() + "\n";
        hasty.get_mut().write_all(line.as_bytes()).unwrap();
    }
    until(&base, |list| list.peers.get("abc").is_some_and(|peer| peer.status.pid == 11));
    assert!(begin.elapsed() >= Duration::from_millis(500), "{:?}", begin.elapsed());
    drop(hasty);
    assert_eq!(models(&base, 2), ["host", "member"]);
}

/// One who never reads and never speaks holds up nobody.
#[test]
fn a_mute_connection_ends_and_a_slow_reader_gets_the_newest_list() {
    let base = TempDir::new("peers");
    let host = Process::new(&base, "host", BEAT);
    models(&base, 1);
    assert!(ended(dial(&base).unwrap()));
    let mut slow = dial(&base).unwrap();
    slow.get_mut().write_all((status("abc").json() + "\n").as_bytes()).unwrap();
    host.logs(&["peer_joined", "model=m "]);
    // Silent, so it does not respond, but it stays.
    host.logs(&["level=1", "peer_changed", "state=not_responding", "held_mib=86016"]);
    let set = |state: State| {
        host.set_state(state);
        until(&base, |list| list.peers[&list.host].status.state == state.name());
    };
    // More lists than the connection holds unread.
    let count = 1500;
    for _ in 0..count / 2 {
        set(State::Stopping);
        set(State::Loading);
    }
    set(State::Ready);
    let mut line = String::new();
    let mut lists = 0;
    loop {
        line.clear();
        slow.read_line(&mut line).unwrap();
        if line == message::ALIVE {
            continue;
        }
        lists += 1;
        let list = read_list(&line);
        if list.peers[&list.host].status.state == "ready" {
            break;
        }
    }
    assert!(lists < count, "it got every list");
    // It speaks again.
    slow.get_mut().write_all(b"{\"type\":\"alive\"}\n").unwrap();
    host.logs(&["peer_changed", "state=ready", "held_mib=86016"]);
}

#[test]
fn a_full_bus_takes_nobody_until_a_place_is_free() {
    let base = TempDir::new("peers");
    let _host = Process::new(&base, "host", BEAT);
    models(&base, 1);
    let deadline = Instant::now() + SOON;
    let mut guests = Vec::new();
    while guests.len() < MAX_CONNECTIONS {
        assert!(Instant::now() < deadline, "{}", guests.len());
        let mut guest = dial(&base).unwrap();
        // They must speak to stay.
        let line = status(&format!("a{}", guests.len())).json() + "\n";
        // The place of a connection that just ended may not be free yet.
        if guest.get_mut().write_all(line.as_bytes()).is_ok()
            && guest.read_line(&mut String::new()).is_ok_and(|count| count != 0)
        {
            guests.push(guest);
        }
    }
    assert!(ended(dial(&base).unwrap()));
    let late = Process::new(&base, "late", BEAT);
    late.logs(&["level=1", "event=peers_unavailable"]);
    drop(guests);
    assert_eq!(models(&base, 2), ["host", "late"]);
}

/// A host that has the lock, first closes every connection and then answers
/// nothing.
#[test]
fn a_faulty_host_leaves_the_others_alone_until_it_ends() {
    let base = TempDir::new("peers");
    let lock = File::create(directory(&base).join("bus-boot.lock")).unwrap();
    lock.try_lock().unwrap();
    let listener = UnixListener::bind(directory(&base).join("bus-boot.sock")).unwrap();
    listener.set_nonblocking(true).unwrap();
    let accept = || {
        let deadline = Instant::now() + SOON;
        loop {
            match listener.accept() {
                Ok((stream, _)) => return stream,
                Err(error) => assert!(Instant::now() < deadline, "{error}"),
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    let member = Process::new(&base, "member", BEAT);
    let mut attempts = 0;
    while member.log.try_recv().is_err() {
        drop(accept());
        attempts += 1;
        // Later and later, and then it says so.
        assert!(attempts < 9);
    }
    let held = accept();
    member.logs(&["event=peers_silent"]);
    // It ends: the member takes over.
    drop((listener, held, lock));
    assert_eq!(models(&base, 1), ["member"]);
    assert!(member.log.try_iter().next().is_none());
    let data = std::fs::metadata(directory(&base)).unwrap();
    assert_eq!(data.permissions().mode() & 0o777, 0o700);
}

/// A host that takes this process and ends the connection, first at once and
/// then after a while.
#[test]
fn a_lost_host_is_tried_again_without_haste_or_noise() {
    let beat = Duration::from_millis(500);
    let base = TempDir::new("peers");
    let lock = File::create(directory(&base).join("bus-boot.lock")).unwrap();
    lock.try_lock().unwrap();
    let listener = UnixListener::bind(directory(&base).join("bus-boot.sock")).unwrap();
    let member = Process::new(&base, "member", beat);
    let take = || {
        let mut stream = BufReader::new(listener.accept().unwrap().0);
        let mut line = String::new();
        stream.read_line(&mut line).unwrap();
        stream.get_mut().write_all(list([peer(line.trim_end())]).line().as_bytes()).unwrap();
        stream
    };
    let begin = Instant::now();
    for _ in 0..6 {
        drop(take());
    }
    // 20, 40, 80, 160 and 320 ms.
    assert!(begin.elapsed() >= Duration::from_millis(500), "{:?}", begin.elapsed());
    let mut stream = take();
    // Longer than a process may be away without a word.
    for _ in 0..17 {
        std::thread::sleep(beat / 5);
        stream.get_mut().write_all(message::ALIVE.as_bytes()).unwrap();
    }
    drop((stream, listener));
    // Nobody hosts for a moment, as in a takeover.
    assert!(member.log.recv_timeout(beat / 4).is_err());
    drop(lock);
    assert_eq!(models(&base, 1), ["member"]);
    assert!(member.log.try_iter().next().is_none());
}

#[test]
fn a_host_whose_directory_went_away_starts_again() {
    let base = TempDir::new("peers");
    let first = Process::new(&base, "first", LONG);
    models(&base, 1);
    std::fs::remove_dir_all(base.join("gufo")).unwrap();
    let _second = Process::new(&base, "second", BEAT);
    models(&base, 1);
    // Its end leaves the socket of the other host alone.
    drop(first);
    assert_eq!(models(&base, 1), ["second"]);
    std::fs::remove_dir_all(base.join("gufo")).unwrap();
    assert_eq!(models(&base, 1), ["second"]);
}

#[test]
fn an_unusable_directory_is_told_once_and_tried_again() {
    use std::os::unix::fs::symlink;
    let root = TempDir::new("peers");
    root.write("file/gufo", "");
    root.write("inner/gufo/peers", "");
    symlink(root.join("made"), directory(&root.join("lock")).join("bus-boot.lock")).unwrap();
    std::fs::create_dir_all(root.join("link/gufo")).unwrap();
    symlink(directory(&root.join("target")), root.join("link/gufo/peers")).unwrap();
    std::fs::create_dir(root.join("other")).unwrap();
    symlink("/proc", root.join("other/gufo")).unwrap();
    // A host that has the lock, but refuses.
    let far = directory(&root.join("far"));
    let lock = File::create(far.join("bus-boot.lock")).unwrap();
    lock.try_lock().unwrap();
    drop(UnixListener::bind(far.join("bus-boot.sock")).unwrap());
    // Root may own all.
    let own = std::fs::metadata("/proc").unwrap().uid() == std::fs::metadata(&far).unwrap().uid();
    let other = if own { "" } else { "/other/gufo belongs to another user, with the ID " };
    let reasons = [
        ("file", ""),
        ("inner", "cannot open "),
        ("lock", "not a file"),
        ("link", "/link/gufo/peers"),
        ("other", other),
        ("far", "does not answer"),
    ];
    let processes = reasons.map(|(name, _)| Process::new(&root.join(name), name, BEAT));
    let nowhere = ["", "/proc"].map(|base| Process::new(Path::new(base), "m", BEAT));
    for (process, (_, reason)) in processes.iter().zip(reasons) {
        process.logs(&["level=1", "event=peers_unavailable", reason]);
    }
    for process in &nowhere {
        process.logs(&["level=1", "event=peers_unavailable"]);
    }
    assert!(!root.join("made").exists());
    assert_eq!(std::fs::read_dir(root.join("target/gufo/peers")).unwrap().count(), 0);
    std::fs::remove_file(root.join("file/gufo")).unwrap();
    assert_eq!(models(&root.join("file"), 1), ["file"]);
    drop(lock);
    assert_eq!(models(&root.join("far"), 1), ["far"]);
    for process in processes.iter().chain(&nowhere) {
        assert!(process.log.try_iter().next().is_none());
    }
}

/// The data directory or `gufo` in it can be a link to a larger disk, missing,
/// or deeper than the name of a socket can be long.
#[test]
fn processes_meet_in_any_data_directory() {
    use std::os::unix::fs::symlink;
    let root = TempDir::new("peers");
    std::fs::create_dir_all(root.join("disk/gufo")).unwrap();
    std::fs::create_dir(root.join("inner")).unwrap();
    symlink(root.join("disk/gufo"), root.join("inner/gufo")).unwrap();
    symlink(root.join("disk"), root.join("outer")).unwrap();
    let _linked = ["disk", "inner", "outer"].map(|name| Process::new(&root.join(name), "m", LONG));
    models(&root.join("disk"), 3);
    let long = root.join("x".repeat(120)).join("y".repeat(120));
    let _pair = ["a", "b"].map(|name| Process::new(&long, name, LONG));
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let deadline = Instant::now() + SOON;
    while runtime.block_on(bus::list(&place(&long, "boot"), SOON)).unwrap().len() != 2 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
    // As every new directory, but for the last one.
    assert_eq!(mode(&long.join("gufo")), mode(&root.join("disk/gufo")));
    assert_eq!(mode(&long.join("gufo/peers")), 0o700);
}

/// Two machines share the drive with the data directory. The files of one tell
/// the other nothing, whether or not the drive shares locks.
#[test]
fn each_machine_has_its_own_bus() {
    let base = TempDir::new("peers");
    let start = |boot, model| Process::on(boot, &base, model, BEAT);
    let processes = [start("one", "a"), start("two", "b"), start("one", "c"), start("two", "d")];
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    for (boot, wanted) in [("one", ["a", "c"]), ("two", ["b", "d"])] {
        let deadline = Instant::now() + SOON;
        loop {
            let list = runtime.block_on(bus::list(&place(&base, boot), SOON)).unwrap();
            let mut names: Vec<_> = list.into_iter().map(|peer| peer.status.model).collect();
            names.sort();
            if names == wanted {
                break;
            }
            assert!(names.len() < 2 && Instant::now() < deadline, "{boot}: {names:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    // The hosts look for their sockets every beat.
    std::thread::sleep(10 * BEAT);
    for (process, other) in processes.iter().zip(["c", "d", "a", "b"]) {
        process.logs(&["peer_joined", &format!("model={other} ")]);
        assert!(process.log.try_iter().next().is_none());
    }
}

const DAY: Duration = Duration::from_secs(24 * 60 * 60);

fn set_age(path: &Path, age: Duration) {
    File::open(path).unwrap().set_modified(SystemTime::now() - age).unwrap();
}

fn age(path: &Path) -> Duration {
    std::fs::metadata(path).unwrap().modified().unwrap().elapsed().unwrap()
}

#[test]
fn a_new_host_removes_what_old_boots_left() {
    use std::os::unix::fs::symlink;
    let base = TempDir::new("peers");
    let peers = directory(&base);
    let boot = |number: u32| format!("00000000-0000-4000-8000-{number:012}");
    let file = |name: String, days: u32| {
        std::fs::write(peers.join(&name), "").unwrap();
        set_age(&peers.join(&name), days * DAY);
        name
    };
    let socket = |name: String| {
        // The whole path may be too long for a socket.
        drop(UnixListener::bind(base.join("s")).unwrap());
        std::fs::rename(base.join("s"), peers.join(&name)).unwrap();
        name
    };
    let own = file(format!("bus-{}.lock", boot(1)), 3);
    let _old = [
        file(format!("bus-{}.lock", boot(2)), 3),
        socket(format!("bus-{}.sock", boot(2))),
        socket(format!("bus-{}.new", boot(2))),
        file(format!("bus-{}.lock", boot(3)), 3),
    ];
    let mut kept = vec![
        own.clone(),
        // Another machine that runs.
        file(format!("bus-{}.lock", boot(4)), 1),
        socket(format!("bus-{}.sock", boot(4))),
        // Its clock is ahead.
        file(format!("bus-{}.lock", boot(5)), 0),
        // Not names of the bus, or not its files.
        file("notes.lock".to_owned(), 3),
        file("bus-1.lock".to_owned(), 3),
        file(format!("bus-{}.lock", "0".repeat(36)), 3),
        file(format!("bus-{}.lock.old", boot(6)), 3),
        file(format!("my-bus-{}.lock", boot(6)), 3),
        file(format!("bus-{}.sock", boot(3)), 3),
        format!("bus-{}.lock", boot(7)),
        format!("bus-{}.lock", boot(8)),
    ];
    let ahead = File::open(peers.join(&kept[3])).unwrap();
    ahead.set_modified(SystemTime::now() + 30 * DAY).unwrap();
    std::fs::create_dir(peers.join(&kept[10])).unwrap();
    set_age(&peers.join(&kept[10]), 3 * DAY);
    base.write("target", "");
    set_age(&base.join("target"), 3 * DAY);
    symlink(base.join("target"), peers.join(&kept[11])).unwrap();

    let host = Process::on(&boot(1), &base, "host", LONG);
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let deadline = Instant::now() + SOON;
    // It answers when it has cleaned up.
    while runtime.block_on(bus::list(&place(&base, &boot(1)), SOON)).unwrap().is_empty() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    kept.push(format!("bus-{}.sock", boot(1)));
    kept.sort();
    let names = std::fs::read_dir(&peers).unwrap().map(|entry| entry.unwrap().file_name());
    let mut names: Vec<_> = names.map(|name| name.into_string().unwrap()).collect();
    names.sort();
    assert_eq!(names, kept);
    assert!(base.join("target").exists());
    assert!(age(&peers.join(&own)) < DAY);
    assert!(host.log.try_iter().next().is_none());
}

#[test]
fn a_host_keeps_its_files_recent_and_comes_back_without_them() {
    let base = TempDir::new("peers");
    let lock = directory(&base).join("bus-boot.lock");
    let _processes = ["a", "b"].map(|name| Process::new(&base, name, BEAT));
    models(&base, 2);
    for age_before in [2 * DAY / 24, 3 * DAY] {
        set_age(&lock, age_before);
        let deadline = Instant::now() + SOON;
        while age(&lock) >= DAY / 24 {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    // Another machine removed them while this one was suspended. A process that
    // starts right then can become a second host, but not for long.
    for name in ["c", "d", "e"] {
        std::fs::remove_file(directory(&base).join("bus-boot.sock")).unwrap();
        std::fs::remove_file(&lock).unwrap();
        let process = Process::new(&base, name, BEAT);
        models(&base, 3);
        assert!(lock.exists());
        drop(process);
        models(&base, 2);
    }
}

#[test]
fn a_reading_that_hangs_ends_in_time() {
    let (release, hang) = channel::<()>();
    let begin = Instant::now();
    let found = within(BEAT, move || Ok(hang.recv().is_ok()));
    assert!(found.unwrap_err().to_string().contains("does not respond"));
    assert!(begin.elapsed() < SOON);
    drop(release);
    assert_eq!(within(SOON, || Ok(7)).unwrap(), 7);
    assert_eq!(bus::boot_id().unwrap().len(), 36);
}

#[test]
fn who_does_not_take_part_can_read_the_list() {
    let base = TempDir::new("peers");
    let list = || {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        runtime.block_on(bus::list(&place(&base, "boot"), Duration::ZERO))
    };
    assert_eq!(list().unwrap(), []);
    let host = Process::new(&base, "host", LONG);
    models(&base, 1);
    let member = Process::new(&base, "member", LONG);
    host.logs(&["peer_joined", "model=member"]);
    let mut names: Vec<_> = list().unwrap().into_iter().map(|peer| peer.status.model).collect();
    names.sort();
    assert_eq!(names, ["host", "member"]);
    // Reading it left no trace.
    assert!(host.log.try_iter().next().is_none());
    drop(member);
    models(&base, 1);
    // The last one takes its socket along.
    assert!(directory(&base).join("bus-boot.sock").exists());
    drop(host);
    // On a slow machine it ends only after `drop` stopped waiting for it.
    let deadline = Instant::now() + SOON;
    while directory(&base).join("bus-boot.sock").exists() {
        assert!(Instant::now() < deadline, "the last one left its socket");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(list().unwrap(), []);
    drop(UnixListener::bind(directory(&base).join("bus-boot.sock")).unwrap());
    assert_eq!(list().unwrap(), []);
}

/// Between two hosts the socket breaks a connection off and then refuses all.
/// Who asks then gets the list of the next host, not an empty one.
#[test]
fn the_list_survives_a_change_of_the_host() {
    let base = TempDir::new("peers");
    let socket = directory(&base).join("bus-boot.sock");
    let ending = UnixListener::bind(&socket).unwrap();
    std::thread::scope(|scope| {
        let asking = scope.spawn(|| {
            let runtime =
                tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            runtime.block_on(bus::list(&place(&base, "boot"), SOON))
        });
        let asked = ending.accept().unwrap();
        drop((ending, asked));
        // Time for it to be refused as well, and then to find no socket: a
        // server that ends right after it took over takes the socket along.
        std::thread::sleep(Duration::from_millis(60));
        std::fs::remove_file(&socket).unwrap();
        std::thread::sleep(Duration::from_millis(60));
        let _next = Process::new(&base, "next", LONG);
        let list = asking.join().unwrap().unwrap();
        assert_eq!(list.len(), 1);
    });
}

/// A need with `host` GiB of host memory.
fn hosted(gib: u64, host: u64) -> Need {
    Need { host_bytes: host * GIB, ..need(gib) }
}

const BELOW: &str = "below the memory limit of this process's cgroup";

/// A cgroup with a limit of 32 GiB and `free` GiB left below it.
fn room(free: u64) -> CgroupRoom {
    CgroupRoom { limit_bytes: 32 * GIB, room_bytes: free * GIB }
}

/// No warning comes within a few beats.
fn assert_no_warning(process: &Process) {
    let end = Instant::now() + BEAT * 5;
    while let Some(wait) = end.checked_duration_since(Instant::now()) {
        if let Ok(line) = process.log.recv_timeout(wait) {
            assert!(!line.starts_with("level=2 "), "{line}");
        }
    }
}

#[test]
fn a_server_warns_when_host_memory_exceeds_its_cgroup() {
    let base = TempDir::new("peers");
    let process = Process::new(&base, "bound", LONG);
    models(&base, 1);
    *process.room.lock().unwrap() = Some(room(30));
    process.announce(hosted(45, 40));
    let line = process.warning();
    assert!(line.contains(BELOW), "{line}");
    assert!(
        line.contains("40.0 GiB of what it needs counts against the limit of 32.0 GiB"),
        "{line}"
    );
    assert!(line.contains("about 10.0 GiB more than is free below it"), "{line}");
    assert!(line.contains("by at least 10.0 GiB"), "{line}");
    assert_no_warning(&process);
}

#[test]
fn a_server_with_room_below_its_cgroup_limit_says_nothing() {
    let base = TempDir::new("peers");
    let process = Process::new(&base, "roomy", LONG);
    models(&base, 1);
    *process.room.lock().unwrap() = Some(room(40));
    process.announce(hosted(45, 40));
    assert_no_warning(&process);
}

#[test]
fn a_need_without_an_error_says_nothing_of_the_cgroup() {
    let base = TempDir::new("peers");
    let process = Process::new(&base, "unsure", LONG);
    models(&base, 1);
    *process.room.lock().unwrap() = Some(room(30));
    process.announce(Need { error_bytes: None, ..hosted(45, 40) });
    assert_no_warning(&process);
}

/// The check of a cgroup with `free` GiB left below its limit, with no bus,
/// and the lines it logs.
fn without_a_bus(free: u64) -> (CgroupCheck, Receiver<String>) {
    let (line, lines) = channel();
    let log: Arc<Log> = Arc::new(move |level, text| {
        let _ = line.send(format!("level={level} {}", std::str::from_utf8(text).unwrap()));
    });
    (CgroupCheck::new(log, Arc::new(move || Some(room(free)))), lines)
}

#[test]
fn the_cgroup_is_checked_without_a_bus() {
    let (check, lines) = without_a_bus(30);
    announce(&check, None, Some(hosted(45, 40)));
    let line = lines.try_recv().unwrap();
    assert!(line.starts_with("level=2 ") && line.contains(BELOW), "{line}");
}

#[test]
fn only_the_first_need_is_checked_against_the_cgroup() {
    let (check, lines) = without_a_bus(30);
    announce(&check, None, Some(hosted(45, 40)));
    announce(&check, None, Some(hosted(45, 41)));
    assert!(lines.try_recv().is_ok());
    assert!(lines.try_recv().is_err());
}

#[test]
fn a_short_machine_and_cgroup_each_get_a_line() {
    let base = TempDir::new("peers");
    let process = Process::new(&base, "both", LONG);
    models(&base, 1);
    *process.room.lock().unwrap() = Some(room(30));
    process.announce(hosted(130, 40));
    let (first, second) = (process.warning(), process.warning());
    assert!(first.contains(BELOW), "{first}");
    assert!(
        second
            .contains("Not enough memory for this model: it needs 130.0 GiB, about 10.0 GiB more"),
        "{second}"
    );
    assert!(!second.contains(BELOW), "{second}");
    assert_no_warning(&process);
}
