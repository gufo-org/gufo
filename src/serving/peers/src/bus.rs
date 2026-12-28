//! The bus itself. The file `bus-<boot ID>.lock` decides who hosts it: the
//! process that holds the lock, which the kernel frees when it ends in any way.
//! Only the host touches `bus-<boot ID>.sock`, always with the lock held, so no
//! process can take away the socket of another: it replaces a stale one, and
//! removes its own when it ends as the last one on the bus. The lock file stays,
//! as a new one could be locked beside the old.
//!
//! The boot ID gives each machine a bus of its own on a drive that several
//! share, where a socket reaches nobody on another machine and a lock may not
//! either. The host keeps the modification time of its lock file recent, and
//! whoever becomes a host removes the files of boots without a recent one
//! ([`clean`]). Should they still be in use, as on a machine that was suspended
//! or whose clock is wrong, their host sees that its socket is gone and starts
//! again. It looks every beat, but a network drive may answer from a cache that
//! is about a minute old.
//!
//! Every process runs [`meet`]: it connects to the host, or hosts itself when
//! nobody does. The host passes everybody's status on ([`Host`]); all it knows
//! the others know as well, so any of them can take over.

use crate::fit::shortage;
use crate::message::{
    self, ALIVE, LIST_BYTES, List, MAX_CONNECTIONS, Message, Peer, Peers, STATUS_BYTES, Status,
};
use crate::server::within;
use crate::{Config, Machine, Memory, State};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fs::{self, DirBuilder, File, OpenOptions, Permissions, TryLockError};
use std::io::{self, Read as _};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, SystemTime};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream, unix::OwnedReadHalf};
use tokio::sync::{Notify, watch};
use tokio::task::JoinSet;
use tokio::time::{Instant, interval_at, sleep, timeout};

const DEBUG: u32 = 0;
pub(crate) const INFO: u32 = 1;
const WARN: u32 = 2;
/// The smallest change of a process's memory that it tells.
const STEP_BYTES: u64 = 256 << 20;
/// The first wait between two attempts to take part; it doubles up to a beat.
const WAIT: Duration = Duration::from_millis(20);
/// After this time a memory reading counts as stuck.
const STUCK: Duration = Duration::from_secs(1);
/// Between two messages the host reads from one process.
const PACE: Duration = Duration::from_millis(50);

fn locked<T>(value: &Mutex<T>) -> MutexGuard<'_, T> {
    value.lock().unwrap_or_else(PoisonError::into_inner)
}

/// This process on the bus.
pub(crate) struct Bus {
    config: Config,
    place: Place,
    weight_bytes: u64,
    state: Mutex<State>,
    own: watch::Sender<Status>,
    /// The last list, without this process.
    others: Mutex<List>,
    /// The host has told everybody the need of this process. Whoever told
    /// theirs before is in the list by then, so of two servers that start
    /// together at least one counts the other.
    need_heard: AtomicBool,
    /// The machine and the others when the model first told its need, before it
    /// allocated. The driver books a large allocation at once and takes its
    /// pages over seconds: read in between, it looks like memory that others
    /// can return.
    before_load: OnceLock<Option<(Machine, List)>>,
    /// The memory should be read now.
    wake: Notify,
    stop: Notify,
}

impl Bus {
    pub(crate) fn new(config: Config, boot: String, weight_bytes: u64) -> io::Result<Self> {
        let mut random = [0; 16];
        File::open("/dev/urandom")?.read_exact(&mut random)?;
        let own = Status {
            id: random.iter().map(|byte| format!("{byte:02x}")).collect(),
            pid: std::process::id().into(),
            version: config.version.clone(),
            kind: config.kind.to_owned(),
            model: config.model.chars().take(128).collect(),
            state: String::new(),
            held_bytes: 0,
            npu_bytes: 0,
            need_npu_bytes: 0,
            expected_bytes: 0,
            need_bytes: 0,
            managed_bytes: 0,
            need_error_bytes: None,
            later_bytes: 0,
            releasable_bytes: Some(0),
        };
        let bus = Self {
            place: Place { data: config.data.clone(), boot },
            config,
            weight_bytes,
            state: Mutex::new(State::Loading),
            own: watch::Sender::new(own),
            others: Mutex::default(),
            need_heard: AtomicBool::new(false),
            before_load: OnceLock::new(),
            wake: Notify::new(),
            stop: Notify::new(),
        };
        bus.tell(State::Loading, Memory::default());
        Ok(bus)
    }

    /// The others hear it with the memory at that time, once that is read.
    pub(crate) fn set_state(&self, state: State) {
        *locked(&self.state) = state;
        self.wake.notify_one();
    }

    /// The load waits for this, but no longer than a stuck driver may take.
    pub(crate) fn need_announced(&self) {
        self.before_load.get_or_init(|| {
            let machine = self.config.machine.clone();
            let machine = within(STUCK, move || Ok(machine())).ok().flatten()?;
            Some((machine, locked(&self.others).clone()))
        });
        self.wake.notify_one();
    }

    pub(crate) fn stop(&self) {
        self.stop.notify_one();
    }

    /// Tells the others what changed, if it is worth telling.
    fn tell(&self, state: State, memory: Memory) {
        let expected = match state {
            State::Loading => {
                let need = memory.need.map_or(self.weight_bytes, |need| need.bytes);
                need.saturating_sub(memory.held_bytes).saturating_sub(memory.managed_bytes)
            }
            State::Ready => memory.promised_bytes,
            State::Stopping => 0,
        };
        // More can fall back to managed memory during a load than was planned. It
        // is gone from the machine already, so the others must not wait for it.
        // Once ready, the need has been corrected, and what is taken beside it
        // comes and goes.
        let taken = if state == State::Loading { memory.managed_bytes } else { 0 };
        let (need, managed) = memory.need.map_or(((0, None, 0), 0), |need| {
            // The others compare what is to come with the GPU memory held, which
            // does not show what a request took on the NPU.
            let on_npu = memory.npu_bytes.saturating_sub(need.npu_bytes);
            let later = need.later_bytes.saturating_sub(on_npu);
            ((need.bytes, need.error_bytes, later), need.managed_bytes.max(taken))
        });
        self.own.send_if_modified(|own| {
            let moved = own.held_bytes.abs_diff(memory.held_bytes) >= STEP_BYTES
                || own.expected_bytes.abs_diff(expected) >= STEP_BYTES
                || own.managed_bytes.abs_diff(managed) >= STEP_BYTES
                || own.releasable_bytes.unwrap_or(0).abs_diff(memory.releasable_bytes)
                    >= STEP_BYTES;
            let known = (own.need_bytes, own.need_error_bytes, own.later_bytes) == need;
            if own.state == state.name() && !moved && known {
                return false;
            }
            state.name().clone_into(&mut own.state);
            (own.held_bytes, own.expected_bytes) = (memory.held_bytes, expected);
            (own.need_bytes, own.need_error_bytes, own.later_bytes) = need;
            own.managed_bytes = managed;
            own.npu_bytes = memory.npu_bytes;
            own.need_npu_bytes = memory.need.map_or(0, |need| need.npu_bytes);
            own.releasable_bytes = Some(memory.releasable_bytes);
            true
        });
    }

    /// How long a connection may be silent.
    fn silence(&self) -> Duration {
        self.config.beat * 3
    }

    fn info(&self, line: &str) {
        (self.config.log)(INFO, line.as_bytes());
    }

    /// Takes over a list and logs what is new in it. Whether this process is
    /// in it.
    fn learn(&self, mut list: List) -> bool {
        let taken = list.peers.remove(&self.own.borrow().id);
        let mut others = locked(&self.others);
        let count = list.peers.len();
        let log = |level: u32, event: &str, peer: &Peer| {
            let Status { pid, version, kind, model, held_bytes, expected_bytes, .. } = &peer.status;
            let state = if peer.responding { &peer.status.state } else { "not_responding" };
            let (held, expected) = (held_bytes >> 20, expected_bytes >> 20);
            let line = format!(
                "event=peer_{event} kind={kind} model={model} state={state} held_mib={held} \
                 expected_mib={expected} version={version} pid={pid} peers={count}"
            );
            (self.config.log)(level, line.as_bytes());
        };
        for (_, gone) in others.peers.iter().filter(|(id, _)| !list.peers.contains_key(*id)) {
            log(INFO, "left", gone);
        }
        for (id, peer) in &list.peers {
            match others.peers.get(id) {
                None => log(INFO, "joined", peer),
                Some(before) if before == peer => {}
                Some(before) => {
                    let same = before.status.state == peer.status.state
                        && before.responding == peer.responding;
                    log(if same { DEBUG } else { INFO }, "changed", peer);
                }
            }
        }
        if others.peers.is_empty() && count != 0 {
            self.wake.notify_one();
        }
        *others = list;
        drop(others);
        if taken.as_ref().is_some_and(|own| own.status.has_need())
            && !self.need_heard.swap(true, Ordering::AcqRel)
        {
            self.wake.notify_one();
        }
        taken.is_some()
    }

    /// Warns when the model that this process loads does not fit.
    fn check_fit(&self, own: Memory) {
        let Some(Some((machine, before))) = self.before_load.get() else { return };
        // As at that time: nothing of the model was taken yet.
        let own = Memory { held_bytes: 0, npu_bytes: 0, managed_bytes: 0, ..own };
        let others = as_before(before, &locked(&self.others));
        let found = shortage(self.config.kind, &own, machine, others.values());
        if let Some(found) = found {
            (self.config.log)(WARN, found.text().as_bytes());
        }
    }
}

/// The others with the memory they had `before`, to go with the machine as it
/// was then. What they need and who joined is taken from `now`, as they may have
/// told it since. Whoever left or stops since then returns what it had. A server
/// that still takes memory and was not known then counts with no GPU memory held: what it had
/// already is in the machine's GPU memory, which makes up for it. Its NPU memory
/// is not in there and stays held.
fn as_before(before: &List, now: &List) -> Peers {
    let mut others = now.peers.clone();
    for (id, peer) in &mut others {
        if !before.peers.contains_key(id) && peer.status.takes_more() {
            peer.status.held_bytes = peer.status.npu_bytes;
        }
    }
    for (id, then) in &before.peers {
        let peer = others.entry(id.clone()).or_insert_with(|| {
            let mut gone = then.clone();
            State::Stopping.name().clone_into(&mut gone.status.state);
            gone
        });
        peer.status.held_bytes = then.status.held_bytes;
        peer.status.npu_bytes = then.status.npu_bytes;
        peer.status.releasable_bytes = then.status.releasable_bytes;
        if peer.status.state != State::Stopping.name() {
            peer.status.state.clone_from(&then.status.state);
        }
    }
    others
}

/// Runs until [`Bus::stop`].
pub(crate) async fn run(bus: &Arc<Bus>) {
    tokio::select! {
        () = bus.stop.notified() => {}
        () = meet(bus) => {}
        () = measure(bus) => {}
    }
}

/// Reads the memory while somebody listens, at every new state, and always for a
/// model that loads on demand. The driver can hold up a reading, so another
/// thread does it.
async fn measure(bus: &Bus) {
    let mut last = Memory::default();
    let mut checked = false;
    // The wait at the end took a wake: the need or a new state came during the
    // last reading, which did not have it.
    let mut woken = false;
    loop {
        // What a request takes of `later_bytes` is held from then on. The next
        // server would count it twice if it heard an old reading.
        let on_demand = last.need.is_some_and(|need| need.later_bytes > 0);
        if !woken && !on_demand && locked(&bus.others).peers.is_empty() {
            bus.wake.notified().await;
        }
        let state = *locked(&bus.state);
        let memory = bus.config.memory.clone();
        let mut reading = tokio::task::spawn_blocking(move || memory());
        let read = loop {
            match timeout(STUCK, &mut reading).await {
                Ok(read) => break read,
                // A new state goes with the last known memory.
                Err(_) => bus.tell(*locked(&bus.state), last),
            }
        };
        last = read.unwrap_or(last);
        // A state set meanwhile woke this task and is told with the next
        // reading, as this one may be older.
        if *locked(&bus.state) == state {
            bus.tell(state, last);
        }
        // A model that loads on demand is ready at once, and most of what it
        // needs is still to come.
        let to_come = match state {
            State::Loading => true,
            State::Ready => last.need.is_some_and(|need| need.later_bytes > 0),
            State::Stopping => false,
        };
        // The need can be heard before the machine is read for it; that wakes
        // this task again. A need that was never measured is no reason to warn.
        let known = bus.before_load.get().is_some()
            && bus.need_heard.load(Ordering::Acquire)
            && last.need.is_some_and(|need| need.error_bytes.is_some());
        if !checked && to_come && known {
            checked = true;
            bus.check_fit(last);
        }
        woken = timeout(bus.config.beat / 2, bus.wake.notified()).await.is_ok();
    }
}

/// Takes part again and again. Says once why it cannot.
async fn meet(bus: &Arc<Bus>) {
    let (mut wait, mut last, mut told) = (WAIT, Instant::now(), false);
    loop {
        let begin = Instant::now();
        match attend(bus).await {
            Ok(()) => {
                (last, told) = (Instant::now(), false);
                // Not when a faulty host or member ends it again and again.
                if begin.elapsed() >= bus.config.beat {
                    wait = WAIT;
                }
            }
            Err(error) if !told && last.elapsed() > bus.silence() => {
                told = true;
                bus.info(&format!("event=peers_unavailable reason=\"{error}\""));
            }
            Err(_) => {}
        }
        sleep(wait).await;
        wait = bus.config.beat.min(wait * 2);
    }
}

/// Is a member or the host until that ends, or fails to become either.
async fn attend(bus: &Arc<Bus>) -> io::Result<()> {
    if let Ok(stream) = connect(&bus.place).await {
        return member(bus, stream).await;
    }
    let directory = Directory::make(&bus.place)?;
    let lock = take_lock(&directory)?;
    host(bus, directory, lock).await
}

/// The user of this process.
fn user() -> io::Result<u32> {
    fs::metadata("/proc/self").map(|data| data.uid())
}

fn same_user(stream: &UnixStream) -> io::Result<()> {
    if stream.peer_cred()?.uid() == user()? {
        return Ok(());
    }
    Err(io::Error::other("the other process has another user"))
}

/// Where a bus is.
pub(crate) struct Place {
    /// As in [`Config`].
    pub(crate) data: PathBuf,
    pub(crate) boot: String,
}

/// How old the lock file of a running host gets.
const REFRESH: Duration = Duration::from_secs(60 * 60);
/// A lock file this old belongs to a boot that is over.
const ABANDONED: Duration = Duration::from_secs(2 * 24 * 60 * 60);

/// The ID of this boot of the machine, the same in its Podman and Docker
/// containers. A container with an ID of its own has a bus of its own.
pub(crate) fn boot_id() -> io::Result<String> {
    let id = fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .map_err(|error| io::Error::new(error.kind(), format!("no boot ID: {error}")))?;
    let id = id.trim_end();
    // It becomes part of file names.
    if is_boot_id(id) {
        return Ok(id.to_owned());
    }
    Err(io::Error::other("the boot ID is malformed"))
}

fn is_boot_id(id: &str) -> bool {
    id.len() == 36
        && id.bytes().enumerate().all(|(at, byte)| match at {
            8 | 13 | 18 | 23 => byte == b'-',
            _ => byte.is_ascii_hexdigit(),
        })
}

/// `path` for a message, without what could end its quotes or its line.
fn shown(path: &Path) -> String {
    path.display().to_string().escape_debug().to_string()
}

/// An error unless `path`, which `found` is about, belongs to this user.
fn own(path: &Path, found: &fs::Metadata) -> io::Result<()> {
    if found.uid() == user()? {
        return Ok(());
    }
    let (path, owner) = (shown(path), found.uid());
    Err(io::Error::other(format!("{path} belongs to another user, with the ID {owner}")))
}

async fn connect(place: &Place) -> io::Result<UnixStream> {
    let directory = Directory::open(place)?;
    let stream = UnixStream::connect(directory.entry("sock")).await?;
    same_user(&stream)?;
    Ok(stream)
}

/// The directory of the bus, held open.
struct Directory {
    path: PathBuf,
    file: File,
    boot: String,
}

impl Directory {
    /// The data directory and `gufo` in it may be links, as to a larger disk.
    /// `peers` must be a real directory of this user.
    fn open(place: &Place) -> io::Result<Self> {
        if place.data.as_os_str().is_empty() {
            return Err(io::Error::other("the user data directory is unknown"));
        }
        let path = place.data.join("gufo/peers");
        // These flags also refuse a pipe, which would block, without opening it.
        let flags = libc::O_DIRECTORY | libc::O_NOFOLLOW;
        let file =
            OpenOptions::new().read(true).custom_flags(flags).open(&path).map_err(|error| {
                io::Error::new(error.kind(), format!("cannot open {}: {error}", shown(&path)))
            })?;
        own(&path, &file.metadata()?)?;
        Ok(Self { path, file, boot: place.boot.clone() })
    }

    /// Opens it and makes what is missing, but nothing in a directory of another
    /// user: the server of root would lock out those of the user, for good.
    fn make(place: &Place) -> io::Result<Self> {
        let directory = match Self::open(place) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let gufo = place.data.join("gufo");
                // What `gufo` will be made in may belong to the system.
                let parent =
                    gufo.ancestors().find_map(|path| Some((path, fs::metadata(path).ok()?)));
                if let Some((path, found)) = parent
                    && (path == gufo || found.uid() != 0)
                {
                    own(path, &found)?;
                }
                fs::create_dir_all(&gufo)?;
                match DirBuilder::new().mode(0o700).create(gufo.join("peers")) {
                    Err(error) if error.kind() != io::ErrorKind::AlreadyExists => Err(error),
                    _ => Self::open(place),
                }
            }
            found => found,
        }?;
        directory.file.set_permissions(Permissions::from_mode(0o700))?;
        Ok(directory)
    }

    fn name(&self, kind: &str) -> String {
        format!("bus-{}.{kind}", self.boot)
    }

    /// The path of `name` in the open directory.
    fn at(&self, name: &str) -> PathBuf {
        format!("/proc/self/fd/{}/{name}", self.file.as_raw_fd()).into()
    }

    /// The path of a file of the bus that is the same whatever happens to the
    /// directory's own path, and that is short: a socket's has at most 107 bytes.
    fn entry(&self, kind: &str) -> PathBuf {
        self.at(&self.name(kind))
    }
}

/// The lock of the host; an error when another process has it.
fn take_lock(directory: &Directory) -> io::Result<File> {
    let path = directory.entry("lock");
    // Opening a pipe would block, and a link leads elsewhere.
    if fs::symlink_metadata(&path).is_ok_and(|found| !found.is_file()) {
        return Err(io::Error::other("the lock is not a file"));
    }
    let file =
        OpenOptions::new().write(true).create(true).truncate(false).mode(0o600).open(path)?;
    match file.try_lock() {
        Err(TryLockError::WouldBlock) => {
            Err(io::Error::other("the server that keeps the list does not answer"))
        }
        locked => locked.map(|()| file).map_err(io::Error::from),
    }
}

/// Tells other machines that the host with this lock file runs.
fn refresh(lock: &File) {
    let modified = lock.metadata().and_then(|data| data.modified());
    // A time in the future is no better than an old one.
    let recent = |time: SystemTime| time.elapsed().is_ok_and(|age| age < REFRESH);
    if !modified.is_ok_and(recent) {
        let _ = lock.set_modified(SystemTime::now());
    }
}

/// Removes what other boots left, of this machine or of another that shares the
/// directory. The lock file goes last, so that a clean-up that was cut short is
/// finished by the next.
fn clean(directory: &Directory) -> io::Result<()> {
    for entry in fs::read_dir(directory.at(""))?.flatten() {
        let name = entry.file_name();
        let boot = name.to_str().and_then(|name| name.strip_prefix("bus-")?.strip_suffix(".lock"));
        let Some(boot) = boot.filter(|boot| is_boot_id(boot) && *boot != directory.boot) else {
            continue;
        };
        // Neither this nor the removal follows a link.
        let abandoned = entry.metadata().is_ok_and(|found| {
            let age = found.modified().ok().and_then(|time| time.elapsed().ok());
            found.is_file() && age.is_some_and(|age| age >= ABANDONED)
        });
        if !abandoned {
            continue;
        }
        for kind in ["sock", "new"] {
            let path = directory.at(&format!("bus-{boot}.{kind}"));
            if fs::symlink_metadata(&path).is_ok_and(|found| found.file_type().is_socket()) {
                let _ = fs::remove_file(path);
            }
        }
        let _ = fs::remove_file(entry.path());
    }
    Ok(())
}

/// Device, inode number and modification time of a file. The next file may get
/// the inode number of a removed one.
type Identity = (u64, u64, i64, i64);

/// Which file is at `path`.
fn identity(path: &Path) -> io::Result<Identity> {
    fs::symlink_metadata(path).map(|data| (data.dev(), data.ino(), data.mtime(), data.mtime_nsec()))
}

/// Listens at the socket, for the holder of the lock. The socket takes its
/// name when it already listens: until then others find none, or a stale one.
fn bind(directory: &Directory) -> io::Result<(UnixListener, Identity)> {
    let new = directory.entry("new");
    // A process killed right here may have left it.
    let _ = fs::remove_file(&new);
    let listener = UnixListener::bind(&new)?;
    fs::set_permissions(&new, Permissions::from_mode(0o600))?;
    let socket = identity(&new)?;
    fs::rename(&new, directory.entry("sock"))?;
    Ok((listener, socket))
}

/// The next line without its end; `None` when the connection ended, also in
/// the middle of a line, or the line is too long.
async fn read_line(reader: &mut BufReader<OwnedReadHalf>, limit: usize) -> Option<Vec<u8>> {
    let mut line = Vec::new();
    // The end of the line may come on top.
    reader.take(limit as u64 + 1).read_until(b'\n', &mut line).await.ok()?;
    (line.pop() == Some(b'\n')).then_some(line)
}

/// Writes the newest value whenever there is a new one, and otherwise that
/// the process is alive. A slow reader misses values in between, never the
/// last one. Returns when the connection ended.
async fn speak<T>(
    mut to: impl AsyncWrite + Unpin,
    mut values: watch::Receiver<T>,
    beat: Duration,
    line: impl Fn(&T) -> String,
) {
    loop {
        let mut next = line(&values.borrow_and_update());
        loop {
            if to.write_all(next.as_bytes()).await.is_err() {
                return;
            }
            match timeout(beat, values.changed()).await {
                Ok(Ok(())) => break,
                Ok(Err(_)) => return,
                Err(_) => ALIVE.clone_into(&mut next),
            }
        }
    }
}

/// Takes part until the host is gone; an error if that never took it. A silent
/// host keeps its lock, so nobody replaces it: this process is alone until the
/// host goes on or ends.
async fn member(bus: &Bus, stream: UnixStream) -> io::Result<()> {
    let (from, to) = stream.into_split();
    let taken = Cell::new(false);
    let hear = async {
        let mut reader = BufReader::new(from);
        loop {
            let mut next = pin!(read_line(&mut reader, LIST_BYTES));
            let line = match timeout(bus.silence(), &mut next).await {
                Ok(line) => line,
                Err(_) => {
                    bus.info("event=peers_silent reason=host_not_responding");
                    let line = next.await;
                    if line.is_some() {
                        bus.info("event=peers_back");
                    }
                    line
                }
            };
            match line.map(|line| message::read(&line, true)) {
                Some(Ok(Message::Members(list))) => taken.set(bus.learn(list) || taken.get()),
                Some(Ok(_)) => {}
                Some(Err(_)) | None => return,
            }
        }
    };
    tokio::select! {
        () = hear => {}
        () = speak(to, bus.own.subscribe(), bus.config.beat, |own| own.json() + "\n") => {}
    }
    if taken.get() {
        return Ok(());
    }
    Err(io::Error::other("the host does not take this process"))
}

/// A process in the host's list.
struct Seat {
    peer: Peer,
    /// The connection it speaks on; `None` for one that the last host knew
    /// and that has not come back yet.
    connection: Option<u64>,
}

/// The host's own connection.
const SELF: u64 = 0;

/// What the host's connections share.
struct Host {
    bus: Arc<Bus>,
    seats: Mutex<BTreeMap<String, Seat>>,
    list: watch::Sender<String>,
}

impl Host {
    /// Sends the list if `edit` changed it. Changes come one after the other.
    fn change(&self, edit: impl FnOnce(&mut BTreeMap<String, Seat>) -> bool) {
        let mut seats = locked(&self.seats);
        if !edit(&mut seats) {
            return;
        }
        let list = List {
            host: self.bus.own.borrow().id.clone(),
            peers: seats.iter().map(|(id, seat)| (id.clone(), seat.peer.clone())).collect(),
        };
        self.list.send_replace(list.line());
        self.bus.learn(list);
    }

    /// Takes a status; false when another connection has its ID.
    fn seat(&self, peer: Peer, connection: u64) -> bool {
        let mut free = true;
        self.change(|seats| {
            let id = peer.status.id.clone();
            let before = seats.get(&id);
            free = before.and_then(|seat| seat.connection).is_none_or(|other| other == connection);
            let new = before.is_none_or(|seat| seat.peer != peer);
            if free {
                seats.insert(id, Seat { peer, connection: Some(connection) });
            }
            free && new
        });
        free
    }

    fn responding(&self, connection: u64, responding: bool) {
        self.change(|seats| {
            let seat = seats.values_mut().find(|seat| seat.connection == Some(connection));
            seat.is_some_and(|seat| {
                std::mem::replace(&mut seat.peer.responding, responding) != responding
            })
        });
    }

    fn remove(&self, connection: Option<u64>) {
        self.change(|seats| {
            let before = seats.len();
            seats.retain(|_, seat| seat.connection != connection);
            seats.len() != before
        });
    }

    async fn hear(&self, from: OwnedReadHalf, connection: u64) {
        let mut reader = BufReader::new(from);
        let mut id = None;
        loop {
            let mut next = pin!(read_line(&mut reader, STATUS_BYTES));
            let line = match timeout(self.bus.silence(), &mut next).await {
                Ok(line) => line,
                // Not a process that takes part.
                Err(_) if id.is_none() => return,
                Err(_) => {
                    self.responding(connection, false);
                    next.await
                }
            };
            match line.map(|line| message::read(&line, false)) {
                Some(Ok(Message::Status(peer))) => {
                    let new = peer.status.id.clone();
                    if *id.get_or_insert_with(|| new.clone()) != new || !self.seat(peer, connection)
                    {
                        return;
                    }
                }
                Some(Ok(_)) => self.responding(connection, true),
                Some(Err(_)) | None => return,
            }
            sleep(PACE).await;
        }
    }

    async fn serve(self: Arc<Self>, stream: UnixStream, connection: u64) {
        let (from, to) = stream.into_split();
        tokio::select! {
            () = self.hear(from, connection) => {}
            () = speak(to, self.list.subscribe(), self.bus.config.beat, String::clone) => {}
        }
        self.remove(Some(connection));
    }
}

/// Removes the socket when the last process on the bus ends, so that nobody
/// waits for the next host. With others there it stays: one of them takes over.
/// Dropped before the lock, so no other host has put its own there by then.
struct Socket {
    host: Arc<Host>,
    directory: Directory,
    socket: Identity,
}

impl Drop for Socket {
    fn drop(&mut self) {
        let alone = locked(&self.host.seats).len() <= 1;
        let path = self.directory.entry("sock");
        if alone && identity(&path).ok() == Some(self.socket) {
            let _ = fs::remove_file(&path);
        }
    }
}

/// Hosts the bus until somebody took the socket away, as with the directory.
/// Starts from the list of the last host without that host; who does not come
/// back within a beat leaves it.
async fn host(bus: &Arc<Bus>, directory: Directory, lock: File) -> io::Result<()> {
    // Where others look for it, also when the directory was moved.
    let path = directory.path.join(directory.name("sock"));
    refresh(&lock);
    let (listener, socket) = bind(&directory)?;
    let _ = clean(&directory);
    let mut last = locked(&bus.others).clone();
    last.peers.remove(&last.host);
    let seats = last.peers.into_iter().map(|(id, peer)| (id, Seat { peer, connection: None }));
    let host = Arc::new(Host {
        bus: bus.clone(),
        seats: Mutex::new(seats.collect()),
        list: watch::Sender::default(),
    });
    let _socket = Socket { host: host.clone(), directory, socket };
    let mut own = bus.own.subscribe();
    own.mark_changed();
    let mut connections = JoinSet::new();
    let mut connection = SELF;
    let mut check = interval_at(Instant::now() + bus.config.beat, bus.config.beat);
    loop {
        tokio::select! {
            // First of all the host's own status: nobody gets a list without.
            biased;
            _ = own.changed() => {
                let status = own.borrow_and_update().clone();
                host.seat(status.into(), SELF);
            }
            _ = check.tick() => {
                host.remove(None);
                if identity(&path).ok() != Some(socket) {
                    return Ok(());
                }
                refresh(&lock);
            }
            Some(_) = connections.join_next() => {}
            accepted = listener.accept() => match accepted {
                Ok((stream, _)) => {
                    if connections.len() < MAX_CONNECTIONS && same_user(&stream).is_ok() {
                        connection += 1;
                        connections.spawn(host.clone().serve(stream, connection));
                    }
                }
                // Too many open files, for example.
                Err(_) => sleep(PACE).await,
            },
        }
    }
}

/// Everybody on the bus, for a process that does not take part. When the host
/// ends, nobody answers until another takes over, so it asks again for as long
/// as `handover`; a socket that refuses even then is a stale one. Without a
/// socket nobody runs, except after a failure: a process that took over and
/// ended at once takes the socket along, though others still come back.
pub(crate) async fn list(place: &Place, handover: Duration) -> io::Result<Vec<Peer>> {
    let mut failing = None;
    loop {
        let error = match ask(place).await {
            Err(error) => error,
            answer => return answer,
        };
        let gone = error.kind() == io::ErrorKind::NotFound;
        if gone && failing.is_none() {
            return Ok(Vec::new());
        }
        if failing.get_or_insert_with(Instant::now).elapsed() >= handover {
            let stale = gone || error.kind() == io::ErrorKind::ConnectionRefused;
            return if stale { Ok(Vec::new()) } else { Err(error) };
        }
        sleep(WAIT).await;
    }
}

/// The list as the host sends it to a new connection.
async fn ask(place: &Place) -> io::Result<Vec<Peer>> {
    let (from, _to) = connect(place).await?.into_split();
    let mut reader = BufReader::new(from);
    while let Some(line) = read_line(&mut reader, LIST_BYTES).await {
        match message::read(&line, true) {
            Ok(Message::Members(list)) => return Ok(list.peers.into_values().collect()),
            Ok(_) => {}
            Err(_) => break,
        }
    }
    Err(io::Error::other("the process that keeps the list sent none"))
}
