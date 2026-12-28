//! The bus as the server of this process uses it: one background thread, which
//! nothing waits for but the end of the process.

use crate::bus::{self, Bus, INFO, Place, boot_id};
use crate::fit::cgroup_shortage;
use crate::weights::weight_bytes;
use crate::{Config, Log, Need, Peer, State};
use gufo_machine_inventory::CgroupRoom;
use std::ffi::OsStr;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::Builder;
use std::time::Duration;

/// How long the end of the server waits for the thread. The kernel frees the
/// lock and the connections of one that is stuck.
pub(crate) const END_WAIT: Duration = Duration::from_secs(1);
/// How long `gufo diagnose` waits for the list, all attempts together.
const LIST_WAIT: Duration = Duration::from_secs(3);
/// How long it asks again when the host ended. Another one takes over after
/// about 20 ms, on an overloaded machine after up to 0.6 s. It is mostly a
/// server killed as the last one that makes `gufo diagnose` wait this long.
const HANDOVER: Duration = Duration::from_secs(1);
const WARN: u32 = 2;

/// The one server of this process.
static SERVER: Mutex<Server> = Mutex::new(Server::None);

enum Server {
    None,
    Prepared(Config),
    /// `peers` is missing when no bus could start.
    Started {
        cgroup: CgroupCheck,
        peers: Option<Started>,
    },
}

fn server() -> MutexGuard<'static, Server> {
    SERVER.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The server of this process; dropped, it leaves the bus.
pub struct Running(());

/// Names the server that [`start`] will announce.
pub fn prepare(config: Config) -> Running {
    *server() = Server::Prepared(config);
    Running(())
}

impl Drop for Running {
    fn drop(&mut self) {
        let last = std::mem::replace(&mut *server(), Server::None);
        // Without the lock, as it waits.
        drop(last);
    }
}

/// The thread that runs the bus; dropped, it leaves.
pub(crate) struct Started {
    pub(crate) bus: Arc<Bus>,
    ended: Receiver<()>,
}

impl Drop for Started {
    fn drop(&mut self) {
        self.bus.stop();
        let _ = self.ended.recv_timeout(END_WAIT);
    }
}

/// Warns when the charged memory of the first need does not fit below the memory
/// limit of the cgroup. Later needs come after the load took memory.
pub(crate) struct CgroupCheck {
    log: Arc<Log>,
    cgroup: Arc<dyn Fn() -> Option<CgroupRoom> + Send + Sync>,
    checked: AtomicBool,
}

impl CgroupCheck {
    pub(crate) fn new(
        log: Arc<Log>,
        cgroup: Arc<dyn Fn() -> Option<CgroupRoom> + Send + Sync>,
    ) -> Self {
        Self { log, cgroup, checked: AtomicBool::new(false) }
    }

    fn check(&self, need: &Need) {
        if self.checked.swap(true, Ordering::Relaxed) {
            return;
        }
        let Some(room) = (self.cgroup)() else { return };
        if let Some(found) = cgroup_shortage(need, room) {
            (self.log)(WARN, found.text().as_bytes());
        }
    }
}

/// The model told its `need`: checks the cgroup, then tells the bus if there
/// is one.
pub(crate) fn announce(cgroup: &CgroupCheck, peers: Option<&Started>, need: Option<Need>) {
    if let Some(need) = need {
        cgroup.check(&need);
    }
    if let Some(started) = peers {
        started.bus.need_announced();
    }
}

pub(crate) fn launch(config: Config, boot: String, weight_bytes: u64) -> io::Result<Started> {
    let bus = Arc::new(Bus::new(config, boot, weight_bytes)?);
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let (running, ended) = channel();
    let shared = bus.clone();
    let run = move || {
        runtime.block_on(bus::run(&shared));
        // A memory reading may be stuck in the driver.
        runtime.shutdown_background();
        drop(running);
    };
    Builder::new().name("peers".to_owned()).spawn(run)?;
    Ok(Started { bus, ended })
}

/// The prepared server begins to load `model`: announces it. Does nothing
/// without [`prepare`].
pub fn start(model: &[u8]) {
    let mut server = server();
    let config = match std::mem::replace(&mut *server, Server::None) {
        Server::Prepared(config) => config,
        other => {
            *server = other;
            return;
        }
    };
    let log = config.log.clone();
    let cgroup = CgroupCheck::new(log.clone(), config.cgroup.clone());
    let weights = weight_bytes(Path::new(OsStr::from_bytes(model)));
    let peers = match boot_id().and_then(|boot| launch(config, boot, weights)) {
        Ok(started) => Some(started),
        Err(error) => {
            log(INFO, format!("event=peers_unavailable reason=\"{error}\"").as_bytes());
            None
        }
    };
    *server = Server::Started { cgroup, peers };
}

/// The model told what it needs, before it takes any of it. The first need is
/// checked against the memory limit of the cgroup here, with or without a bus;
/// the bus then warns if the rest does not fit. The load waits only for files
/// the kernel answers from memory, and until the machine is read, under 1 ms,
/// and at most 1 s.
pub fn need_announced(need: Option<Need>) {
    if let Server::Started { cgroup, peers } = &*server() {
        announce(cgroup, peers.as_ref(), need);
    }
}

/// The server reached `state`.
pub fn set_state(state: State) {
    if let Server::Started { peers: Some(started), .. } = &*server() {
        started.bus.set_state(state);
    }
}

/// The servers that run, or why the list is not known. A system without a bus
/// answers `None`. `data` is as in [`Config`].
pub fn list(data: &Path) -> Option<Result<Vec<Peer>, String>> {
    let data = data.to_owned();
    let read = move || {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(bus::list(&Place { data, boot: boot_id()? }, HANDOVER))
    };
    Some(within(LIST_WAIT, read).map_err(|error| error.to_string()))
}

/// What `read` finds, or an error after `wait`. In a thread, as a file on a
/// network drive that hangs holds up whoever asks for it.
pub(crate) fn within<T: Send + 'static>(
    wait: Duration,
    read: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> io::Result<T> {
    let (found, answer) = channel();
    Builder::new().name("peers-read".to_owned()).spawn(move || found.send(read()))?;
    let late =
        "the server that keeps the list, or the drive with the data folder, does not respond";
    answer.recv_timeout(wait).map_err(|_| io::Error::other(late))?
}
