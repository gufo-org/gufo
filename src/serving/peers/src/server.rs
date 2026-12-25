//! The bus as the server of this process uses it: one background thread, which
//! nothing waits for but the end of the process.

use crate::bus::{self, Bus, INFO};
use crate::weights::weight_bytes;
use crate::{Config, Peer, State};
use std::ffi::OsStr;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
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

/// The one server of this process.
static SERVER: Mutex<Server> = Mutex::new(Server::None);

enum Server {
    None,
    Prepared(Config),
    Started(Started),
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

pub(crate) fn launch(config: Config, base: PathBuf, weight_bytes: u64) -> io::Result<Started> {
    let bus = Arc::new(Bus::new(config, base, weight_bytes)?);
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

/// The runtime directory of the user, which also a shell without the variable
/// finds.
fn base() -> io::Result<PathBuf> {
    match std::env::var_os("XDG_RUNTIME_DIR").filter(|path| Path::new(path).is_absolute()) {
        Some(path) => Ok(path.into()),
        None => Ok(format!("/run/user/{}", bus::user()?).into()),
    }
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
    let weights = weight_bytes(Path::new(OsStr::from_bytes(model)));
    match base().and_then(|base| launch(config, base, weights)) {
        Ok(started) => *server = Server::Started(started),
        Err(error) => log(INFO, format!("event=peers_unavailable reason=\"{error}\"").as_bytes()),
    }
}

/// The model told what it needs, before it takes any of it. The bus then
/// warns if that does not fit; the load does not wait for it.
pub fn need_announced() {
    if let Server::Started(started) = &*server() {
        started.bus.need_announced();
    }
}

/// The server reached `state`.
pub fn set_state(state: State) {
    if let Server::Started(started) = &*server() {
        started.bus.set_state(state);
    }
}

/// The servers that run, or why the list is not known. A system without a bus
/// answers `None`.
pub fn list() -> Option<Result<Vec<Peer>, String>> {
    let read = || -> io::Result<Vec<Peer>> {
        let base = base()?;
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        let list = async { tokio::time::timeout(LIST_WAIT, bus::list(&base, HANDOVER)).await };
        let late = |_| io::Error::other("the process that keeps the list does not respond");
        runtime.block_on(list).map_err(late)?
    };
    Some(read().map_err(|error| error.to_string()))
}
