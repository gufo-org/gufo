//! The bus on which the `gufo serve` processes of one user tell each other
//! that they run, which model they serve and how much memory they hold and
//! expect to take. It only informs: no budget and no request depends on it,
//! and a server runs the same without it.
//!
//! The first process hosts the bus ([`bus`]); when it ends, another takes
//! over. A server calls [`prepare`] before it opens a model, [`start`] when the
//! load begins, [`need_announced`] when the model told its need and
//! [`set_state`] as it goes on; `gufo diagnose` calls [`list`].
#![forbid(unsafe_code)]

#[cfg(target_os = "linux")]
mod bus;
#[cfg(target_os = "linux")]
mod fit;
#[cfg(all(test, target_os = "linux"))]
mod fit_tests;
mod machine;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod message;
#[cfg(target_os = "linux")]
mod server;
#[cfg(all(test, target_os = "linux"))]
mod tests;
// std and tokio have no Unix sockets on Windows, and nothing there tells the
// user behind a connection or the GPU memory of a process.
#[cfg(not(target_os = "linux"))]
#[path = "unsupported.rs"]
mod server;
#[cfg(target_os = "linux")]
mod weights;

pub use machine::{read_cgroup, read_machine};
pub use message::{Peer, Status};
pub use server::{Running, list, need_announced, prepare, set_state, start};

use gufo_machine_inventory::CgroupRoom;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// Writes a line to the log at a level: 0 is debug, 1 info, 2 a warning.
pub type Log = dyn Fn(u32, &[u8]) + Send + Sync;

/// What the process says about itself, and what the bus needs of it.
pub struct Config {
    /// The directory for the data of the user, where models and extensions are
    /// too; the bus is in `gufo/peers` there. Empty when unknown.
    pub data: PathBuf,
    pub version: String,
    pub kind: &'static str,
    pub model: String,
    /// How often a process is heard when it has nothing to say. It counts as
    /// silent after three times that.
    pub beat: Duration,
    pub log: Arc<Log>,
    pub memory: Arc<dyn Fn() -> Memory + Send + Sync>,
    /// `None` when the system does not tell it, or in terms that do not fit.
    pub machine: Arc<dyn Fn() -> Option<Machine> + Send + Sync>,
    /// `None` when the cgroup of this process tells no room below its limit.
    pub cgroup: Arc<dyn Fn() -> Option<CgroupRoom> + Send + Sync>,
}

/// The memory of the machine, which the GPU shares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Machine {
    pub total_bytes: u64,
    /// What new GPU memory can take without anything being given back.
    pub available_bytes: u64,
    /// GPU memory of all processes.
    pub gpu_used_bytes: u64,
    /// The part of `gpu_used_bytes` that has no pages yet, so it still counts as
    /// available. 0 where the kernel does not tell.
    pub gpu_pending_bytes: u64,
    /// What is left of what the driver lets the GPU have.
    pub gpu_free_bytes: u64,
    /// A file cache can be given back that `available_bytes` leaves out.
    pub hidden_cache: bool,
}

/// The memory of this process.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Memory {
    /// By the kernel's count, on the GPU and the NPU.
    pub held_bytes: u64,
    /// The part of it on the NPU, which is not in the GPU memory of [`Machine`].
    pub npu_bytes: u64,
    /// Managed memory it has taken for its need, which the kernel does not count
    /// above.
    pub managed_bytes: u64,
    /// Promised to sessions and the prompt cache, and not taken yet.
    pub promised_bytes: u64,
    /// Known once the model has read its files, if it tells it at all.
    pub need: Option<Need>,
    /// The most its caches give back when the machine runs short: the prompt
    /// cache, state pages made ahead and streamed experts.
    pub releasable_bytes: u64,
}

/// What a model says it will hold once it is ready.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Need {
    pub bytes: u64,
    /// The part of it that is managed memory.
    pub managed_bytes: u64,
    /// The part of it on the NPU.
    pub npu_bytes: u64,
    /// The part of it in host memory.
    pub host_bytes: u64,
    /// The largest error of the number measured in this setup; none when it was
    /// never measured.
    pub error_bytes: Option<u64>,
    /// The parts of it that a smaller file or a smaller context reduces.
    pub weight_bytes: u64,
    pub state_bytes: u64,
    /// The peak of a default request beside `bytes`, for a model that loads on
    /// demand; else 0.
    pub later_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Loading,
    Ready,
    Stopping,
}

impl State {
    #[cfg(target_os = "linux")]
    fn name(self) -> &'static str {
        match self {
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Stopping => "stopping",
        }
    }
}
