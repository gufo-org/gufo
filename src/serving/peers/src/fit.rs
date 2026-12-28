//! Whether a model fits beside what runs already, decided once per start from
//! what the model, the machine and the other servers tell. Only a warning
//! comes of it, and only when every number that could prove it wrong is known:
//! no warning is better than a wrong one.

use crate::message::{Peer, Status};
use crate::{Machine, Memory, Need};
use gufo_machine_inventory::CgroupRoom;
use std::fmt::Write as _;

const GIB: u64 = 1 << 30;
/// Servers begin to give their caches back when less than this is available
/// (`mem::kDefaultHostReserveBytes`). The rule does not ask for it on top, so
/// it covers as much error in the needs.
const RESERVE_BYTES: u64 = 4 * GIB;
/// Less than this is no reason to warn.
const LEAST_BYTES: u64 = GIB;

/// What is missing below the memory limit of a cgroup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CgroupShortage {
    /// The host, managed and NPU memory of the model.
    pub charged_bytes: u64,
    pub limit_bytes: u64,
    pub missing_bytes: u64,
}

/// What is missing for a model to fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Shortage {
    pub need_bytes: u64,
    pub missing_bytes: u64,
    /// It is missing below the driver's limit for the GPU, not in the machine.
    pub gpu: bool,
    pub users: Vec<User>,
    /// Held by neither this server nor one on the bus.
    pub other_bytes: u64,
    /// The steps that each make enough room.
    pub steps: Vec<Step>,
}

/// Another server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct User {
    pub name: String,
    pub held_bytes: u64,
    /// What it still loads, or a request to it takes.
    pub rest_bytes: u64,
    pub ready: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Step {
    /// Any one of these servers.
    StopOne(Vec<String>),
    /// No single one is enough, all together are.
    StopSeveral,
    SmallerContext,
    SmallerFile,
}

/// What a server will still take, as it loads or for a request when its model
/// loads on demand, and how far that may be off. A
/// need that was never measured counts as nothing: that can only hide a
/// shortage. The need has the pinned host buffers and the held memory does not,
/// so those it made already count twice, here and as no longer available. They
/// were at most 400 MiB for each session where measured, which the reserve
/// covers. Weights in
/// managed memory are left out: the kernel does not count them for a process, so
/// nobody can tell how many are there already. So is what is needed on the NPU:
/// it is gone from the available memory as soon as it is taken, no number of the
/// machine shows it, and a server tells it up to a second later.
fn rest(peer: &Peer) -> (u64, u64) {
    let status = &peer.status;
    match status.need_error_bytes {
        Some(error) if peer.responding && status.takes_more() => {
            let counted = status
                .need_bytes
                .saturating_sub(status.managed_bytes)
                .saturating_sub(status.need_npu_bytes)
                .saturating_add(status.later_bytes);
            (counted.saturating_sub(on_gpu(status)), error)
        }
        _ => (0, 0),
    }
}

/// What the kernel counts for a server as GPU memory.
fn on_gpu(status: &Status) -> u64 {
    status.held_bytes.saturating_sub(status.npu_bytes)
}

/// What a server takes, with what the kernel does not count for it once that is
/// loaded.
fn taken(status: &Status) -> u64 {
    if status.state == "loading" {
        return status.held_bytes;
    }
    status.held_bytes.saturating_add(status.managed_bytes)
}

fn name(status: &Status) -> String {
    format!("{} (PID {})", status.model, status.pid)
}

/// What stopping servers brings, each by its gain.
fn stops(gains: &[(String, u64)], missing: u64) -> Option<Step> {
    let enough = |(_, gain): &&(String, u64)| *gain >= missing;
    let single: Vec<_> = gains.iter().filter(enough).map(|(name, _)| name.clone()).collect();
    if !single.is_empty() {
        return Some(Step::StopOne(single));
    }
    let all = gains.iter().fold(0, |sum: u64, (_, gain)| sum.saturating_add(*gain));
    (all >= missing).then_some(Step::StopSeveral)
}

/// `own` is this process and `kind` what it serves. `None` when the model fits
/// and when that is not certain.
pub(crate) fn shortage<'a>(
    kind: &str,
    own: &Memory,
    machine: &Machine,
    others: impl Iterator<Item = &'a Peer> + Clone,
) -> Option<Shortage> {
    let need = own.need?;
    if machine.hidden_cache {
        return None;
    }
    // Weights in managed memory count like all others, and that they are managed
    // is no fault: the driver's limit for the GPU can be far below the machine's
    // memory.
    let mut error = need.error_bytes?;
    // It knows its own managed memory, which others cannot see.
    let mine = own.held_bytes.saturating_add(own.managed_bytes);
    let peak = need.bytes.saturating_add(need.later_bytes);
    let mut wanted = peak.saturating_sub(mine);
    let mut returned = 0u64;
    // By the kernel's count, to compare with its count for the machine.
    let mut held = own.held_bytes.saturating_sub(own.npu_bytes);
    let mut used = mine;
    let mut users = Vec::new();
    // What stopping each server brings that `room` does not have already.
    let mut gains = Vec::new();
    let mut coming = 0u64;
    for peer in others {
        let status = &peer.status;
        // An older version: its caches may give back anything.
        let caches = status.releasable_bytes?;
        let taken = taken(status);
        // One that ends frees all. Caches in pinned host memory are not in the
        // held bytes; the others then count twice, which can only hide a
        // shortage. Without a need, managed memory could come back unseen.
        let returns = if status.state == "stopping" {
            if !status.has_need() {
                return None;
            }
            taken.saturating_add(caches)
        } else {
            caches
        };
        let (rest_bytes, rest_error) = rest(peer);
        wanted = wanted.saturating_add(rest_bytes);
        coming = coming.saturating_add(rest_bytes);
        error = error.saturating_add(rest_error);
        returned = returned.saturating_add(returns);
        let on_gpu = on_gpu(status);
        held = held.saturating_add(on_gpu);
        used = used.saturating_add(taken);
        let name = name(status);
        let gain = taken.saturating_sub(returns).saturating_add(rest_bytes);
        // The GPU gets only what the kernel counts.
        gains.push((name.clone(), gain, on_gpu.saturating_sub(returns)));
        users.push(User { name, held_bytes: taken, rest_bytes, ready: status.state == "ready" });
    }
    // GPU memory of processes that are not on the bus. One may be a server of
    // another user, whose caches nobody tells. This also evens out what a
    // server took since it last told: that is missing from the available
    // memory already and still counted in its rest. What has no pages yet is not
    // missing there, so it must not come back on top. It is left in as far as it
    // cannot belong to the servers that still take memory: a driver may book memory that
    // never gets pages of its own.
    let unlisted = machine.gpu_used_bytes.saturating_sub(held);
    returned =
        returned.saturating_add(unlisted - unlisted.min(machine.gpu_pending_bytes).min(coming));
    let in_machine = wanted.saturating_sub(machine.available_bytes.saturating_add(returned));
    // Beside managed weights the rest still has to find room on the GPU. Without
    // them there was room for all, or it goes to managed memory piece by piece.
    let on_gpu = if need.managed_bytes == 0 {
        0
    } else {
        // What it needs on the NPU is no matter of the GPU.
        let rest = peak
            .saturating_sub(need.managed_bytes)
            .saturating_sub(need.npu_bytes)
            .saturating_sub(own.held_bytes.saturating_sub(own.npu_bytes));
        rest.saturating_sub(machine.gpu_free_bytes.saturating_add(returned))
    };
    let missing = in_machine.max(on_gpu);
    let gpu = on_gpu > in_machine;
    if missing < LEAST_BYTES.max(error.saturating_sub(RESERVE_BYTES)) {
        return None;
    }
    let gains: Vec<_> = gains
        .into_iter()
        .map(|(name, all, on_gpu)| (name, if gpu { on_gpu } else { all }))
        .collect();
    let mut steps = Vec::from_iter(stops(&gains, missing));
    // Both within reach: by half. What conversations take as they grow is not
    // in the need, so a smaller context helps few models.
    if kind == "llm" && need.state_bytes / 2 >= missing {
        steps.push(Step::SmallerContext);
    }
    if !gpu && need.weight_bytes / 2 >= missing {
        steps.push(Step::SmallerFile);
    }
    Some(Shortage {
        need_bytes: peak,
        missing_bytes: missing,
        gpu,
        users,
        other_bytes: machine
            .total_bytes
            .saturating_sub(machine.available_bytes)
            .saturating_sub(used),
        steps,
    })
}

/// The host memory, managed memory and NPU buffers of the need are charged to
/// the cgroup; the three do not overlap. Host memory has no stated error: the
/// error of a need is only the sign that its engine counted it. What an engine on
/// the NPU takes later is charged too; for others that is GPU memory, which is
/// not.
pub(crate) fn cgroup_shortage(need: &Need, room: CgroupRoom) -> Option<CgroupShortage> {
    need.error_bytes?;
    let later = if need.npu_bytes > 0 { need.later_bytes } else { 0 };
    let charged = need
        .host_bytes
        .saturating_add(need.managed_bytes)
        .saturating_add(need.npu_bytes)
        .saturating_add(later);
    let missing = charged.saturating_sub(room.room_bytes);
    (missing >= LEAST_BYTES).then_some(CgroupShortage {
        charged_bytes: charged,
        limit_bytes: room.limit_bytes,
        missing_bytes: missing,
    })
}

/// As `gufo diagnose` writes it.
fn gib(bytes: u64) -> String {
    #[allow(clippy::cast_precision_loss)]
    let value = bytes as f64 / GIB as f64;
    format!("{value:.1} GiB")
}

impl CgroupShortage {
    /// The warning, as one line.
    pub(crate) fn text(&self) -> String {
        let missing = gib(self.missing_bytes);
        format!(
            "Not enough memory for this model below the memory limit of this process's cgroup: \
             {} of what it needs counts against the limit of {}, about {missing} more than is \
             free below it. The load goes on, but the kernel may end the server. To make room, \
             raise that limit by at least {missing}.",
            gib(self.charged_bytes),
            gib(self.limit_bytes)
        )
    }
}

impl Shortage {
    /// The warning, as one line.
    pub(crate) fn text(&self) -> String {
        let missing = gib(self.missing_bytes);
        let kind = if self.gpu { "GPU memory " } else { "" };
        let mut text = format!(
            "Not enough memory for this model: it needs {}, about {missing} more {kind}than can be \
             made free. The load goes on, but it may fail or the machine may run out of memory.",
            gib(self.need_bytes)
        );
        let mut users: Vec<_> = self.users.iter().map(User::text).collect();
        if self.other_bytes >= LEAST_BYTES {
            users.push(format!("the system and other programs {}", gib(self.other_bytes)));
        }
        if !users.is_empty() {
            let _ = write!(text, " Memory in use: {}.", users.join(", "));
        }
        let steps: Vec<_> = self.steps.iter().map(|step| step.text(&missing)).collect();
        if !steps.is_empty() {
            let _ = write!(text, " To make room, {}.", steps.join(", or "));
        }
        text
    }
}

impl User {
    fn text(&self) -> String {
        let Self { name, held_bytes, rest_bytes, ready } = self;
        if *rest_bytes == 0 {
            return format!("{name} {}", gib(*held_bytes));
        }
        let when = if *ready { "for a request" } else { "as it loads" };
        format!("{name} {} and {} more {when}", gib(*held_bytes), gib(*rest_bytes))
    }
}

impl Step {
    fn text(&self, missing: &str) -> String {
        match self {
            Self::StopOne(names) => format!("stop {}", names.join(" or ")),
            Self::StopSeveral => "stop several of these servers".to_owned(),
            Self::SmallerContext => "use a smaller --context".to_owned(),
            Self::SmallerFile => format!("choose a model file at least {missing} smaller"),
        }
    }
}
