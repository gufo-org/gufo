//! Whether a model fits beside what runs already, decided once per start from
//! what the model, the machine and the other servers tell. Only a warning
//! comes of it, and only when every number that could prove it wrong is known:
//! no warning is better than a wrong one.

use crate::message::{Peer, Status};
use crate::{Machine, Memory};
use std::fmt::Write as _;

const GIB: u64 = 1 << 30;
/// Servers begin to give their caches back when less than this is available
/// (`mem::kDefaultHostReserveBytes`). The rule does not ask for it on top, so
/// it covers as much error in the needs.
const RESERVE_BYTES: u64 = 4 * GIB;
/// Less than this is no reason to warn.
const LEAST_BYTES: u64 = GIB;

/// What the GPU keeps free beside a model's weights (`hip::kDispatchReserve`).
const DISPATCH_BYTES: u64 = 4 * GIB;

/// What is missing for a model to fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Shortage {
    /// It cannot start, instead of loading into too little memory.
    pub fails: bool,
    pub need_bytes: u64,
    /// 0 when it cannot start and the amount is not known.
    pub missing_bytes: u64,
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
    /// What it still loads.
    pub rest_bytes: u64,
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

/// What a server that loads will still take, and how far that may be off. A
/// need that was never measured counts as nothing: that can only hide a
/// shortage. The need has the pinned host buffers and the held memory does not,
/// so those it made already count twice, here and as no longer available. They
/// were at most 151 MiB where measured, far below the reserve. Weights in
/// managed memory are left out: the kernel does not count them for a process, so
/// nobody can tell how many are there already.
fn rest(peer: &Peer) -> (u64, u64) {
    let status = &peer.status;
    match status.need_error_bytes {
        Some(error) if status.state == "loading" && peer.responding => {
            let counted = status.need_bytes.saturating_sub(status.managed_bytes);
            (counted.saturating_sub(status.held_bytes), error)
        }
        _ => (0, 0),
    }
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

/// A model whose weights find no room in the GPU's memory puts them into managed
/// memory, and then usually does not start (tracked in issue 2575). Its need was
/// never measured, so `shortage` says nothing of it. This goes away when that is
/// fixed; from then on such a need has to be measured like any other.
pub(crate) fn cannot_start<'a>(
    own: &Memory,
    machine: &Machine,
    others: impl Iterator<Item = &'a Peer> + Clone,
) -> Option<Shortage> {
    let need = own.need.filter(|need| need.managed_bytes > 0)?;
    // As `hip::ChooseWeightPlacement` decides. It does not wait for caches.
    let missing = (need.weight_bytes.saturating_add(DISPATCH_BYTES))
        .saturating_sub(machine.gpu_free_bytes.saturating_add(own.held_bytes));
    let servers = others.map(|peer| &peer.status);
    let mut steps = Vec::new();
    if missing > 0 {
        let gains: Vec<_> = servers.clone().map(|one| (name(one), one.held_bytes)).collect();
        steps.extend(stops(&gains, missing));
        if need.weight_bytes / 2 >= missing {
            steps.push(Step::SmallerFile);
        }
    }
    let mine = own.held_bytes.saturating_add(own.managed_bytes);
    let used = servers.clone().fold(mine, |sum, one| sum.saturating_add(taken(one)));
    Some(Shortage {
        fails: true,
        need_bytes: need.bytes,
        missing_bytes: missing,
        users: servers
            .map(|one| User { name: name(one), held_bytes: taken(one), rest_bytes: 0 })
            .collect(),
        other_bytes: machine
            .total_bytes
            .saturating_sub(machine.available_bytes)
            .saturating_sub(used),
        steps,
    })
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
    let mut error = need.error_bytes?;
    // It knows its own managed memory, which others cannot see.
    let mine = own.held_bytes.saturating_add(own.managed_bytes);
    let mut wanted = need.bytes.saturating_sub(mine);
    let mut room = machine.available_bytes;
    // By the kernel's count, to compare with its count for the machine.
    let mut held = own.held_bytes;
    let mut used = mine;
    let mut users = Vec::new();
    // What stopping each server brings that `room` does not have already.
    let mut gains = Vec::new();
    for peer in others {
        let status = &peer.status;
        // An older version: its caches may give back anything.
        let caches = status.releasable_bytes?;
        let taken = taken(status);
        // One that ends frees all. Caches in pinned host memory are not in the
        // held bytes; the others then count twice, which can only hide a
        // shortage. Without a need, managed memory could come back unseen.
        let returns = if status.state == "stopping" {
            if status.need_bytes == 0 {
                return None;
            }
            taken.saturating_add(caches)
        } else {
            caches
        };
        let (rest_bytes, rest_error) = rest(peer);
        wanted = wanted.saturating_add(rest_bytes);
        error = error.saturating_add(rest_error);
        room = room.saturating_add(returns);
        held = held.saturating_add(status.held_bytes);
        used = used.saturating_add(taken);
        let name = name(status);
        gains.push((name.clone(), taken.saturating_sub(returns).saturating_add(rest_bytes)));
        users.push(User { name, held_bytes: taken, rest_bytes });
    }
    // GPU memory of processes that are not on the bus. One may be a server of
    // another user, whose caches nobody tells. This also evens out what a
    // server took since it last told: that is missing from the available
    // memory already and still counted in its rest.
    room = room.saturating_add(machine.gpu_used_bytes.saturating_sub(held));
    let missing = wanted.saturating_sub(room);
    if missing < LEAST_BYTES.max(error.saturating_sub(RESERVE_BYTES)) {
        return None;
    }
    let mut steps = Vec::from_iter(stops(&gains, missing));
    // Both within reach: by half. What conversations take as they grow is not
    // in the need, so a smaller context helps few models.
    if kind == "llm" && need.state_bytes / 2 >= missing {
        steps.push(Step::SmallerContext);
    }
    if need.weight_bytes / 2 >= missing {
        steps.push(Step::SmallerFile);
    }
    Some(Shortage {
        fails: false,
        need_bytes: need.bytes,
        missing_bytes: missing,
        users,
        other_bytes: machine
            .total_bytes
            .saturating_sub(machine.available_bytes)
            .saturating_sub(used),
        steps,
    })
}

/// As `gufo diagnose` writes it.
fn gib(bytes: u64) -> String {
    #[allow(clippy::cast_precision_loss)]
    let value = bytes as f64 / GIB as f64;
    format!("{value:.1} GiB")
}

impl Shortage {
    /// The warning, as one line.
    pub(crate) fn text(&self) -> String {
        let missing = gib(self.missing_bytes);
        let mut text =
            format!("Not enough memory for this model: it needs {}, ", gib(self.need_bytes));
        text.push_str(&match (self.fails, self.missing_bytes) {
            (false, _) => format!(
                "about {missing} more than can be made free. The load goes on, but it may fail or the \
                 machine may run out of memory."
            ),
            (true, 0) => {
                "and the GPU has no room for its weights. It will probably not start.".to_owned()
            }
            (true, _) => {
                format!("about {missing} more than the GPU has free. It will probably not start.")
            }
        });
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
        let Self { name, held_bytes, rest_bytes } = self;
        if *rest_bytes == 0 {
            return format!("{name} {}", gib(*held_bytes));
        }
        format!("{name} {} and {} more as it loads", gib(*held_bytes), gib(*rest_bytes))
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
