//! What the worker, the submitting threads and the clients share.

use crate::abi::*;
use crate::budget::{OutputBudget, PromptBudget};
use crate::host::{Host, Lane, Settings};
use crate::log::Level;
use crate::metrics::{SlotMetrics, TextMetrics};
use crate::output::Consumer;
use crate::policy::Policy;
use crate::queue::Queue;
use crate::request::{Job, Request, RequestOptions};
use crate::stall::{Stop, monitor};
use crate::stops::StopFilter;
use crate::sync::lock;
use crate::worker::Worker;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

/// Everything a request needs until its last owner lets it go. The host is
/// called only while the scheduler lives.
pub struct Common {
    pub host: Host,
    pub options: Settings,
    pub metrics: &'static TextMetrics,
    pub output_budget: OutputBudget,
    pub prompt_budget: PromptBudget,
    /// The request on each session. No other lock is taken under this one.
    pub sessions: Mutex<Vec<Option<Arc<Request>>>>,
    /// Leases kept until the scheduler is freed: those of a lost device, since
    /// resetting state, freeing snapshots or joining transfers on the dead
    /// context can block or crash before a supervisor restarts the process,
    /// and those a panic interrupted.
    pub retained: Mutex<Vec<Arc<Request>>>,
    /// Read by the stall monitor. Advances when a request is admitted, a work
    /// unit starts, a runner polls a request's watch, a pending capture
    /// completes or an idle wait returns. A loop that only polls a capture
    /// which never completes makes no progress.
    pub progress: AtomicU64,
    stop: AtomicBool,
}

impl Common {
    pub fn advance(&self) {
        self.progress.fetch_add(1, Ordering::Relaxed);
    }

    pub fn stopping(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    pub fn log(&self, level: Level, component: &str, line: impl FnOnce() -> String) {
        if self.host.log_enabled(level) {
            self.host.log(level, component, &line());
        }
    }

    pub fn debug(&self, component: &str, line: impl FnOnce() -> String) {
        self.log(Level::Debug, component, line);
    }
}

pub struct Shared {
    pub common: Arc<Common>,
    pub slots: Vec<&'static SlotMetrics>,
    pub plans: Vec<GufoSchedulerPlan>,
    pub policy: Policy,
    pub queue: Mutex<Queue>,
    /// The queue's length, so that the worker takes its lock only for work.
    pub queued: Arc<AtomicUsize>,
    pub arrived: Condvar,
    pub loop_working: AtomicBool,
    pub state_waits: AtomicU64,
    pub state_pauses: AtomicU64,
    pub state_preemptions: AtomicU64,
    device_lost: AtomicBool,
    next_id: AtomicU64,
}

impl Shared {
    /// `None` for an incomplete profile.
    pub fn new(
        host: Host,
        options: Settings,
        metrics: &'static TextMetrics,
        plans: Vec<GufoSchedulerPlan>,
    ) -> Option<Self> {
        let policy = Policy::new(options.profile, options.incremental_prefill)?;
        let capacity = options.capacity;
        let queued = Arc::new(AtomicUsize::new(0));
        Some(Self {
            common: Arc::new(Common {
                host,
                output_budget: OutputBudget::new(options.max_buffered_output_bytes_total),
                options,
                metrics,
                prompt_budget: PromptBudget::default(),
                sessions: Mutex::new(vec![None; capacity]),
                retained: Mutex::default(),
                progress: AtomicU64::new(0),
                stop: AtomicBool::new(false),
            }),
            slots: metrics.slots(capacity),
            plans,
            policy,
            queue: Mutex::new(Queue::new(Arc::clone(&queued), &metrics.requests_deferred)),
            queued,
            arrived: Condvar::new(),
            loop_working: AtomicBool::new(false),
            state_waits: AtomicU64::new(0),
            state_pauses: AtomicU64::new(0),
            state_preemptions: AtomicU64::new(0),
            device_lost: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
        })
    }

    pub fn device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }

    /// A request queued meanwhile is seen on the worker's next pass; before the
    /// worker waits, it looks again under the lock.
    pub fn nothing_queued(&self) -> bool {
        self.queued.load(Ordering::Acquire) == 0
    }

    pub fn mark_device_lost(&self, reason: &str) {
        if !self.device_lost.swap(true, Ordering::AcqRel) {
            self.common.metrics.device_lost.add_u64(1);
            self.common.log(Level::Error, "scheduler", || {
                format!("event=device_lost remedy=restart reason={reason}")
            });
        }
    }

    pub fn next_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    fn run(&self) {
        let worker = catch_unwind(AssertUnwindSafe(|| Worker::new(self).run()));
        if worker.is_err() {
            // Only a restart helps, as with a lost device, and `/health` must
            // say so. Marked before the queue empties: `submit` looks under the
            // queue's lock, so nothing enters a queue that nobody reads.
            self.mark_device_lost("the scheduler failed internally");
        }
        let left = lock(&self.queue).drain();
        drop(catch_unwind(AssertUnwindSafe(|| drop(left))));
    }

    /// Queues a request, or returns why not.
    pub fn submit(&self, new: Submission) -> Result<Arc<Request>, GufoSchedulerRefusal> {
        let common = &self.common;
        let memory = new.memory;
        let request = Arc::new(Request::new(Arc::clone(common), new.lane, new.id, new.options));
        let mut job =
            Box::new(Job::new(Arc::clone(&request), new.stops, new.prompt_tokens, new.token_limit));
        let client_id = &request.options.client_id;
        let mut queue = lock(&self.queue);
        let queued = queue.len();
        let client_queued = queue.client_len(client_id);
        // The lines are written after the unlock: a timestamp and a write to
        // stderr must not hold up every other submission.
        if let Err(refusal) = self.admissible(&queue, client_queued, &request, &memory) {
            drop(queue);
            job.done = true;
            self.log_refusal(refusal, queued, client_queued, client_id, &memory);
            return Err(refusal);
        }
        job.numbers.queue_depth_at_submit = queued + 1;
        job.numbers.client_queue_depth_at_submit = client_queued + 1;
        queue.push(job);
        drop(queue);
        self.arrived.notify_one();
        common.debug("scheduler", || {
            format!(
                "event=admitted request={} client_id={client_id} queued={} client_queued={} \
                 prompt_tokens={} max_tokens={}",
                request.id,
                queued + 1,
                client_queued + 1,
                new.prompt_tokens,
                new.token_limit,
            )
        });
        Ok(request)
    }

    /// Whether the queue may take one more request; reserves its prompt state.
    fn admissible(
        &self,
        queue: &Queue,
        client_queued: usize,
        request: &Request,
        memory: &PromptMemory,
    ) -> Result<(), GufoSchedulerRefusal> {
        let refuse = |kind| Err(GufoSchedulerRefusal { kind, remaining_bytes: 0 });
        let common = &self.common;
        if queue.stopping {
            return refuse(REFUSED_STOPPING);
        }
        if self.device_lost() {
            return refuse(REFUSED_DEVICE_LOST);
        }
        // Queued requests take free sessions first. A zero limit still allows
        // a free session and refuses work that would have to wait (#1206).
        let free = lock(&common.sessions).iter().filter(|session| session.is_none()).count();
        let full = |waiting: usize, limit| waiting >= free && waiting - free >= limit;
        if full(queue.len(), common.options.max_pending_requests) {
            return refuse(REFUSED_QUEUE_FULL);
        }
        if full(client_queued, common.options.max_pending_requests_per_client) {
            return refuse(REFUSED_CLIENT_QUEUE_FULL);
        }
        // Other processes left the host short of its reserve. New work would
        // only deepen it; once running work finishes, the idle scheduler gives
        // RAM-cache memory back (#932).
        if memory.host_shortfall.is_some() {
            return refuse(REFUSED_HOST_MEMORY);
        }
        if memory.state_bytes == 0 {
            return Ok(());
        }
        // Outstanding promises before host headroom: a request can commit its
        // rows and release its charge meanwhile without freeing them.
        let outstanding = common.prompt_budget.reserved();
        let (budget, outstanding) = match common.host.prompt_bytes_available() {
            Some(available) => (memory.budget_bytes.min(available), outstanding),
            None => (memory.budget_bytes, 0),
        };
        common.prompt_budget.try_reserve(memory.state_bytes, budget, outstanding).map_err(
            |remaining_bytes| GufoSchedulerRefusal { kind: REFUSED_PROMPT_MEMORY, remaining_bytes },
        )?;
        request.charge(memory.state_bytes);
        Ok(())
    }

    fn log_refusal(
        &self,
        refusal: GufoSchedulerRefusal,
        queued: usize,
        client_queued: usize,
        client_id: &str,
        memory: &PromptMemory,
    ) {
        let options = &self.common.options;
        let (reason, detail) = match refusal.kind {
            REFUSED_QUEUE_FULL => ("queue_full", format!("limit={}", options.max_pending_requests)),
            REFUSED_CLIENT_QUEUE_FULL => (
                "client_quota",
                format!(
                    "client_queued={client_queued} limit={}",
                    options.max_pending_requests_per_client
                ),
            ),
            REFUSED_HOST_MEMORY | REFUSED_PROMPT_MEMORY => (
                "insufficient_memory",
                format!(
                    "required_bytes={} remaining_bytes={}",
                    memory.host_shortfall.unwrap_or(memory.state_bytes),
                    refusal.remaining_bytes
                ),
            ),
            _ => return,
        };
        self.common.debug("scheduler", || {
            format!(
                "event=admission_refused reason={reason} queued={queued} {detail} \
                 client_id={client_id}"
            )
        });
    }
}

/// The host memory a prompt needs.
#[derive(Clone, Copy)]
pub struct PromptMemory {
    /// Bytes of its state, and the budget they come from; 0 without one.
    pub state_bytes: usize,
    pub budget_bytes: usize,
    /// Bytes the host is short of its reserve.
    pub host_shortfall: Option<usize>,
}

/// A request on its way into the queue.
pub struct Submission {
    pub lane: Lane,
    pub id: u64,
    pub options: RequestOptions,
    pub stops: StopFilter,
    pub prompt_tokens: usize,
    pub token_limit: usize,
    pub memory: PromptMemory,
}

/// `GufoScheduler`: the scheduler and its threads.
pub struct Scheduler {
    pub shared: Arc<Shared>,
    stall: Arc<Stop>,
    threads: Vec<JoinHandle<()>>,
}

impl Scheduler {
    /// `None` for an incomplete profile, or when a thread does not start.
    pub fn start(
        host: Host,
        options: Settings,
        metrics: &'static TextMetrics,
        plans: Vec<GufoSchedulerPlan>,
    ) -> Option<Self> {
        let stall_timeout = Duration::from_millis(options.stall_timeout_ms);
        let shared = Arc::new(Shared::new(host, options, metrics, plans)?);
        // Dropped on a failure below, which ends the threads that did start.
        let mut scheduler = Self { shared, stall: Arc::default(), threads: Vec::new() };
        let shared = Arc::clone(&scheduler.shared);
        // The worker runs the model; give it the 8 MiB a std::thread got from
        // glibc, not Rust's 2 MiB default.
        let builder = || std::thread::Builder::new().stack_size(8 << 20);
        let spawn = |run: Box<dyn FnOnce() + Send>| builder().spawn(run).ok();
        scheduler.threads.push(spawn(Box::new(move || shared.run()))?);
        if !stall_timeout.is_zero() {
            let (shared, stop) = (Arc::clone(&scheduler.shared), Arc::clone(&scheduler.stall));
            let run = move || monitor(&shared, stall_timeout, &stop);
            scheduler.threads.push(spawn(Box::new(run))?);
        }
        Some(scheduler)
    }

    /// Takes over a lane of the host, which goes back with the value.
    pub fn lane(&self, raw: *mut c_void) -> Lane {
        self.shared.common.host.lane(raw)
    }

    pub fn options(&self) -> &GufoSchedulerOptions {
        &self.shared.common.options
    }

    pub fn next_id(&self) -> u64 {
        self.shared.next_id()
    }

    /// Queues a request, or returns why not.
    pub fn submit(&self, submission: Submission) -> Result<Consumer, GufoSchedulerRefusal> {
        self.shared.submit(submission).map(Consumer::new)
    }

    /// How much of `budget_bytes` prompts may take now, and what queued and
    /// running requests hold of it.
    pub fn prompt_budget(&self, budget_bytes: usize) -> (usize, usize) {
        let common = &self.shared.common;
        let available = common.host.prompt_bytes_available().unwrap_or(usize::MAX);
        (budget_bytes.min(available), common.prompt_budget.reserved())
    }

    pub fn stats(&self) -> GufoSchedulerStats {
        let shared = &self.shared;
        GufoSchedulerStats {
            buffered_output_bytes: shared.common.output_budget.buffered(),
            max_buffered_output_bytes: shared.common.output_budget.high_water(),
            prompt_reserved_bytes: shared.common.prompt_budget.reserved(),
            state_waits: shared.state_waits.load(Ordering::Relaxed),
            state_pauses: shared.state_pauses.load(Ordering::Relaxed),
            state_preemptions: shared.state_preemptions.load(Ordering::Relaxed),
            device_lost: shared.device_lost(),
        }
    }

    pub fn sessions(&self, states: &mut [GufoSchedulerSession]) {
        let sessions = lock(&self.shared.common.sessions);
        for (state, request) in states.iter_mut().zip(sessions.iter()) {
            let Some(request) = request else {
                *state = GufoSchedulerSession::default();
                continue;
            };
            let live = &request.live;
            let read = |value: &std::sync::atomic::AtomicUsize| value.load(Ordering::Relaxed);
            let generated = read(&live.generated_tokens);
            *state = GufoSchedulerSession {
                request_id: request.id,
                prompt_tokens: read(&live.prompt_tokens),
                cached_prompt_tokens: read(&live.cached_prompt_tokens),
                processed_prompt_tokens: read(&live.prefill_tokens),
                generated_tokens: generated,
                remaining_tokens: read(&live.token_limit).saturating_sub(generated),
                draft_rounds: read(&live.draft_rounds),
                draft_tokens: read(&live.draft_tokens),
                draft_accepted_tokens: read(&live.draft_accepted_tokens),
                prefill_ms: live.prefill_ms.get(),
                decode_ms: live.decode_ms.get(),
                processing: true,
            };
        }
    }
}

impl Drop for Scheduler {
    /// Cancels every request and joins the threads.
    fn drop(&mut self) {
        self.stall.stop();
        lock(&self.shared.queue).stopping = true;
        self.shared.common.stop.store(true, Ordering::Release);
        self.shared.arrived.notify_all();
        for thread in self.threads.drain(..) {
            drop(thread.join());
        }
        // Freed after the unlock: a lane's end runs C++ code.
        drop(std::mem::take(&mut *lock(&self.shared.common.retained)));
    }
}
