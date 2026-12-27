//! The worker thread: it owns admission, the queues of admitted requests and
//! every model call. Submitters never execute model code.

use crate::abi::*;
use crate::groups::{Groups, retire_stopped, take_compatible};
use crate::policy::{DecodeWork, Decoder, Prompt, Work, WorkQueues};
use crate::prefill_rate::PrefillRate;
use crate::request::Job;
use crate::scheduler::Shared;
use crate::sync::{elapsed_ms, lock, wait_until};
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

#[cfg(test)]
#[path = "worker_tests.rs"]
mod tests;

type Jobs = VecDeque<Box<Job>>;

/// What the worker counts across requests.
pub struct Core<'a> {
    pub shared: &'a Shared,
    /// Runnable requests with adapters: captures and paused ones rejoin when
    /// their executor can take another turn.
    pub adapted_running: usize,
    /// Decoders at the front that did not have their turn in this round.
    /// Used only while `adapted_running`.
    pub round_remaining: usize,
    pub consecutive_prefills: usize,
    /// Prompt tokens prefilled since startup; prompts age by others' share.
    pub prefilled_tokens: usize,
    /// Decode rounds run between layer groups, or beside restore copies, and
    /// the time they took, which their prompt's pass excludes.
    pub yield_rounds: usize,
    pub yield_ms: f64,
    pub prefill_rate: PrefillRate,
    /// The last decode unit's time in microseconds and its batch size.
    last_unit: (u64, usize),
}

/// The requests that hold a session.
#[derive(Default)]
pub struct Queues {
    pub prefilling: Jobs,
    pub decoding: Jobs,
    /// Waiting for a prompt snapshot.
    pub capturing: Jobs,
    /// Not admitted yet: waiting for a resident's prefill of their shared
    /// prefix, for the disk, or for shared session state.
    pub waiting: Jobs,
    /// Decoders whose shared state cannot grow yet.
    pub paused: Jobs,
}

impl Queues {
    /// Requests that hold a runner lease.
    pub fn residents(&self) -> usize {
        self.prefilling.len() + self.decoding.len() + self.capturing.len() + self.paused.len()
    }

    /// Whether a long restore would hold anyone up.
    pub fn running(&self) -> bool {
        !self.decoding.is_empty() || !self.capturing.is_empty()
    }
}

pub struct Worker<'a> {
    pub core: Core<'a>,
    pub queues: Queues,
    // Reused by every decision.
    prompts: Vec<Prompt>,
    decoders: Vec<Decoder>,
}

impl Shared {
    /// The plan for `ready` requests.
    pub fn plan(&self, ready: usize) -> GufoSchedulerPlan {
        let last = self.plans.len().saturating_sub(1);
        let serial = GufoSchedulerPlan { width: 1, batched: false };
        self.plans.get(ready.saturating_sub(1).min(last)).copied().unwrap_or(serial)
    }
}

impl Core<'_> {
    /// How long `decoders` take to step once, from the last decode unit: a
    /// restore beside them waits for the round in progress when it finishes.
    pub fn round_estimate_us(&self, decoders: usize) -> u64 {
        let (time, batch) = self.last_unit;
        if batch == 0 { 0 } else { time * decoders.div_ceil(batch) as u64 }
    }
}

fn is_due(job: &Job, due_only: bool) -> bool {
    !due_only || job.decode_due
}

impl<'a> Worker<'a> {
    pub fn new(shared: &'a Shared) -> Self {
        Self {
            core: Core {
                shared,
                adapted_running: 0,
                round_remaining: 0,
                consecutive_prefills: 0,
                prefilled_tokens: 0,
                yield_rounds: 0,
                yield_ms: 0.0,
                prefill_rate: PrefillRate::default(),
                last_unit: (0, 0),
            },
            queues: Queues::default(),
            prompts: Vec::new(),
            decoders: Vec::new(),
        }
    }

    /// Ends queued requests that nobody waits for. Their own checks run
    /// without the queue's lock.
    fn stop_queued(&mut self) {
        let shared = self.core.shared;
        if shared.nothing_queued() {
            return;
        }
        let queued: Vec<_> = {
            let queue = lock(&shared.queue);
            queue.iter().map(|job| std::sync::Arc::clone(&job.request)).collect()
        };
        for request in queued {
            let stopped = request.expired() || request.cancelled(false) != Ok(false);
            if stopped && let Some(mut job) = lock(&shared.queue).remove(request.id) {
                self.core.stopped(&mut job);
                if !job.done {
                    self.core.cancel(&mut job);
                }
            }
        }
    }

    /// Moves requests whose capture has finished back to their queue. Inside
    /// a pass a prompt's capture stays where it is.
    fn resume_captured(&mut self, in_pass: bool) {
        for _ in 0..self.queues.capturing.len() {
            let Some(mut job) = self.queues.capturing.pop_front() else { return };
            match self.core.shared.common.host.snapshot_ready(job.lane(), false) {
                Ok(true) if !in_pass || job.prefill_complete => {}
                Ok(_) => {
                    self.queues.capturing.push_back(job);
                    continue;
                }
                Err(failure) => {
                    self.core.fail(&mut job, failure);
                    continue;
                }
            }
            self.core.shared.common.advance();
            if self.core.stopped(&mut job) {
                continue;
            }
            self.core.enter_runnable(&mut job);
            if job.prefill_complete {
                // Its capture already waited through peer prefill. Resume it
                // before another bounded chunk, as for any due decoder.
                job.decode_due = true;
                self.queues.decoding.push_back(job);
            } else {
                self.queues.prefilling.push_back(job);
            }
        }
    }

    /// Puts a request that ran back where it goes next.
    fn requeue(&mut self, mut job: Box<Job>) {
        if job.done {
            return;
        }
        // Even if the capture became ready after a skipped step, the request
        // goes through `resume_captured`, which makes it due again.
        let captured = if job.waits_for_capture {
            Ok(false)
        } else {
            self.core.shared.common.host.snapshot_ready(job.lane(), false)
        };
        match captured {
            Ok(false) => {
                self.core.leave_runnable(&mut job);
                self.queues.capturing.push_back(job);
            }
            Ok(true) if job.prefill_complete => self.queues.decoding.push_back(job),
            Ok(true) => self.queues.prefilling.push_back(job),
            Err(failure) => self.core.fail(&mut job, failure),
        }
    }

    /// One decode work unit: a batch from the front of the decoders, in turn.
    /// `remaining` counts the unserved ones of a round between layer groups.
    fn decode_unit(&mut self, grouped: bool, work: DecodeWork, remaining: Option<&mut usize>) {
        let shared = self.core.shared;
        let decoding = &mut self.queues.decoding;
        let mut batch = if grouped {
            let Some(first) = decoding.front() else { return };
            let groups = Groups::new(&shared.common.host, first, decoding.iter());
            take_compatible(
                decoding,
                remaining.unwrap_or(&mut self.core.round_remaining),
                work.candidates,
                |job| is_due(job, work.due_only),
                |a, b| groups.compatible(a, b),
                |count| shared.plan(count).width,
            )
        } else {
            let plan = shared.plan(work.candidates);
            let size = if plan.batched { work.candidates.min(plan.width) } else { 1 };
            let mut batch = Vec::with_capacity(size);
            for _ in 0..size {
                // Rows that are not due go to the back. Without a due one the
                // first runs.
                let at = decoding.iter().position(|job| is_due(job, work.due_only)).unwrap_or(0);
                decoding.rotate_left(at);
                batch.extend(decoding.pop_front());
            }
            if let Some(remaining) = remaining {
                *remaining = remaining.saturating_sub(size);
            }
            batch
        };
        for job in &mut batch {
            job.decode_due = false;
            job.waits_for_capture = false;
        }
        let start = Instant::now();
        self.core.step_batch(&mut batch);
        let elapsed = Instant::now().saturating_duration_since(start);
        let attempted = batch.iter().filter(|job| !job.waits_for_capture).count();
        for job in batch {
            self.requeue(job);
        }
        if attempted > 0 {
            let micros = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
            self.core.last_unit = (micros, attempted);
        }
    }

    fn yield_unit(&mut self, grouped: bool, remaining: &mut usize) -> bool {
        let core = &mut self.core;
        let mut grouped = grouped;
        if grouped {
            let scan = *remaining;
            retire_stopped(&mut self.queues.decoding, remaining, scan, |job| core.stopped(job));
            if *remaining == 0 {
                return false;
            }
            grouped = core.adapted_running > 0;
        }
        let waiting = self.queues.decoding.len().min(*remaining);
        let Some(work) = self.core.shared.policy.between_groups(waiting) else { return false };
        self.decode_unit(grouped, work, Some(remaining));
        true
    }

    /// Between two layer groups of a prompt pass, the prompt's request is in
    /// no queue: this round only decodes. Every decoder steps once, in batches
    /// of at most the profile's width, as every due decoder does between
    /// ordinary prefill chunks. Nothing is admitted or prefilled. A decoder
    /// whose capture has finished rejoins the round; a prompt's capture waits
    /// until the pass ends. Whether there was a round.
    pub fn yield_round(&mut self) -> bool {
        self.resume_captured(true);
        if self.queues.decoding.is_empty() {
            return false;
        }
        self.core.shared.common.advance();
        self.core.round_remaining = 0;
        self.core.yield_rounds += 1;
        let start = Instant::now();
        // Stepped requests move to the back. Blocked captures leave this round
        // and rejoin as due when the next round resumes captures.
        let mut remaining = self.queues.decoding.len();
        while remaining > 0 && !self.queues.decoding.is_empty() {
            let grouped = self.core.adapted_running > 0;
            if !self.yield_unit(grouped, &mut remaining) {
                break;
            }
        }
        self.core.yield_ms += elapsed_ms(start);
        true
    }

    /// Readies the rows of a batch that is about to form. Whether first output
    /// may wait for it.
    fn prepare_batches(&mut self, grouped: bool) -> bool {
        let shared = self.core.shared;
        let host = &shared.common.host;
        let queues = &mut self.queues;
        let residents = queues.prefilling.len() + queues.decoding.len();
        if !shared.common.options.multi_token_decode
            || residents < 2
            || queues.prefilling.is_empty()
        {
            return false;
        }
        let mut failed = Vec::new();
        let mut prepare = |job: &Job| {
            if let Err(failure) = host.prepare_batch(job.lane()) {
                failed.push((job.id(), failure));
            }
        };
        let rows = || queues.prefilling.iter().chain(&queues.decoding);
        let forming = if grouped {
            let next = shared.policy.next_prefill(&self.prompts);
            let Some(chosen) = next.and_then(|at| queues.prefilling.get(at)) else {
                return false;
            };
            let groups = Groups::new(host, chosen, rows());
            let mut chosen_prepared = false;
            for job in rows() {
                let peers = rows().filter(|other| groups.compatible(job, other)).count();
                if peers >= 2 && shared.plan(peers).batched {
                    prepare(job);
                    chosen_prepared |= job.id() == chosen.id();
                }
            }
            // Mix ready decoders, but never delay first output to form a mixed
            // batch.
            chosen_prepared
                && queues
                    .decoding
                    .iter()
                    .any(|ready| ready.decode_due && groups.same_selection(chosen, ready))
        } else if shared.plan(residents).batched {
            rows().for_each(|job| prepare(job));
            true
        } else {
            false
        };
        for (id, failure) in failed {
            for jobs in [&mut queues.prefilling, &mut queues.decoding] {
                if let Some(job) = jobs.iter_mut().find(|job| job.id() == id) {
                    self.core.fail(job, failure);
                }
                jobs.retain(|job| !job.done);
            }
        }
        forming
    }

    /// Runs the next work unit.
    fn step(&mut self, grouped: bool) {
        let shared = self.core.shared;
        shared.common.advance();
        let prefilled = self.core.prefilled_tokens;
        self.prompts.clear();
        self.prompts.extend(self.queues.prefilling.iter().map(|job| Prompt {
            remaining_tokens: job.numbers.prompt_tokens - job.position,
            position: job.position,
            waited_tokens: prefilled - job.prefill_mark - job.numbers.prefill_tokens,
            arrival: job.id(),
        }));
        let forming_batch = self.prepare_batches(grouped);
        self.decoders.clear();
        self.decoders.extend(
            self.queues
                .decoding
                .iter()
                .map(|job| Decoder { due: job.decode_due, started: !job.tokens.is_empty() }),
        );
        let held = self.queues.residents() + self.queues.waiting.len();
        let queues = WorkQueues {
            prefilling: &self.prompts,
            decoding: &self.decoders,
            capturing: !self.queues.capturing.is_empty(),
            forming_batch,
            after_decode: self.core.consecutive_prefills == 0,
            admission_open: held < shared.common.options.capacity,
        };
        let work = match shared.policy.next(&queues, &self.core.prefill_rate) {
            Some(Work::Prefill(work)) => work,
            Some(Work::Decode(work)) => return self.decode_unit(grouped, work, None),
            None => return,
        };
        let Some(mut job) = self.queues.prefilling.remove(work.request) else { return };
        self.step_prefill(&mut job, &work);
        if job.prefill_complete {
            job.decode_due = true;
        }
        self.requeue(job);
        if work.beside_decoders {
            for job in &mut self.queues.decoding {
                job.decode_due = true;
            }
        }
    }

    /// Waits for work with nothing to run.
    fn wait(&mut self) {
        let shared = self.core.shared;
        let common = &shared.common;
        let options = &common.options;
        let held = self.queues.residents() + self.queues.waiting.len();
        let wake = |queue: &crate::queue::Queue| {
            common.stopping() || queue.stopping || (!queue.is_empty() && held < options.capacity)
        };
        let mut queue = lock(&shared.queue);
        if held > 0 {
            let soon = Instant::now() + Duration::from_millis(1);
            drop(wait_until(&shared.arrived, queue, soon, wake));
            return;
        }
        // Idle: the pool returns memory only running work holds, on going idle
        // and about once a second while idle, since another process may need
        // memory at any time. The device is probed at its own interval. Only
        // this wait has a timer, which an arrival interrupts: no clock checks
        // or device polling are added to active work units.
        let probe_interval = Duration::from_millis(options.device_probe_interval_ms);
        let tick = probe_interval.min(Duration::from_millis(options.idle_interval_ms));
        let mut next_probe = Instant::now() + probe_interval;
        while !wake(&queue) {
            drop(queue);
            common.host.idle();
            queue = lock(&shared.queue);
            if wake(&queue) {
                return;
            }
            shared.loop_working.store(false, Ordering::Relaxed);
            let (guard, woken) = wait_until(&shared.arrived, queue, Instant::now() + tick, wake);
            queue = guard;
            common.advance();
            shared.loop_working.store(true, Ordering::Relaxed);
            if woken {
                return;
            }
            if Instant::now() >= next_probe {
                drop(queue);
                if common.host.poll_device_lost() {
                    shared.mark_device_lost("idle device probe failed");
                    return;
                }
                queue = lock(&shared.queue);
                next_probe = Instant::now() + probe_interval;
            }
        }
    }

    pub fn run(&mut self) {
        let shared = self.core.shared;
        let common = &shared.common;
        while !common.stopping() && !shared.device_lost() {
            shared.loop_working.store(true, Ordering::Relaxed);
            self.stop_queued();
            self.resume_captured(false);
            // Running requests keep their state before new ones take any.
            if common.options.shared_state {
                self.extend_decode_state();
            }
            self.admit();
            if shared.device_lost() {
                break;
            }
            if self.core.adapted_running > 0 {
                let Self { core, queues, .. } = self;
                queues.prefilling.retain_mut(|job| !core.stopped(job));
                let mut remaining = core.round_remaining;
                let scan = queues.decoding.len();
                retire_stopped(&mut queues.decoding, &mut remaining, scan, |job| core.stopped(job));
                // The last one with adapters ends the round.
                core.round_remaining = if core.adapted_running > 0 { remaining } else { 0 };
                if core.adapted_running > 0 {
                    self.step(true);
                    continue;
                }
            }
            if !self.queues.prefilling.is_empty() || !self.queues.decoding.is_empty() {
                self.step(false);
            } else if self.queues.capturing.is_empty() && !self.queues.paused.is_empty() {
                self.preempt_youngest();
            } else {
                self.wait();
            }
        }
        self.cancel_all();
    }

    fn preempt_youngest(&mut self) {
        let paused = &mut self.queues.paused;
        let youngest = (0..paused.len()).max_by_key(|&at| paused[at].id());
        if let Some(mut job) = youngest.and_then(|at| paused.remove(at)) {
            self.core.preempt(&mut job);
        }
        self.core.shared.common.advance();
    }

    fn cancel_all(&mut self) {
        let queued = lock(&self.core.shared.queue).drain();
        let queues = std::mem::take(&mut self.queues);
        let running = queues.prefilling.into_iter().chain(queues.decoding);
        let blocked = queues.capturing.into_iter().chain(queues.paused).chain(queues.waiting);
        for mut job in queued.into_iter().chain(running).chain(blocked) {
            self.core.cancel(&mut job);
        }
    }
}
