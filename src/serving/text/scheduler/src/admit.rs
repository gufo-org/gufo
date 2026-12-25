//! Admission: from the queue, through waits worth their time, to a session.

use crate::abi::{GufoSchedulerAdmission, NEVER};
use crate::host::{Admit, Failure};
use crate::log::{General, Level};
use crate::request::{Job, Phase, PrefixWait, Watch};
use crate::sync::{elapsed_ms, lock};
use crate::worker::Worker;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

/// What became of a request that admission looked at.
enum Admission {
    /// It waits for something that is worth it.
    Waits,
    Admitted,
    /// It ended.
    Ended,
}

impl Worker<'_> {
    /// Whether a request parked behind a leader may go on: the leader's
    /// checkpoint is retained, or it can no longer publish it.
    fn prefix_settled(&self, job: &Job, wait: &PrefixWait) -> Result<bool, Failure> {
        let residents = self.queues.prefilling.iter().chain(&self.queues.capturing);
        let Some(leader) = residents.into_iter().find(|other| other.id() == wait.leader) else {
            return Ok(true);
        };
        if leader.done || leader.prefill_complete || leader.position > wait.position {
            return Ok(true);
        }
        Ok(leader.position == wait.position
            && self.core.shared.common.host.cached_tokens(job.lane())? >= wait.position)
    }

    /// Drops stopped waiting requests and releases settled ones in arrival
    /// order. Released requests are admitted before newer queued ones.
    fn update_waiting(&mut self) {
        let busy = self.queues.running() || !self.queues.prefilling.is_empty();
        for _ in 0..self.queues.waiting.len() {
            let Some(mut job) = self.queues.waiting.pop_front() else { return };
            if self.core.stopped(&mut job) {
                continue;
            }
            match self.update_waiter(&mut job, busy) {
                Ok(()) => self.queues.waiting.push_back(job),
                Err(failure) => self.core.fail(&mut job, failure),
            }
        }
    }

    fn update_waiter(&mut self, job: &mut Job, busy: bool) -> Result<(), Failure> {
        let shared = self.core.shared;
        let common = &shared.common;
        if let Some(wait) = &job.prefix
            && self.prefix_settled(job, wait)?
        {
            let wait_ms = elapsed_ms(wait.start);
            common.debug("cache", || {
                format!(
                    "event=shared_prefix_ready id={} leader={} tokens={} wait_ms={}",
                    job.id(),
                    wait.leader,
                    wait.position,
                    General(wait_ms)
                )
            });
            job.numbers.shared_prefix_wait_ms = wait_ms;
            job.prefix = None;
        }
        // Read, or nothing left to wait for: restoring now stops no one.
        if job.disk_waiting {
            let read = common.host.disk_warm(job.lane());
            if read || !busy {
                job.disk_waiting = false;
                common.log(Level::Info, "cache", || {
                    let wait_ms = job.disk_start.map_or(0.0, elapsed_ms);
                    format!(
                        "event=disk_warm_wait request={} read={} wait_ms={}",
                        job.id(),
                        u8::from(read),
                        General(wait_ms)
                    )
                });
            }
        }
        if job.publication.waiting {
            let checkpoint = job.publication.publication.checkpoint_id;
            if let Some(ended) = match common.host.pending_publication(job.lane(), checkpoint)? {
                // Published, failed or superseded: the matching job is no
                // longer pending. Its completion log has this checkpoint ID.
                None => Some("not_pending"),
                Some(pending) => {
                    let wait = &mut job.publication;
                    wait.publication = pending;
                    if !pending.worthwhile {
                        Some("available")
                    } else if pending.limit_ms < 0.0 {
                        Some("no_estimate")
                    } else {
                        // Better usable cache or faster recent prefill may
                        // shorten the original deadline. Neither slower samples
                        // nor a new disk job may extend it or restart this
                        // request's one publication wait.
                        if pending.limit_ms < wait.limit_ms {
                            wait.limit_ms = pending.limit_ms;
                            wait.capped = pending.capped;
                        }
                        wait.exhausted =
                            wait.start.is_some_and(|start| elapsed_ms(start) >= wait.limit_ms);
                        wait.exhausted.then_some(if wait.capped { "cap" } else { "cost_bound" })
                    }
                }
            } {
                shared.end_publication_wait(job, ended);
            }
        }
        Ok(())
    }

    /// Parks a cold request behind a resident one that is still prefilling the
    /// longest prefix both prompts share. That request publishes a checkpoint
    /// there, so this one restores it instead of prefilling the same tokens in
    /// lockstep. Prefill runs one request at a time, so waiting costs nothing.
    fn wait_for_shared_prefix(&self, job: &mut Job) -> Result<bool, Failure> {
        let common = &self.core.shared.common;
        let host = &common.host;
        if std::mem::replace(&mut job.prefix_considered, true)
            || !job.request.options.cache_prompt
            // Parked requests hold no runner lease; bound their reservations
            // like admitted ones.
            || self.queues.waiting.len() + 1 >= common.options.capacity
        {
            return Ok(false);
        }
        let mut leader: Option<&Job> = None;
        let mut common_tokens = 0;
        for resident in self.queues.prefilling.iter().chain(&self.queues.capturing) {
            if resident.done || !resident.request.options.cache_capture || resident.prefill_complete
            {
                continue;
            }
            // 0 for another selection of adapters or other inputs.
            let tokens = host.shared_tokens(job.lane(), resident.lane())?;
            if tokens > common_tokens && tokens > resident.position {
                leader = Some(resident);
                common_tokens = tokens;
            }
        }
        let Some(leader) = leader else { return Ok(false) };
        // A longer retained prefix, such as this conversation's previous turn,
        // already beats waiting for a peer.
        let cached = host.cached_tokens(job.lane())?;
        // A leader may have leased a deeper native frontier than a sibling can
        // restore. Share its next planned checkpoint even for a short suffix:
        // replaying generated tokens through prefill can change recurrent
        // state. Ordinary cold-prefix sharing keeps its minimum-work threshold.
        let gain = if leader.numbers.cached_prompt_tokens > cached {
            1
        } else {
            common.options.shared_prefix_min_tokens
        };
        if common_tokens < cached + gain {
            return Ok(false);
        }
        let position = host.share_checkpoint(leader.lane(), common_tokens)?;
        if position < cached + gain {
            return Ok(false);
        }
        common.debug("cache", || {
            format!(
                "event=shared_prefix_wait id={} leader={} tokens={position} cached={cached} \
                 prompt_tokens={}",
                job.id(),
                leader.id(),
                job.numbers.prompt_tokens
            )
        });
        job.prefix = Some(PrefixWait { leader: leader.id(), position, start: Instant::now() });
        Ok(true)
    }

    /// Aligns a replayed answer to the frontier that sampled it. Admission
    /// runs after earlier requests on this scheduler committed their
    /// frontiers, so an immediate retry after a cancelled stream sees the
    /// cancelled frontier regardless of when its HTTP request arrived.
    fn align_prompt(&self, job: &mut Job) -> Result<(), Failure> {
        let common = &self.core.shared.common;
        if !std::mem::take(&mut job.align_prompt) {
            return Ok(());
        }
        let Some((tokens, longest)) = common.host.align_prompt(job.lane())? else {
            return Ok(());
        };
        // The aligned prompt may be longer. Its output still ends with the
        // context or the shared state, which refuses a prompt past it.
        job.numbers.prompt_tokens = tokens;
        job.token_limit = job.token_limit.min(longest + 1 - tokens.min(longest));
        // `/slots` reads both under this lock.
        let _sessions = lock(&common.sessions);
        job.request.live.prompt_tokens.store(tokens, Ordering::Relaxed);
        job.request.live.token_limit.store(job.token_limit, Ordering::Relaxed);
        Ok(())
    }

    /// Waits for a disk job that writes a much deeper prefix of the prompt.
    fn wait_for_publication(&self, job: &mut Job) -> Result<bool, Failure> {
        if !job.request.options.cache_prompt || job.publication.start.is_some() {
            return Ok(false);
        }
        let shared = self.core.shared;
        let Some(pending) = shared.common.host.pending_publication(job.lane(), 0)? else {
            return Ok(false);
        };
        job.publication.publication = pending;
        if pending.limit_ms < 0.0 {
            shared.log_publication_wait(job, "skip", "no_estimate");
            return Ok(false);
        }
        job.publication.limit_ms = pending.limit_ms;
        job.publication.capped = pending.capped;
        job.publication.start = Some(Instant::now());
        job.publication.waiting = true;
        shared.log_publication_wait(job, "start", "");
        Ok(true)
    }

    /// Work that would stop running decoders this many microseconds or longer
    /// runs beside them.
    fn beside_after(&self) -> i64 {
        if !self.queues.running() {
            return NEVER;
        }
        let options = &self.core.shared.common.options;
        let decoders = self.queues.decoding.len() + self.queues.capturing.len();
        let rounds = self.core.round_estimate_us(decoders) as f64 * options.restore_beside_rounds;
        let after = options.restore_beside_decoders_after_us.max(rounds as u64);
        i64::try_from(after).unwrap_or(NEVER)
    }

    /// Has a worker read the prompt's disk checkpoint first, while others run.
    fn wait_for_disk(&self, job: &mut Job, beside_after: i64) -> Result<bool, Failure> {
        let queues = &self.queues;
        if !job.request.options.cache_prompt
            || job.disk_start.is_some()
            || (queues.prefilling.is_empty() && !queues.running())
        {
            return Ok(false);
        }
        let shared = self.core.shared;
        // A restore runs beside decoders and captures where its copies run on
        // a copy engine and it would take `beside_after` or longer, but holds
        // up other prompts' prefill and admission: when any wait or prefill,
        // or the restore would stop running work, read its files first.
        let alone =
            queues.prefilling.is_empty() && queues.waiting.is_empty() && shared.nothing_queued();
        let beside = alone && shared.common.options.restores_beside_decode;
        job.disk_start = Some(Instant::now());
        job.disk_waiting =
            shared.common.host.warm_disk(job.lane(), if beside { beside_after } else { NEVER })?;
        Ok(job.disk_waiting)
    }

    /// Reserves the tokens the request may write, or waits behind earlier
    /// waiters until they fit.
    fn wait_for_state(&self, job: &mut Job) -> Result<bool, Failure> {
        let shared = self.core.shared;
        if !shared.common.options.shared_state || job.state_reserved {
            return Ok(false);
        }
        let behind = self.queues.waiting.iter().any(|waiter| waiter.memory_waiting);
        if !behind && shared.reserve_state(job)? {
            return Ok(false);
        }
        job.memory_waiting = true;
        job.memory_start = Some(Instant::now());
        shared.state_waits.fetch_add(1, Ordering::Relaxed);
        shared.log_state_wait(job, "state_wait");
        Ok(true)
    }

    fn admit_one(&mut self, job: &mut Job) -> Result<Admission, Failure> {
        if self.core.stopped(job) {
            return Ok(Admission::Ended);
        }
        self.align_prompt(job)?;
        if self.wait_for_shared_prefix(job)? || self.wait_for_publication(job)? {
            return Ok(Admission::Waits);
        }
        let beside_after = self.beside_after();
        if self.wait_for_disk(job, beside_after)? || self.wait_for_state(job)? {
            return Ok(Admission::Waits);
        }
        let shared = self.core.shared;
        let common = &shared.common;
        let watch = Watch { request: Arc::downgrade(&job.request), common: Arc::clone(common) };
        let waited_checkpoint =
            if job.publication.exhausted { job.publication.publication.checkpoint_id } else { 0 };
        // A restore's copies use restore streams only, and a wait for a disk
        // write uses none, so running decoders keep stepping while they run.
        let mut round = || self.yield_round();
        job.admitting = true;
        let admitted = common.host.admit(
            job.lane(),
            Admit {
                watch: Box::into_raw(Box::new(watch)),
                waited_checkpoint,
                beside_after_us: beside_after,
                round: (beside_after != NEVER).then_some(&mut round),
            },
        );
        // What the session did not claim has returned to the budget.
        job.state_reserved = false;
        let admitted = admitted?;
        // Each admission may restore or capture a checkpoint of its own.
        common.advance();
        let Some(admission) = admitted else {
            self.core.cancel(job);
            return Ok(Admission::Ended);
        };
        self.record_admission(job, &admission);
        Ok(Admission::Admitted)
    }

    fn record_admission(&mut self, job: &mut Job, admission: &GufoSchedulerAdmission) {
        let common = &self.core.shared.common;
        let metrics = &common.metrics;
        job.admitted = true;
        job.constrained = admission.constrained;
        job.position = admission.position;
        job.prefill_complete = admission.prefill_complete;
        let numbers = &mut job.numbers;
        numbers.cache_hit = admission.cache_hit;
        numbers.cache_disk_hit = admission.disk_hit;
        numbers.cache_common_prefix_tokens = admission.common_prefix_tokens;
        numbers.cache_checkpoint_tokens = admission.checkpoint_tokens;
        numbers.cached_prompt_tokens = admission.cached_prompt_tokens;
        numbers.cache_restore_bytes = admission.restore_bytes;
        numbers.cache_restore_ms = admission.restore_ms;
        metrics.logical_prompt_tokens.add_u64(numbers.prompt_tokens as u64);
        if job.request.options.cache_prompt {
            metrics.prefix_cache_queries.add_u64(numbers.prompt_tokens as u64);
            let hits = numbers.cached_prompt_tokens.min(numbers.prompt_tokens);
            metrics.prefix_cache_hits.add_u64(hits as u64);
        }
        job.request
            .live
            .cached_prompt_tokens
            .store(numbers.cached_prompt_tokens, Ordering::Relaxed);
        numbers.queue_ms = elapsed_ms(job.request.options.start);
        metrics.queue_seconds.observe(numbers.queue_ms / 1e3);
        numbers.resident_requests_at_admission = self.queues.residents() + 1;
        self.core.enter_runnable(job);
        job.publish_admission();
        job.publish_progress();
        job.request.set_phase(Phase::Admitted);
        job.request.set_phase(if job.prefill_complete {
            Phase::DecodeReady
        } else {
            Phase::Prefilling
        });
    }

    fn pop_released(&mut self) -> Option<Box<Job>> {
        let at = self.queues.waiting.iter().position(|job| job.released())?;
        self.queues.waiting.remove(at)
    }

    pub fn admit(&mut self) {
        self.update_waiting();
        let shared = self.core.shared;
        let options = &shared.common.options;
        if options.shared_state {
            self.update_memory_waiters();
        }
        // Captures and decoders paused for shared state keep both their runner
        // leases and their sessions until they resume or stop.
        while !shared.common.stopping() && self.queues.residents() < options.capacity {
            let next = self.pop_released().or_else(|| {
                // Parked followers already reserve a visible session. They may
                // resume in place, but new arrivals must respect that.
                if self.queues.residents() + self.queues.waiting.len() >= options.capacity
                    || shared.nothing_queued()
                {
                    return None;
                }
                lock(&shared.queue).pop(|job| job.take_session(&shared.slots))
            });
            let Some(mut job) = next else { return };
            match self.admit_one(&mut job) {
                Ok(Admission::Ended) => {}
                Ok(Admission::Waits) => self.queues.waiting.push_back(job),
                Ok(Admission::Admitted) if job.prefill_complete => {
                    job.decode_due = true;
                    self.queues.decoding.push_back(job);
                }
                Ok(Admission::Admitted) => {
                    // The policy picks the order; it ages from here.
                    job.prefill_mark = self.core.prefilled_tokens;
                    self.queues.prefilling.push_back(job);
                }
                Err(failure) => self.core.fail(&mut job, failure),
            }
        }
    }
}
