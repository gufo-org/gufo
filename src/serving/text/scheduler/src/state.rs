//! Shared session state (#715): sessions map more state than fits at once, so
//! each request claims the tokens it may write.

use crate::host::Failure;
use crate::log::{General, Level};
use crate::request::Job;
use crate::scheduler::Shared;
use crate::sync::elapsed_ms;
use crate::worker::Worker;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::Instant;

impl Shared {
    pub fn log_state_wait(&self, job: &Job, event: &str) {
        self.common.log(Level::Info, "memory", || {
            let mut line = format!(
                "event={event} request={} prompt_tokens={} generated_tokens={} \
                 chargeable_bytes={}",
                job.id(),
                job.numbers.prompt_tokens,
                job.tokens.len(),
                self.common.host.state_bytes(),
            );
            if let Some(start) = job.memory_start {
                line += &format!(" wait_ms={}", General(elapsed_ms(start)));
            }
            line
        });
    }

    /// Reserves the state a request claims at admission, reclaiming idle state
    /// when short.
    pub fn reserve_state(&self, job: &mut Job) -> Result<bool, Failure> {
        if !job.state_reserved {
            job.state_reserved = self.common.host.reserve_state(job.lane(), job.token_limit)?;
        }
        Ok(job.state_reserved)
    }

    fn extend_state(&self, job: &Job) -> Result<bool, Failure> {
        self.common.host.extend_state(job.lane(), job.tokens.len(), job.token_limit)
    }
}

impl Worker<'_> {
    /// Gives memory waiters their state in arrival order: a later one never
    /// passes the oldest, so a long prompt is not starved by short ones. They
    /// wait as requests wait for a session, until their deadline: state frees
    /// as running requests end, and a waiter fits once nothing else runs.
    pub fn update_memory_waiters(&mut self) {
        let mut at = 0;
        while let Some(job) = self.queues.waiting.get_mut(at) {
            if job.memory_waiting && !job.done {
                match self.core.shared.reserve_state(job) {
                    Ok(true) => {
                        self.core.shared.log_state_wait(job, "state_wait_end");
                        job.memory_waiting = false;
                    }
                    Ok(false) => return,
                    Err(failure) => {
                        self.core.fail(job, failure);
                        self.queues.waiting.remove(at);
                        continue;
                    }
                }
            }
            at += 1;
        }
    }

    /// Keeps each decoder's claim ahead of its position. One whose claim
    /// cannot grow, even after reclaiming idle sessions' state, pauses until
    /// state frees; paused requests resume first.
    pub fn extend_decode_state(&mut self) {
        let core = &mut self.core;
        let queues = &mut self.queues;
        let mut paused = VecDeque::new();
        for mut job in std::mem::take(&mut queues.paused) {
            if core.stopped(&mut job) {
                continue;
            }
            match core.shared.extend_state(&job) {
                Ok(false) => paused.push_back(job),
                Ok(true) => {
                    core.shared.log_state_wait(&job, "state_resumed");
                    job.memory_start = None;
                    core.enter_runnable(&mut job);
                    job.decode_due = true;
                    queues.decoding.push_back(job);
                }
                Err(failure) => core.fail(&mut job, failure),
            }
        }
        let mut at = 0;
        while let Some(job) = queues.decoding.get(at) {
            let extended = core.shared.extend_state(job);
            if extended == Ok(true) {
                at += 1;
                continue;
            }
            let Some(mut job) = queues.decoding.remove(at) else { break };
            if at < core.round_remaining {
                core.round_remaining -= 1;
            }
            if let Err(failure) = extended {
                core.fail(&mut job, failure);
                continue;
            }
            job.memory_start = Some(Instant::now());
            core.shared.state_pauses.fetch_add(1, Ordering::Relaxed);
            core.shared.log_state_wait(&job, "state_paused");
            core.leave_runnable(&mut job);
            paused.push_back(job);
        }
        queues.paused = paused;
    }
}
