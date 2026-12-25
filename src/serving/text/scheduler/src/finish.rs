//! How a request ends, and the checks that end it early.

use crate::abi::*;
use crate::host::{Failure, Logprobs};
use crate::log::{General, Level};
use crate::request::Job;
use crate::scheduler::Shared;
use crate::sync::{elapsed_ms, lock};
use crate::worker::Core;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

/// How often decode progress is logged, in tokens.
const PROGRESS_INTERVAL: usize = 50;

fn tokens_per_second(tokens: usize, milliseconds: f64) -> f64 {
    if milliseconds > 0.0 { tokens as f64 * 1000.0 / milliseconds } else { 0.0 }
}

impl Shared {
    /// Ends a publication wait, if the request is in one.
    pub fn end_publication_wait(&self, job: &mut Job, reason: &str) {
        if std::mem::take(&mut job.publication.waiting) {
            self.log_publication_wait(job, "release", reason);
        }
    }

    pub fn log_publication_wait(&self, job: &Job, stage: &str, release: &str) {
        self.common.log(Level::Info, "cache", || {
            let wait = &job.publication;
            let mut line = format!(
                "event=publication_wait request={} stage={stage} checkpoint_id={} \
                 pending_tokens={} available_tokens={} limit_ms={}",
                job.id(),
                wait.publication.checkpoint_id,
                wait.publication.pending_tokens,
                wait.publication.available_tokens,
                General(wait.limit_ms),
            );
            if let Some(start) = wait.start {
                line += &format!(" wait_ms={}", General(elapsed_ms(start)));
            }
            if !release.is_empty() {
                line += &format!(" release={release}");
            }
            line
        });
    }

    pub fn log_prefill_progress(&self, job: &Job, chunk_tokens: usize, chunk_ms: f64) {
        if !self.common.options.log_progress {
            return;
        }
        self.common.log(Level::Info, "progress", || {
            let numbers = &job.numbers;
            let total = numbers.prompt_tokens.saturating_sub(numbers.cached_prompt_tokens);
            let processed = numbers.prefill_tokens.min(total);
            let percentage =
                if total > 0 { processed as f64 * 100.0 / total as f64 } else { 100.0 };
            format!(
                "request={} phase=prefill tokens={processed}/{total} \
                 percentage={percentage:.1} chunk_tps={:.1} avg_tps={:.1}",
                job.id(),
                tokens_per_second(chunk_tokens, chunk_ms),
                tokens_per_second(numbers.prefill_tokens, numbers.prefill_ms),
            )
        });
    }

    pub fn log_decode_progress(&self, job: &mut Job, last: bool) {
        let generated = job.tokens.len();
        if !self.common.options.log_progress
            || generated == 0
            || generated == job.logged_tokens
            || (!last && generated / PROGRESS_INTERVAL == job.logged_tokens / PROGRESS_INTERVAL)
            || !self.common.host.log_enabled(Level::Info)
        {
            return;
        }
        let numbers = &job.numbers;
        let limit = job.token_limit;
        let percentage = if limit > 0 { generated as f64 * 100.0 / limit as f64 } else { 100.0 };
        let mut line = format!(
            "request={} phase=decode tokens={generated}/{limit} percentage={percentage:.1} \
             chunk_tps={:.1} avg_tps={:.1}",
            job.id(),
            tokens_per_second(generated - job.logged_tokens, numbers.decode_ms - job.logged_ms),
            tokens_per_second(generated, numbers.decode_ms),
        );
        if numbers.draft_tokens > 0 {
            line += &format!(
                " draft_accepted={} draft_proposed={} acceptance_percentage={:.1}",
                numbers.draft_accepted_tokens,
                numbers.draft_tokens,
                numbers.draft_accepted_tokens as f64 * 100.0 / numbers.draft_tokens as f64,
            );
        }
        self.common.host.log(Level::Info, "progress", &line);
        job.logged_tokens = generated;
        job.logged_ms = job.numbers.decode_ms;
    }
}

impl Core<'_> {
    pub fn enter_runnable(&mut self, job: &mut Job) {
        if job.request.options.adapted {
            job.counted_adapted = true;
            self.adapted_running += 1;
        }
    }

    pub fn leave_runnable(&mut self, job: &mut Job) {
        if std::mem::take(&mut job.counted_adapted) {
            self.adapted_running -= 1;
            if self.adapted_running == 0 {
                self.round_remaining = 0;
            }
        }
    }

    /// Ends a request that is cancelled, past its deadline or on a lost
    /// device. Whether it has ended.
    pub fn stopped(&mut self, job: &mut Job) -> bool {
        if job.done {
            return true;
        }
        if self.shared.device_lost() {
            self.fail(job, Failure::Reason(REASON_DEVICE_LOST));
        } else if job.request.expired() {
            self.shared.end_publication_wait(job, "deadline");
            self.fail(job, Failure::Reason(REASON_DEADLINE));
        } else {
            match job.request.cancelled(false) {
                Ok(false) => return false,
                Ok(true) => self.cancel(job),
                Err(failure) => self.fail(job, failure),
            }
        }
        true
    }

    /// Ends a request whose work unit failed, unless it was stopped anyway.
    pub fn stop_or_fail(&mut self, job: &mut Job, failure: Failure) {
        // The check may replace the exception the lane keeps only by one of
        // its own, which then is the failure.
        if !self.stopped(job) {
            self.fail(job, failure);
        }
    }

    /// Whether the device survived the failure. A GPU reset leaves this
    /// process's device context unusable for good, and every later work unit
    /// then fails with a raw driver message. The device is probed only after a
    /// model failure, on this thread between work units, so the probe never
    /// overlaps this scheduler's own GPU work.
    pub fn classify(&mut self, job: &Job, failure: Failure) {
        if let Failure::Reason(reason) = failure {
            self.shared.common.host.fail(job.lane(), reason);
        }
        if !self.shared.device_lost()
            && let Some(reason) = self.shared.common.host.device_error(job.lane())
        {
            self.shared.mark_device_lost(&reason);
        }
    }

    pub fn fail(&mut self, job: &mut Job, failure: Failure) {
        if !job.done {
            self.classify(job, failure);
        }
        self.fail_classified(job);
    }

    /// Ends a request with the exception its lane keeps, or as one of a lost
    /// device.
    pub fn fail_classified(&mut self, job: &mut Job) {
        self.leave_runnable(job);
        self.shared.end_publication_wait(job, "failed");
        if job.done {
            return;
        }
        let host = &self.shared.common.host;
        let lost = self.shared.device_lost();
        if lost {
            host.fail(job.lane(), REASON_DEVICE_LOST);
        }
        if job.admitted {
            if lost {
                lock(&self.shared.common.retained).push(Arc::clone(&job.request));
            } else {
                // It cannot fail; the numbers stay as they are.
                let _ = host.finish(&job.request.lane, INVALIDATE, &mut job.numbers);
            }
        }
        job.numbers.completion_tokens = job.tokens.len();
        job.numbers.has_stop_token = false;
        self.shared.log_decode_progress(job, true);
        job.record_time();
        job.publish_end(true, true);
    }

    pub fn cancel(&mut self, job: &mut Job) {
        self.leave_runnable(job);
        self.shared.end_publication_wait(job, "cancelled");
        if self.shared.device_lost() {
            self.fail(job, Failure::Reason(REASON_DEVICE_LOST));
            return;
        }
        let ended = self.finish_cancelled(job);
        job.publish_end(ended.is_err(), true);
    }

    fn finish_cancelled(&mut self, job: &mut Job) -> Result<(), Failure> {
        let host = &self.shared.common.host;
        if job.admitted {
            host.finish(&job.request.lane, CANCEL, &mut job.numbers)?;
        }
        job.numbers.cancelled = true;
        self.finalize(job, FINISH_CANCELLED)?;
        self.shared.log_decode_progress(job, true);
        job.record_time();
        host.record(job.lane(), &job.numbers, None);
        Ok(())
    }

    fn finalize(&self, job: &mut Job, reason: GufoSchedulerFinishReason) -> Result<(), Failure> {
        let common = &self.shared.common;
        job.numbers.completion_tokens = job.tokens.len();
        job.numbers.finish_reason = reason;
        // Held text may match a stop string, or a cancel arrive, after the
        // stop.
        if reason != FINISH_STOP {
            job.numbers.has_stop_token = false;
        }
        if job.inter_token_samples > 0 {
            job.numbers.mean_inter_token_ms = job.inter_token_ms / job.inter_token_samples as f64;
        }
        if !common.options.incremental_text_is_exact {
            job.text = common.host.decode_text(job.lane(), &job.tokens)?;
        }
        Ok(())
    }

    /// Generation ended before a token showed what the text the runner holds
    /// back is: it is the reply's last text, after the last token's piece.
    fn publish_held_text(
        &self,
        job: &mut Job,
        reason: &mut GufoSchedulerFinishReason,
    ) -> Result<(), Failure> {
        let options = &self.shared.common.options;
        let held = self.shared.common.host.held_text(job.lane())?;
        if held.is_empty() {
            return Ok(());
        }
        if held.len() > options.max_output_bytes_per_request - job.generated_bytes {
            return Err(Failure::Reason(REASON_OUTPUT_LIMIT));
        }
        job.generated_bytes += held.len();
        let exact = options.incremental_text_is_exact;
        if let (true, Some(end)) = (exact, job.piece_ends.last_mut()) {
            *end += held.len();
        }
        let piece = if job.stops.enabled() { job.stops.push(&held) } else { held };
        if exact {
            job.text.extend_from_slice(&piece);
        }
        if !piece.is_empty() && !job.publish_piece(&piece, Logprobs::NONE, 0) {
            return Err(Failure::Reason(REASON_BACKPRESSURE));
        }
        if job.stops.stopped() {
            *reason = FINISH_STOP_SEQUENCE;
        }
        Ok(())
    }

    pub fn succeed(
        &mut self,
        job: &mut Job,
        mut reason: GufoSchedulerFinishReason,
    ) -> Result<(), Failure> {
        if reason == FINISH_STOP || reason == FINISH_LENGTH {
            self.publish_held_text(job, &mut reason)?;
        }
        if job.stops.enabled() {
            let tail = job.stops.finish();
            job.text.extend_from_slice(&tail);
            if !tail.is_empty() && !job.publish_piece(&tail, Logprobs::NONE, 0) {
                return Err(Failure::Reason(REASON_BACKPRESSURE));
            }
        }
        // A stop may land on a preview, a token not advanced yet, or inside an
        // accepted speculative block. Retain only correctly labelled executed
        // state, as an interrupted request does.
        let finish = if reason == FINISH_STOP_SEQUENCE { COMMIT_COMPLETED } else { COMMIT };
        let host = &self.shared.common.host;
        host.finish(&job.request.lane, finish, &mut job.numbers)?;
        self.finalize(job, reason)?;
        let seconds =
            Instant::now().saturating_duration_since(job.request.options.start).as_secs_f64();
        self.shared.log_decode_progress(job, true);
        // Recorded here rather than by the HTTP adapter, so a client that
        // leaves before reading the result still counts.
        job.record_time();
        host.record(job.lane(), &job.numbers, Some(seconds));
        self.leave_runnable(job);
        job.publish_end(false, false);
        Ok(())
    }

    /// Makes room when every running request is paused for shared state, as
    /// none can free any: stops the most recently admitted one, retryably, so
    /// the others continue.
    pub fn preempt(&mut self, job: &mut Job) {
        self.shared.state_preemptions.fetch_add(1, Ordering::Relaxed);
        self.shared.common.metrics.request_preemptions.add_u64(1);
        self.shared.log_state_wait(job, "state_preempted");
        self.fail(job, Failure::Reason(REASON_MEMORY_PRESSURE));
    }
}
