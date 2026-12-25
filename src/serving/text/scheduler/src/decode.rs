//! Decode steps: one request or a batch, one token or several.

use crate::abi::*;
use crate::host::{Failure, Logprobs, Row, piece};
use crate::request::{Job, Phase};
use crate::sync::{elapsed_ms, milliseconds};
use crate::worker::Core;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::time::Instant;

/// A request that is ready for the model, by its place in the batch.
struct Ready {
    at: usize,
    start: Instant,
}

fn max_tokens(job: &Job) -> usize {
    // A previewed token is published already, and its step still to run.
    job.token_limit - job.tokens.len() + usize::from(job.preview.is_some())
}

/// The first token of a step must be the one a preview published.
fn check_preview(job: &Job, token: Option<u32>) -> Result<(), Failure> {
    match job.preview {
        Some(preview) if token != Some(preview) => Err(Failure::Reason(REASON_PREVIEW_MISMATCH)),
        _ => Ok(()),
    }
}

impl Core<'_> {
    /// Keeps a token's logprobs for the result. They are bounded by the token
    /// budget, not the text byte limit: at top_logprobs 20 that limit would
    /// end a default request near 600 tokens.
    fn keep_logprobs(
        &self,
        job: &Job,
        logprobs: *const c_void,
    ) -> Result<(Logprobs, usize), Failure> {
        if logprobs.is_null() {
            return Ok((Logprobs::NONE, 0));
        }
        self.shared.common.host.keep_logprobs(job.lane(), logprobs)
    }

    /// Notes the token that ends the reply; its logprobs still go out.
    fn publish_stop(
        &self,
        job: &mut Job,
        (token, logprobs): (Option<u32>, *const c_void),
    ) -> Result<(), Failure> {
        job.numbers.stop_token = token.unwrap_or(0);
        job.numbers.has_stop_token = token.is_some();
        let (kept, bytes) = self.keep_logprobs(job, logprobs)?;
        if !kept.is_none() && !job.publish_piece(&[], kept, bytes) {
            return Err(Failure::Reason(REASON_LOGPROBS_BACKPRESSURE));
        }
        Ok(())
    }

    /// Publishes a selected token. False when the request ended with it.
    fn publish_token(
        &mut self,
        job: &mut Job,
        token: &GufoSchedulerToken,
    ) -> Result<bool, Failure> {
        let shared = self.shared;
        let options = &shared.common.options;
        let metrics = &shared.common.metrics;
        let text = piece(token);
        if text.len() > options.max_output_bytes_per_request - job.generated_bytes {
            self.fail(job, Failure::Reason(REASON_OUTPUT_LIMIT));
            return Ok(false);
        }
        let now = Instant::now();
        if let Some(previous) = job.previous_token.replace(now) {
            let gap = now.saturating_duration_since(previous);
            let gap_ms = milliseconds(gap);
            metrics.inter_token_seconds.observe(gap.as_secs_f64());
            job.inter_token_ms += gap_ms;
            job.inter_token_samples += 1;
            job.numbers.max_inter_token_ms = job.numbers.max_inter_token_ms.max(gap_ms);
        } else {
            job.numbers.ttft_ms =
                milliseconds(now.saturating_duration_since(job.request.options.start));
            metrics.first_token_seconds.observe(job.numbers.ttft_ms / 1e3);
        }
        job.generated_bytes += text.len();
        let (logprobs, logprob_bytes) = self.keep_logprobs(job, token.logprobs)?;
        job.tokens.push(token.token);
        if options.incremental_text_is_exact {
            job.piece_ends.push(job.piece_ends.last().copied().unwrap_or(0) + text.len());
        }
        job.request.live.generated_tokens.store(job.tokens.len(), Ordering::Relaxed);
        metrics.generated_tokens.add_u64(1);
        if let Some(slot) = &job.slot {
            slot.generated_tokens.add_u64(1);
        }
        let safe;
        let filtered = job.stops.enabled();
        let text = if filtered {
            safe = job.stops.push(text);
            &safe[..]
        } else {
            text
        };
        if (!text.is_empty() || !filtered || !logprobs.is_none())
            && !job.publish_piece(text, logprobs, logprob_bytes)
        {
            self.fail(job, Failure::Reason(REASON_BACKPRESSURE));
            return Ok(false);
        }
        if options.incremental_text_is_exact {
            job.text.extend_from_slice(text);
        }
        Ok(!self.stopped(job))
    }

    /// Publishes a decoded token, unless a preview already did.
    fn publish_decoded(
        &mut self,
        job: &mut Job,
        token: &GufoSchedulerToken,
    ) -> Result<bool, Failure> {
        if job.preview.take().is_some() {
            return Ok(true);
        }
        self.publish_token(job, token)
    }

    /// Selects the first token ahead of its step, so the prompt snapshot does
    /// not delay it, then waits for that snapshot. False when the request
    /// cannot step now.
    fn first_snapshot(&mut self, job: &mut Job) -> Result<bool, Failure> {
        let host = &self.shared.common.host;
        if job.tokens.is_empty() && !job.preview_stops {
            let start = Instant::now();
            let mut rows = [Row::new(&job.request, 1)];
            host.decode(STEP_PREVIEW, &mut rows, 1)?;
            if let Some(stop) = rows[0].stop() {
                self.publish_stop(job, stop)?;
                job.preview_stops = true;
            } else if let Some(token) = rows[0].tokens().first() {
                if !self.publish_token(job, token)? {
                    return Ok(false);
                }
                job.preview = Some(token.token);
            }
            job.numbers.decode_ms += elapsed_ms(start);
            job.record_time();
            self.shared.log_decode_progress(job, false);
        }
        if job.stops.stopped() {
            self.succeed(job, FINISH_STOP_SEQUENCE)?;
            return Ok(false);
        }
        if !host.snapshot_ready(job.lane(), true)? {
            job.waits_for_capture = true;
            return Ok(false);
        }
        if job.preview_stops {
            self.succeed(job, FINISH_STOP)?;
            return Ok(false);
        }
        Ok(!self.stopped(job))
    }

    /// Selects and publishes the next token of a request that steps one token
    /// at a time. The start of its step, or `None` when it has no token to
    /// advance now.
    fn prepare_token(&mut self, job: &mut Job) -> Result<Option<Instant>, Failure> {
        if self.stopped(job) {
            return Ok(None);
        }
        if job.advance_pending {
            return self.prepare_advance(job);
        }
        // A multi-token step that then waited for its prompt snapshot may have
        // published a previewed token or stop already.
        if job.preview_stops && !self.first_snapshot(job)? {
            return Ok(None);
        }
        job.request.set_phase(Phase::Decoding);
        let start = Instant::now();
        let mut rows = [Row::new(&job.request, 1)];
        self.shared.common.host.decode(STEP_SELECT, &mut rows, 1)?;
        let stop = rows[0].stop();
        let token = rows[0].tokens().first();
        check_preview(job, stop.and_then(|(token, _)| token).or(token.map(|token| token.token)))?;
        if let Some(stop) = stop {
            self.publish_stop(job, stop)?;
            job.numbers.decode_ms += elapsed_ms(start);
            self.succeed(job, FINISH_STOP)?;
            return Ok(None);
        }
        let Some(token) = token else { return Err(Failure::Reason(REASON_INTERNAL)) };
        if !self.publish_decoded(job, token)? {
            return Ok(None);
        }
        job.numbers.decode_ms += elapsed_ms(start);
        if job.stops.stopped() {
            self.succeed(job, FINISH_STOP_SEQUENCE)?;
            return Ok(None);
        }
        job.advance_pending = true;
        if self.stopped(job) {
            return Ok(None);
        }
        self.prepare_advance(job)
    }

    /// Waits for the prompt snapshot before the published token runs.
    fn prepare_advance(&mut self, job: &mut Job) -> Result<Option<Instant>, Failure> {
        let common = &self.shared.common;
        if !common.host.snapshot_ready(job.lane(), true)? {
            job.waits_for_capture = true;
            return Ok(None);
        }
        job.advance_pending = false;
        if common.options.skip_final_advance && job.tokens.len() >= job.token_limit {
            self.succeed(job, FINISH_LENGTH)?;
            return Ok(None);
        }
        // Snapshot capture and work for other requests are outside this step.
        Ok(Some(Instant::now()))
    }

    fn finish_step(&mut self, job: &mut Job, start: Instant) -> Result<(), Failure> {
        job.numbers.decode_ms += elapsed_ms(start);
        job.record_time();
        self.shared.log_decode_progress(job, false);
        if !self.stopped(job) && job.tokens.len() >= job.token_limit {
            self.succeed(job, FINISH_LENGTH)?;
        }
        Ok(())
    }

    /// Runs the token `prepare_token` published.
    fn advance_one(&mut self, job: &mut Job, start: Instant) -> Result<(), Failure> {
        let mut rows = [Row::new(&job.request, 1)];
        self.shared.common.host.decode(STEP_ADVANCE, &mut rows, 1)?;
        self.finish_step(job, start)
    }

    fn step_token(&mut self, job: &mut Job) {
        let stepped = match self.prepare_token(job) {
            Ok(Some(start)) => self.advance_one(job, start),
            Ok(None) => Ok(()),
            Err(failure) => Err(failure),
        };
        if let Err(failure) = stepped {
            self.stop_or_fail(job, failure);
        }
    }

    fn step_alone(&mut self, job: &mut Job) {
        self.consecutive_prefills = 0;
        let options = &self.shared.common.options;
        if !options.multi_token_decode
            && !(options.constrained_multi_token_decode && job.constrained)
        {
            self.step_token(job);
            return;
        }
        // A batched plain advance can defer a published token for snapshot
        // capture. The multi-token step rejects a pending token, so it runs
        // first.
        if job.advance_pending {
            self.step_token(job);
            if job.done || job.advance_pending {
                return;
            }
        }
        self.step_tokens(job);
    }

    /// Adds one step's speculative counts to the request's numbers, to the
    /// copies `/slots` reads, and to the total and session counters, so all of
    /// them advance while the request runs.
    fn record_drafts(&self, job: &mut Job, step: &GufoSchedulerRow) {
        let numbers = &mut job.numbers;
        numbers.draft_rounds += step.draft_rounds;
        numbers.draft_tokens += step.draft_tokens;
        numbers.draft_accepted_tokens += step.draft_accepted_tokens;
        numbers.lookup_tokens += step.lookup_tokens;
        numbers.lookup_accepted_tokens += step.lookup_accepted_tokens;
        let live = &job.request.live;
        live.draft_rounds.store(numbers.draft_rounds, Ordering::Relaxed);
        live.draft_tokens.store(numbers.draft_tokens, Ordering::Relaxed);
        live.draft_accepted_tokens.store(numbers.draft_accepted_tokens, Ordering::Relaxed);
        let metrics = &self.shared.common.metrics;
        metrics.draft_rounds.add_u64(step.draft_rounds as u64);
        metrics.draft_tokens.add_u64(step.draft_tokens as u64);
        metrics.draft_accepted_tokens.add_u64(step.draft_accepted_tokens as u64);
        metrics.lookup_tokens.add_u64(step.lookup_tokens as u64);
        metrics.lookup_accepted_tokens.add_u64(step.lookup_accepted_tokens as u64);
        if let Some(slot) = &job.slot {
            slot.draft_tokens.add_u64(step.draft_tokens as u64);
            slot.draft_accepted_tokens.add_u64(step.draft_accepted_tokens as u64);
        }
    }

    /// Publishes what a multi-token step decoded, and ends the request when
    /// the step did.
    fn publish_step(&mut self, job: &mut Job, row: &Row, start: Instant) -> Result<(), Failure> {
        self.record_drafts(job, row.step());
        check_preview(job, row.tokens().first().map(|token| token.token))?;
        for token in row.tokens() {
            if !self.publish_decoded(job, token)? {
                return Ok(());
            }
            if job.stops.stopped() {
                break;
            }
        }
        job.numbers.decode_ms += elapsed_ms(start);
        job.record_time();
        self.shared.log_decode_progress(job, false);
        if job.stops.stopped() {
            self.succeed(job, FINISH_STOP_SEQUENCE)
        } else if let Some(stop) = row.stop() {
            self.publish_stop(job, stop)?;
            self.succeed(job, FINISH_STOP)
        } else if job.tokens.len() >= job.token_limit {
            self.succeed(job, FINISH_LENGTH)
        } else {
            Ok(())
        }
    }

    fn step_tokens(&mut self, job: &mut Job) {
        self.consecutive_prefills = 0;
        if self.stopped(job) {
            return;
        }
        job.request.set_phase(Phase::Decoding);
        if let Err(failure) = self.try_step_tokens(job) {
            self.stop_or_fail(job, failure);
        }
    }

    fn try_step_tokens(&mut self, job: &mut Job) -> Result<(), Failure> {
        if !self.first_snapshot(job)? {
            return Ok(());
        }
        let start = Instant::now();
        let mut rows = [Row::new(&job.request, max_tokens(job))];
        self.shared.common.host.decode(STEP_TOKENS, &mut rows, 1)?;
        self.publish_step(job, &rows[0], start)
    }

    /// One decode unit for `jobs`.
    pub fn step_batch(&mut self, jobs: &mut [Box<Job>]) {
        let options = &self.shared.common.options;
        let widest = options.batched_multi_token_decode_max_width;
        let several = options.batched_multi_token_decode
            && (widest == 0 || self.shared.plan(jobs.len()).width <= widest);
        match jobs {
            [job] if several => self.step_tokens(job),
            [job] => self.step_alone(job),
            _ => self.step_together(jobs, several),
        }
    }

    /// Readies each request for a common step.
    fn prepare(&mut self, jobs: &mut [Box<Job>], several: bool) -> Vec<Ready> {
        let mut ready = Vec::with_capacity(jobs.len());
        for (at, job) in jobs.iter_mut().enumerate() {
            let start = if several {
                if self.stopped(job) {
                    continue;
                }
                job.request.set_phase(Phase::Decoding);
                self.first_snapshot(job).map(|ready| ready.then(Instant::now))
            } else {
                self.prepare_token(job)
            };
            match start {
                Ok(Some(start)) => ready.push(Ready { at, start }),
                Ok(None) => {}
                Err(failure) => self.fail(job, failure),
            }
        }
        ready
    }

    fn step_together(&mut self, jobs: &mut [Box<Job>], several: bool) {
        self.consecutive_prefills = 0;
        let ready = self.prepare(jobs, several);
        if ready.is_empty() {
            return;
        }
        if self.shared.device_lost() {
            self.lose(jobs, &ready);
            return;
        }
        let plan = self.shared.plan(ready.len());
        if ready.len() == 1 || !plan.batched {
            for &Ready { at, start } in &ready {
                let job = &mut jobs[at];
                if several {
                    self.step_tokens(job);
                } else if (ready.len() == 1 || !self.stopped(job))
                    && let Err(failure) = self.advance_one(job, start)
                {
                    self.fail(job, failure);
                }
            }
            return;
        }
        let mut rows: Vec<Row> = ready
            .iter()
            .map(|&Ready { at, .. }| {
                let job = &jobs[at];
                Row::new(&job.request, if several { max_tokens(job) } else { 1 })
            })
            .collect();
        let step = if several { STEP_TOKENS } else { STEP_ADVANCE };
        if let Err(failure) = self.shared.common.host.decode(step, &mut rows, plan.width) {
            for &Ready { at, .. } in &ready {
                self.stop_or_fail(&mut jobs[at], failure);
            }
            return;
        }
        // Classify every failed row before committing a successful peer: its
        // snapshot or commit may also touch the context that just failed.
        for (row, &Ready { at, .. }) in rows.iter().zip(&ready) {
            if row.step().failed {
                self.classify(&jobs[at], Failure::Host);
            }
            if self.shared.device_lost() {
                self.lose(jobs, &ready);
                return;
            }
        }
        for (row, &Ready { at, start }) in rows.iter().zip(&ready) {
            let job = &mut jobs[at];
            if row.step().failed {
                if !self.stopped(job) {
                    self.fail_classified(job);
                }
                continue;
            }
            if several && self.stopped(job) {
                continue;
            }
            let numbers = &mut job.numbers;
            let (width, batched) =
                if several { (row.step().width, row.step().batched) } else { (plan.width, true) };
            if !several || width >= numbers.physical_execution_width {
                numbers.physical_execution_width = numbers.physical_execution_width.max(width);
                numbers.batched_width = if batched { width } else { 0 };
            }
            let finished = if several {
                self.publish_step(job, row, start)
            } else {
                self.finish_step(job, start)
            };
            if let Err(failure) = finished {
                self.fail(job, failure);
            }
        }
    }

    fn lose(&mut self, jobs: &mut [Box<Job>], ready: &[Ready]) {
        for &Ready { at, .. } in ready {
            self.fail(&mut jobs[at], Failure::Reason(REASON_DEVICE_LOST));
        }
    }
}
