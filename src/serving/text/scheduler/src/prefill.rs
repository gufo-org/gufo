//! One prompt pass.

use crate::host::Failure;
use crate::policy::PrefillWork;
use crate::request::{Job, Phase};
use crate::sync::elapsed_ms;
use crate::worker::Worker;
use std::sync::atomic::Ordering;
use std::time::Instant;

impl Worker<'_> {
    /// Runs the pass `work` describes. The request is in no queue meanwhile;
    /// between layer groups the decoders step.
    pub fn step_prefill(&mut self, job: &mut Job, work: &PrefillWork) {
        if self.core.stopped(job) {
            return;
        }
        match self.prefill(job, work) {
            Ok(phase) => {
                if !self.core.stopped(job) {
                    job.request.set_phase(phase);
                }
            }
            Err(failure) => self.core.stop_or_fail(job, failure),
        }
    }

    fn prefill(&mut self, job: &mut Job, work: &PrefillWork) -> Result<Phase, Failure> {
        let shared = self.core.shared;
        let common = &shared.common;
        job.request.set_phase(Phase::Prefilling);
        if (work.beside_decoders || common.options.capacity > 1)
            && !common.options.incremental_prefill
        {
            job.numbers.prefill_unsplit = true;
        }
        let budget = work.max_tokens.unwrap_or(job.numbers.prompt_tokens);
        let start = Instant::now();
        let rounds_before = self.core.yield_rounds;
        let yield_ms_before = self.core.yield_ms;
        let depth = job.position;
        let mut round = || self.yield_round();
        let step = common.host.prefill(
            job.lane(),
            budget,
            work.layer_groups,
            (work.layer_groups > 1).then_some(&mut round),
        )?;
        job.position = step.position;
        job.prefill_complete = step.prefill_complete;
        // Decode rounds between layer groups count as the decoders' time, not
        // this prompt's.
        let step_ms = elapsed_ms(start) - (self.core.yield_ms - yield_ms_before);
        let rounds = self.core.yield_rounds - rounds_before;
        let numbers = &mut job.numbers;
        numbers.prefill_yield_rounds += rounds;
        if rounds > 0 {
            numbers.max_prefill_layer_groups =
                numbers.max_prefill_layer_groups.max(work.layer_groups);
        }
        let tokens = step.consumed_tokens;
        numbers.prefill_ms += step_ms;
        numbers.prefill_tokens += tokens;
        numbers.prefill_chunks += 1;
        numbers.max_prefill_chunk_tokens = numbers.max_prefill_chunk_tokens.max(tokens);
        let rate = &mut self.core.prefill_rate;
        if !work.beside_decoders && !work.peer_waiting {
            rate.observe(tokens, step_ms);
        }
        // A pass costs the same beside decoders, whose rounds between its
        // groups are not counted in it.
        rate.observe_context(tokens, depth, step_ms);
        job.request.live.prefill_tokens.store(numbers.prefill_tokens, Ordering::Relaxed);
        common.metrics.prompt_tokens.add_u64(tokens as u64);
        if let Some(slot) = &job.slot {
            slot.prompt_tokens.add_u64(tokens as u64);
        }
        job.record_time();
        self.core.prefilled_tokens += tokens;
        shared.log_prefill_progress(job, tokens, step_ms);
        job.publish_progress();
        if work.beside_decoders {
            self.core.consecutive_prefills += 1;
            let numbers = &mut job.numbers;
            numbers.active_decode_prefill_chunks += 1;
            numbers.max_consecutive_active_prefill_chunks =
                numbers.max_consecutive_active_prefill_chunks.max(self.core.consecutive_prefills);
        } else {
            self.core.consecutive_prefills = 0;
        }
        Ok(if step.decode_ready { Phase::DecodeReady } else { Phase::Prefilling })
    }
}
