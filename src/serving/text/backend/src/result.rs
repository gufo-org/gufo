//! What a request ends with, and how replies, `usage`, `timings` and the log
//! show its numbers.

use gufo_chat_response::{GufoChatFinishReason, Metrics};
use gufo_json::{Number, Numbers, Value};
use gufo_text_scheduler::{FINISH_LENGTH, FINISH_STOP_SEQUENCE, GufoSchedulerNumbers};
use std::fmt::Write as _;

/// A token a position considered, and its log probability.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Logprob {
    pub token: Vec<u8>,
    pub logprob: f64,
    pub id: u32,
}

/// What the component cache did for a request; `json` is all it reports.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ComponentCache {
    pub reuse: String,
    pub captures: u64,
    pub captured_bytes: u64,
    pub ledger_bytes: u64,
    pub json: String,
}

/// An ended request.
#[derive(Debug, Clone)]
pub struct Generated {
    pub text: Vec<u8>,
    /// Of each token, the chosen one first.
    pub logprobs: Vec<Vec<Logprob>>,
    pub tokens: Vec<u32>,
    pub piece_ends: Vec<usize>,
    pub stop_sequence: Vec<u8>,
    pub numbers: GufoSchedulerNumbers,
    pub reasoning_tokens: usize,
    /// The sessions the model was asked to run at once.
    pub capacity: usize,
    pub execution_plan: String,
    pub client_id: String,
    pub cache_miss_reason: String,
    pub incremental_prefill: bool,
    pub component_cache: Option<ComponentCache>,
    /// `/metrics` counts it already.
    pub recorded: bool,
}

impl Default for Generated {
    fn default() -> Self {
        let numbers = GufoSchedulerNumbers {
            max_prefill_layer_groups: 1,
            physical_execution_width: 1,
            ..GufoSchedulerNumbers::default()
        };
        Self {
            text: Vec::new(),
            logprobs: Vec::new(),
            tokens: Vec::new(),
            piece_ends: Vec::new(),
            stop_sequence: Vec::new(),
            numbers,
            reasoning_tokens: 0,
            capacity: 1,
            execution_plan: Self::plan(&numbers, 1),
            client_id: "anonymous".to_owned(),
            cache_miss_reason: String::new(),
            incremental_prefill: false,
            component_cache: None,
            recorded: false,
        }
    }
}

impl Generated {
    /// How the request's decode steps ran on a model of `capacity` sessions.
    pub fn plan(numbers: &GufoSchedulerNumbers, capacity: usize) -> String {
        match (numbers.batched_width, capacity) {
            (0, 1) => "serial-c1".to_owned(),
            (0, _) => "serial-fallback".to_owned(),
            (width, _) => format!("batched-w{width}"),
        }
    }

    pub fn cancelled(&self) -> bool {
        self.numbers.cancelled
    }

    pub fn finish(&self) -> GufoChatFinishReason {
        match self.numbers.finish_reason {
            FINISH_LENGTH => GufoChatFinishReason::Length,
            FINISH_STOP_SEQUENCE => GufoChatFinishReason::StopSequence,
            _ => GufoChatFinishReason::Stop,
        }
    }

    pub fn prefill_tokens_per_second(&self) -> f64 {
        per_second(self.numbers.prefill_tokens, self.numbers.prefill_ms)
    }

    /// `timings`: prefill counts the work done, `usage` the whole prompt.
    pub fn timings_json(&self) -> String {
        let n = &self.numbers;
        let each = |ms: f64, tokens: usize| if tokens > 0 { ms / tokens as f64 } else { 0.0 };
        let mut json = Members::default();
        json.count("prompt_n", n.prefill_tokens)
            .number("prompt_ms", n.prefill_ms)
            .number("prompt_per_token_ms", each(n.prefill_ms, n.prefill_tokens))
            .number("prompt_per_second", self.prefill_tokens_per_second())
            .count("predicted_n", n.completion_tokens)
            .number("predicted_ms", n.decode_ms)
            .number("predicted_per_token_ms", each(n.decode_ms, n.completion_tokens))
            .number("predicted_per_second", per_second(n.completion_tokens, n.decode_ms))
            .count("cache_n", n.cached_prompt_tokens)
            .number("cache_restore_ms", n.cache_restore_ms)
            .number("cache_snapshot_ms", n.cache_snapshot_ms)
            .number("cache_disk_enqueue_ms", n.cache_disk_enqueue_ms)
            .count("draft_rounds", n.draft_rounds)
            .count("draft_n", n.draft_tokens)
            .count("draft_n_accepted", n.draft_accepted_tokens);
        if let Some(cache) = &self.component_cache {
            json.raw("component_cache", &cache.json);
        }
        if n.lookup_tokens > 0 {
            json.count("lookup_n", n.lookup_tokens)
                .count("lookup_n_accepted", n.lookup_accepted_tokens);
        }
        json.close()
    }

    /// The `usage` of a text completion.
    pub fn usage_json(&self) -> String {
        let n = &self.numbers;
        let mut details = Members::default();
        details.count("cached_tokens", n.cached_prompt_tokens);
        // The last digit depends on the order: `timings` multiplies first.
        let predicted_per_second = if n.decode_ms > 0.0 && n.completion_tokens > 0 {
            n.completion_tokens as f64 / (n.decode_ms / 1000.0)
        } else {
            0.0
        };
        let mut json = Members::default();
        json.count("prompt_tokens", n.prompt_tokens)
            .count("completion_tokens", n.completion_tokens)
            .count("total_tokens", n.prompt_tokens.wrapping_add(n.completion_tokens))
            .raw("prompt_tokens_details", &details.close())
            .count("cached_tokens", n.cached_prompt_tokens)
            .number("prompt_tokens_per_second", self.prefill_tokens_per_second())
            .number("completion_tokens_per_second", predicted_per_second)
            .count("draft_tokens", n.draft_tokens)
            .count("draft_tokens_accepted", n.draft_accepted_tokens);
        json.close()
    }

    /// The request's line in the log.
    pub fn log_details(&self) -> String {
        let mut out = String::new();
        // Writing to a string cannot fail.
        let _ = self.write_log(&mut out);
        out
    }

    fn write_log(&self, out: &mut String) -> std::fmt::Result {
        let n = &self.numbers;
        let finish = match self.finish() {
            _ if n.cancelled => "cancelled",
            GufoChatFinishReason::Length => "length",
            GufoChatFinishReason::StopSequence => "stop_sequence",
            GufoChatFinishReason::Stop => "stop",
        };
        let cache = match (n.cache_disk_hit, n.cache_hit) {
            (true, _) => "disk",
            (false, true) => "memory",
            (false, false) => "miss",
        };
        let decode_tps =
            if n.decode_ms > 0.0 { 1000.0 * n.completion_tokens as f64 / n.decode_ms } else { 0.0 };
        write!(
            out,
            "prompt_tokens={} prefill_tokens={} generated_tokens={} finish={finish} cache={cache} \
             cached_tokens={} cache_restore_ms={:.1} queue_depth={} resident_at_admission={} \
             queue_ms={:.1} shared_prefix_wait_ms={:.1} ttft_ms={:.1} prefill_tps={:.1} \
             decode_tps={decode_tps:.1} batch_width={} plan={} draft_accepted={} \
             draft_proposed={} draft_rounds={}",
            n.prompt_tokens,
            n.prefill_tokens,
            n.completion_tokens,
            n.cached_prompt_tokens,
            n.cache_restore_ms,
            n.queue_depth_at_submit,
            n.resident_requests_at_admission,
            n.queue_ms,
            n.shared_prefix_wait_ms,
            n.ttft_ms,
            self.prefill_tokens_per_second(),
            n.physical_execution_width,
            self.execution_plan,
            n.draft_accepted_tokens,
            n.draft_tokens,
            n.draft_rounds,
        )?;
        if let Some(cache) = &self.component_cache {
            write!(
                out,
                " cache_schema=component-cache-v1 cache_reuse={} cache_captures={} \
                 cache_captured_capacity_bytes={} cache_global_ledger_bytes={}",
                cache.reuse, cache.captures, cache.captured_bytes, cache.ledger_bytes,
            )?;
        }
        if n.draft_tokens > 0 {
            let accepted = 100.0 * n.draft_accepted_tokens as f64 / n.draft_tokens as f64;
            write!(out, " acceptance_pct={accepted:.1}")?;
        }
        if n.lookup_tokens > 0 {
            write!(
                out,
                " lookup_accepted={} lookup_proposed={}",
                n.lookup_accepted_tokens, n.lookup_tokens
            )?;
        }
        if n.ngram_rows > 0 {
            write!(
                out,
                " ngram_rows={} ngram_dedup_rows={} ngram_cache_hits={} ngram_disk_reads={}",
                n.ngram_rows, n.ngram_dedup_rows, n.ngram_cache_hits, n.ngram_disk_reads,
            )?;
        }
        if n.cache_snapshot_bytes > 0 {
            write!(out, " cache_snapshot_bytes={}", n.cache_snapshot_bytes)?;
        }
        if n.cache_disk_queued_bytes > 0 {
            write!(out, " cache_disk_queued_bytes={}", n.cache_disk_queued_bytes)?;
        }
        if !n.cache_hit && !self.cache_miss_reason.is_empty() {
            write!(
                out,
                " cache_miss_reason={} common_prefix_tokens={} nearest_checkpoint_tokens={}",
                self.cache_miss_reason, n.cache_common_prefix_tokens, n.cache_checkpoint_tokens,
            )?;
        }
        Ok(())
    }

    /// The numbers as the chat replies take them.
    pub fn metrics(&self) -> Metrics {
        let n = &self.numbers;
        Metrics {
            prompt_tokens: n.prompt_tokens,
            completion_tokens: n.completion_tokens,
            cached_prompt_tokens: n.cached_prompt_tokens,
            reasoning_tokens: self.reasoning_tokens,
            draft_tokens: n.draft_tokens,
            draft_accepted_tokens: n.draft_accepted_tokens,
            draft_rounds: n.draft_rounds,
            prompt_tokens_per_second: self.prefill_tokens_per_second(),
            decode_ms: n.decode_ms,
            cache_hit: n.cache_hit,
            cache_miss_reason: self.cache_miss_reason.clone(),
            cache_common_prefix_tokens: n.cache_common_prefix_tokens,
            cache_checkpoint_tokens: n.cache_checkpoint_tokens,
            cache_restore_bytes: n.cache_restore_bytes,
            cache_snapshot_bytes: n.cache_snapshot_bytes,
            cache_disk_queued_bytes: n.cache_disk_queued_bytes,
            cache_restore_ms: n.cache_restore_ms,
            cache_snapshot_ms: n.cache_snapshot_ms,
            cache_disk_enqueue_ms: n.cache_disk_enqueue_ms,
            cache_disk_hit: n.cache_disk_hit,
            prefill_tokens: n.prefill_tokens,
            prefill_chunks: n.prefill_chunks,
            active_decode_prefill_chunks: n.active_decode_prefill_chunks,
            max_prefill_chunk_tokens: n.max_prefill_chunk_tokens,
            max_prefill_layer_groups: n.max_prefill_layer_groups,
            prefill_yield_rounds: n.prefill_yield_rounds,
            queue_depth_at_submit: n.queue_depth_at_submit,
            client_queue_depth_at_submit: n.client_queue_depth_at_submit,
            resident_requests_at_admission: n.resident_requests_at_admission,
            requested_logical_concurrency: self.capacity,
            physical_execution_width: n.physical_execution_width,
            queue_ms: n.queue_ms,
            shared_prefix_wait_ms: n.shared_prefix_wait_ms,
            prefill_ms: n.prefill_ms,
            ttft_ms: n.ttft_ms,
            mean_inter_token_ms: n.mean_inter_token_ms,
            max_inter_token_ms: n.max_inter_token_ms,
            execution_plan: self.execution_plan.clone(),
            component_cache_json: self
                .component_cache
                .as_ref()
                .map(|cache| cache.json.clone())
                .unwrap_or_default(),
            timings_json: self.timings_json(),
        }
    }
}

fn per_second(tokens: usize, ms: f64) -> f64 {
    if ms > 0.0 { tokens as f64 * 1000.0 / ms } else { 0.0 }
}

/// A JSON object in the order its members are added. Counts are doubles, as
/// everywhere in JSON, so those above 2^53 lose digits.
#[derive(Default)]
struct Members(String);

impl Members {
    fn raw(&mut self, key: &str, value: &str) -> &mut Self {
        self.0.push(if self.0.is_empty() { '{' } else { ',' });
        self.0.push('"');
        self.0.push_str(key);
        self.0.push_str("\":");
        self.0.push_str(value);
        self
    }

    /// `null` for a number JSON cannot express.
    fn number(&mut self, key: &str, value: f64) -> &mut Self {
        let text = Number::new(value)
            .and_then(|number| gufo_json::dump(&Value::Number(number), Numbers::Canonical).ok());
        self.raw(key, text.as_deref().unwrap_or("null"))
    }

    fn count(&mut self, key: &str, value: usize) -> &mut Self {
        self.number(key, value as f64)
    }

    fn close(mut self) -> String {
        self.0.push('}');
        self.0
    }
}
