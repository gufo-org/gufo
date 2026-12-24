//! OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages response
//! and SSE encoding.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod anthropic;
pub mod chat;
mod format;
pub mod metrics;
pub mod responses;

use chat::FinishReason;
pub use format::NoMemory;
pub use gufo_ffi::Text as GufoChatBytes;
pub use metrics::Metrics;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoChatFinishReason {
    Stop = 0,
    Length = 1,
    StopSequence = 2,
}

impl From<GufoChatFinishReason> for FinishReason {
    fn from(value: GufoChatFinishReason) -> Self {
        match value {
            GufoChatFinishReason::Stop => Self::Stop,
            GufoChatFinishReason::Length => Self::Length,
            GufoChatFinishReason::StopSequence => Self::StopSequence,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoChatMetrics {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub reasoning_tokens: usize,
    pub draft_tokens: usize,
    pub draft_accepted_tokens: usize,
    pub draft_rounds: usize,
    pub prompt_tokens_per_second: f64,
    pub decode_ms: f64,
    pub cache_hit: bool,
    pub cache_miss_reason: GufoChatBytes,
    pub cache_common_prefix_tokens: usize,
    pub cache_checkpoint_tokens: usize,
    pub cache_restore_bytes: usize,
    pub cache_snapshot_bytes: usize,
    pub cache_disk_queued_bytes: usize,
    pub cache_restore_ms: f64,
    pub cache_snapshot_ms: f64,
    pub cache_disk_enqueue_ms: f64,
    pub cache_disk_hit: bool,
    pub prefill_tokens: usize,
    pub prefill_chunks: usize,
    pub active_decode_prefill_chunks: usize,
    pub max_prefill_chunk_tokens: usize,
    pub max_prefill_layer_groups: usize,
    pub prefill_yield_rounds: usize,
    pub queue_depth_at_submit: usize,
    pub client_queue_depth_at_submit: usize,
    pub resident_requests_at_admission: usize,
    pub requested_logical_concurrency: usize,
    pub physical_execution_width: usize,
    pub queue_ms: f64,
    pub shared_prefix_wait_ms: f64,
    pub prefill_ms: f64,
    pub ttft_ms: f64,
    pub mean_inter_token_ms: f64,
    pub max_inter_token_ms: f64,
    pub execution_plan: GufoChatBytes,
    pub component_cache_json: GufoChatBytes,
    pub timings_json: GufoChatBytes,
}

/// # Safety
/// `raw` must point to a valid `GufoChatMetrics` with readable byte slices.
#[allow(unsafe_code)]
pub unsafe fn read_metrics(raw: *const GufoChatMetrics) -> Option<Metrics> {
    // SAFETY: caller guarantees `raw` is readable or null.
    let m = unsafe { raw.as_ref() }?;
    // SAFETY: caller guarantees readable byte slices.
    let cache_miss_reason = unsafe { m.cache_miss_reason.str_lossy() }?.into_owned();
    // SAFETY: caller guarantees readable byte slices.
    let execution_plan = unsafe { m.execution_plan.str_lossy() }?.into_owned();
    // SAFETY: caller guarantees readable byte slices.
    let component_cache_json = unsafe { m.component_cache_json.str_lossy() }?.into_owned();
    // SAFETY: caller guarantees readable byte slices.
    let timings_json = unsafe { m.timings_json.str_lossy() }?.into_owned();
    Some(Metrics {
        prompt_tokens: m.prompt_tokens,
        completion_tokens: m.completion_tokens,
        cached_prompt_tokens: m.cached_prompt_tokens,
        reasoning_tokens: m.reasoning_tokens,
        draft_tokens: m.draft_tokens,
        draft_accepted_tokens: m.draft_accepted_tokens,
        draft_rounds: m.draft_rounds,
        prompt_tokens_per_second: m.prompt_tokens_per_second,
        decode_ms: m.decode_ms,
        cache_hit: m.cache_hit,
        cache_miss_reason,
        cache_common_prefix_tokens: m.cache_common_prefix_tokens,
        cache_checkpoint_tokens: m.cache_checkpoint_tokens,
        cache_restore_bytes: m.cache_restore_bytes,
        cache_snapshot_bytes: m.cache_snapshot_bytes,
        cache_disk_queued_bytes: m.cache_disk_queued_bytes,
        cache_restore_ms: m.cache_restore_ms,
        cache_snapshot_ms: m.cache_snapshot_ms,
        cache_disk_enqueue_ms: m.cache_disk_enqueue_ms,
        cache_disk_hit: m.cache_disk_hit,
        prefill_tokens: m.prefill_tokens,
        prefill_chunks: m.prefill_chunks,
        active_decode_prefill_chunks: m.active_decode_prefill_chunks,
        max_prefill_chunk_tokens: m.max_prefill_chunk_tokens,
        max_prefill_layer_groups: m.max_prefill_layer_groups,
        prefill_yield_rounds: m.prefill_yield_rounds,
        queue_depth_at_submit: m.queue_depth_at_submit,
        client_queue_depth_at_submit: m.client_queue_depth_at_submit,
        resident_requests_at_admission: m.resident_requests_at_admission,
        requested_logical_concurrency: m.requested_logical_concurrency,
        physical_execution_width: m.physical_execution_width,
        queue_ms: m.queue_ms,
        shared_prefix_wait_ms: m.shared_prefix_wait_ms,
        prefill_ms: m.prefill_ms,
        ttft_ms: m.ttft_ms,
        mean_inter_token_ms: m.mean_inter_token_ms,
        max_inter_token_ms: m.max_inter_token_ms,
        execution_plan,
        component_cache_json,
        timings_json,
    })
}
