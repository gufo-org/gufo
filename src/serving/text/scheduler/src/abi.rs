//! The C types of `include/gufo/text_scheduler.h`.

use std::ffi::c_void;

pub use gufo_ffi::Text as GufoSchedulerBytes;

use crate::request::Watch;

/// The status of a host call that kept an exception in its lane.
pub const FAILED: i32 = -1;
pub const NO: i32 = 0;
pub const YES: i32 = 1;
/// No time limit.
pub const NEVER: i64 = i64::MAX;

pub type GufoSchedulerReason = u32;
pub const REASON_DEADLINE: GufoSchedulerReason = 0;
pub const REASON_OUTPUT_LIMIT: GufoSchedulerReason = 1;
pub const REASON_BACKPRESSURE: GufoSchedulerReason = 2;
pub const REASON_LOGPROBS_BACKPRESSURE: GufoSchedulerReason = 3;
pub const REASON_DEVICE_LOST: GufoSchedulerReason = 4;
pub const REASON_MEMORY_PRESSURE: GufoSchedulerReason = 5;
pub const REASON_PREVIEW_MISMATCH: GufoSchedulerReason = 6;
pub const REASON_INTERNAL: GufoSchedulerReason = 7;

pub type GufoSchedulerRefusalKind = u32;
pub const REFUSED_INTERNAL: GufoSchedulerRefusalKind = 0;
pub const REFUSED_STOPPING: GufoSchedulerRefusalKind = 1;
pub const REFUSED_DEVICE_LOST: GufoSchedulerRefusalKind = 2;
pub const REFUSED_QUEUE_FULL: GufoSchedulerRefusalKind = 3;
pub const REFUSED_CLIENT_QUEUE_FULL: GufoSchedulerRefusalKind = 4;
pub const REFUSED_HOST_MEMORY: GufoSchedulerRefusalKind = 5;
pub const REFUSED_PROMPT_MEMORY: GufoSchedulerRefusalKind = 6;

pub type GufoSchedulerFinishReason = u32;
pub const FINISH_STOP: GufoSchedulerFinishReason = 0;
pub const FINISH_STOP_SEQUENCE: GufoSchedulerFinishReason = 1;
pub const FINISH_LENGTH: GufoSchedulerFinishReason = 2;
pub const FINISH_CANCELLED: GufoSchedulerFinishReason = 3;

pub type GufoSchedulerDecision = u32;
pub const DECIDE_NEXT: GufoSchedulerDecision = 0;
pub const DECIDE_BETWEEN_GROUPS: GufoSchedulerDecision = 1;
pub const DECIDE_PROMPT: GufoSchedulerDecision = 2;

pub type GufoSchedulerStep = u32;
pub const STEP_PREVIEW: GufoSchedulerStep = 0;
pub const STEP_SELECT: GufoSchedulerStep = 1;
pub const STEP_ADVANCE: GufoSchedulerStep = 2;
pub const STEP_TOKENS: GufoSchedulerStep = 3;

pub type GufoSchedulerFinish = u32;
pub const COMMIT: GufoSchedulerFinish = 0;
pub const COMMIT_COMPLETED: GufoSchedulerFinish = 1;
pub const CANCEL: GufoSchedulerFinish = 2;
pub const INVALIDATE: GufoSchedulerFinish = 3;

pub type GufoSchedulerEventKind = u32;
pub const EVENT_INTERNAL: GufoSchedulerEventKind = 0;
pub const EVENT_START: GufoSchedulerEventKind = 1;
pub const EVENT_PROGRESS: GufoSchedulerEventKind = 2;
pub const EVENT_PIECE: GufoSchedulerEventKind = 3;
pub const EVENT_END: GufoSchedulerEventKind = 4;

pub type GufoSchedulerRoundFn = unsafe extern "C" fn(*mut c_void) -> bool;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoSchedulerNumbers {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub cache_restore_bytes: usize,
    pub cache_snapshot_bytes: usize,
    pub cache_disk_queued_bytes: usize,
    pub cache_common_prefix_tokens: usize,
    pub cache_checkpoint_tokens: usize,
    pub completion_tokens: usize,
    pub draft_rounds: usize,
    pub draft_tokens: usize,
    pub draft_accepted_tokens: usize,
    pub lookup_tokens: usize,
    pub lookup_accepted_tokens: usize,
    pub ngram_rows: usize,
    pub ngram_dedup_rows: usize,
    pub ngram_cache_hits: usize,
    pub ngram_disk_reads: usize,
    pub prefill_tokens: usize,
    pub prefill_chunks: usize,
    pub active_decode_prefill_chunks: usize,
    pub max_prefill_chunk_tokens: usize,
    pub max_consecutive_active_prefill_chunks: usize,
    pub max_prefill_layer_groups: usize,
    pub prefill_yield_rounds: usize,
    pub queue_depth_at_submit: usize,
    pub client_queue_depth_at_submit: usize,
    pub resident_requests_at_admission: usize,
    pub physical_execution_width: usize,
    pub batched_width: usize,
    pub max_buffered_output_bytes: usize,
    pub queue_ms: f64,
    pub shared_prefix_wait_ms: f64,
    pub cache_restore_ms: f64,
    pub cache_snapshot_ms: f64,
    pub cache_disk_enqueue_ms: f64,
    pub ttft_ms: f64,
    pub mean_inter_token_ms: f64,
    pub max_inter_token_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub finish_reason: u32,
    pub stop_token: u32,
    pub has_stop_token: bool,
    pub prefill_unsplit: bool,
    pub cache_hit: bool,
    pub cache_disk_hit: bool,
    pub cancelled: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoSchedulerPublication {
    pub checkpoint_id: u64,
    pub available_tokens: usize,
    pub pending_tokens: usize,
    pub limit_ms: f64,
    pub worthwhile: bool,
    pub capped: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerRound {
    pub run: Option<GufoSchedulerRoundFn>,
    pub context: *mut c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerAdmit {
    pub watch: *mut Watch,
    pub waited_checkpoint: u64,
    pub beside_after_us: i64,
    pub round: GufoSchedulerRound,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoSchedulerAdmission {
    pub prompt_tokens: usize,
    pub position: usize,
    pub cached_prompt_tokens: usize,
    pub common_prefix_tokens: usize,
    pub checkpoint_tokens: usize,
    pub restore_bytes: usize,
    pub restore_ms: f64,
    pub prefill_complete: bool,
    pub cache_hit: bool,
    pub disk_hit: bool,
    pub constrained: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoSchedulerPrefill {
    pub consumed_tokens: usize,
    pub position: usize,
    pub decode_ready: bool,
    pub prefill_complete: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerPrompt {
    pub remaining_tokens: usize,
    pub position: usize,
    pub waited_tokens: usize,
    pub arrival: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerDecoder {
    pub due: bool,
    pub started: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerQueues {
    pub prefilling: *const GufoSchedulerPrompt,
    pub prefilling_count: usize,
    pub decoding: *const GufoSchedulerDecoder,
    pub decoding_count: usize,
    pub capturing: bool,
    pub forming_batch: bool,
    pub after_decode: bool,
    pub admission_open: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoSchedulerWork {
    pub decode: bool,
    pub candidates: usize,
    pub due_only: bool,
    pub request: usize,
    pub beside_decoders: bool,
    pub peer_waiting: bool,
    pub whole_prompt: bool,
    pub max_tokens: usize,
    pub layer_groups: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerToken {
    pub piece: GufoSchedulerBytes,
    pub logprobs: *const c_void,
    pub token: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerRow {
    pub lane: *mut c_void,
    pub max_tokens: usize,
    pub tokens: *const GufoSchedulerToken,
    pub token_count: usize,
    pub draft_rounds: usize,
    pub draft_tokens: usize,
    pub draft_accepted_tokens: usize,
    pub lookup_tokens: usize,
    pub lookup_accepted_tokens: usize,
    pub width: usize,
    pub stop_logprobs: *const c_void,
    pub stop_token: u32,
    pub stop: bool,
    pub has_stop_token: bool,
    pub batched: bool,
    pub failed: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerHost {
    pub context: *mut c_void,
    pub release: unsafe extern "C" fn(lane: *mut c_void),
    pub cancelled: unsafe extern "C" fn(lane: *mut c_void, watching: bool) -> i32,
    pub fail: unsafe extern "C" fn(lane: *mut c_void, reason: u32),
    pub device_usable: unsafe extern "C" fn(
        context: *mut c_void,
        lane: *mut c_void,
        reason: *mut GufoSchedulerBytes,
    ) -> bool,
    pub align_prompt: unsafe extern "C" fn(
        context: *mut c_void,
        lane: *mut c_void,
        prompt_tokens: *mut usize,
        max_prompt_tokens: *mut usize,
    ) -> i32,
    pub shared_tokens:
        unsafe extern "C" fn(lane: *mut c_void, resident: *mut c_void, tokens: *mut usize) -> i32,
    pub cached_tokens:
        unsafe extern "C" fn(context: *mut c_void, lane: *mut c_void, tokens: *mut usize) -> i32,
    pub share_checkpoint:
        unsafe extern "C" fn(lane: *mut c_void, tokens: usize, position: *mut usize) -> i32,
    pub pending_publication: unsafe extern "C" fn(
        context: *mut c_void,
        lane: *mut c_void,
        checkpoint_id: u64,
        publication: *mut GufoSchedulerPublication,
    ) -> i32,
    pub warm_disk:
        unsafe extern "C" fn(context: *mut c_void, lane: *mut c_void, beside_after_us: i64) -> i32,
    pub disk_warm: unsafe extern "C" fn(lane: *mut c_void) -> bool,
    pub reserve_state:
        unsafe extern "C" fn(context: *mut c_void, lane: *mut c_void, token_limit: usize) -> i32,
    pub extend_state: unsafe extern "C" fn(
        context: *mut c_void,
        lane: *mut c_void,
        generated: usize,
        token_limit: usize,
    ) -> i32,
    pub state_bytes: unsafe extern "C" fn(context: *mut c_void) -> u64,
    pub admit: unsafe extern "C" fn(
        context: *mut c_void,
        lane: *mut c_void,
        admit: *const GufoSchedulerAdmit,
        admission: *mut GufoSchedulerAdmission,
    ) -> i32,
    pub prepare_batch: unsafe extern "C" fn(lane: *mut c_void) -> i32,
    pub prefill: unsafe extern "C" fn(
        lane: *mut c_void,
        max_tokens: usize,
        layer_groups: usize,
        round: GufoSchedulerRound,
        prefill: *mut GufoSchedulerPrefill,
    ) -> i32,
    pub observe_prefill: unsafe extern "C" fn(
        context: *mut c_void,
        tokens: usize,
        depth: usize,
        milliseconds: f64,
        alone: bool,
    ),
    pub decide: unsafe extern "C" fn(
        context: *mut c_void,
        decision: u32,
        queues: *const GufoSchedulerQueues,
        work: *mut GufoSchedulerWork,
    ),
    pub decode: unsafe extern "C" fn(
        context: *mut c_void,
        step: u32,
        rows: *mut GufoSchedulerRow,
        count: usize,
        width: usize,
    ) -> i32,
    pub keep_logprobs: unsafe extern "C" fn(
        context: *mut c_void,
        lane: *mut c_void,
        logprobs: *const c_void,
        kept: *mut *const c_void,
        bytes: *mut usize,
    ) -> i32,
    pub snapshot: unsafe extern "C" fn(lane: *mut c_void, start: bool) -> i32,
    pub held_text: unsafe extern "C" fn(lane: *mut c_void, text: *mut GufoSchedulerBytes) -> i32,
    pub decode_text: unsafe extern "C" fn(
        context: *mut c_void,
        lane: *mut c_void,
        tokens: *const u32,
        count: usize,
        text: *mut GufoSchedulerBytes,
    ) -> i32,
    pub finish: unsafe extern "C" fn(
        lane: *mut c_void,
        finish: u32,
        numbers: *mut GufoSchedulerNumbers,
    ) -> i32,
    pub record: unsafe extern "C" fn(
        context: *mut c_void,
        lane: *mut c_void,
        numbers: *const GufoSchedulerNumbers,
        seconds: f64,
    ),
    pub same_adapters: unsafe extern "C" fn(lane: *mut c_void, other: *mut c_void) -> bool,
    pub same_decode_group: unsafe extern "C" fn(lane: *mut c_void, other: *mut c_void) -> bool,
    pub idle: unsafe extern "C" fn(context: *mut c_void),
    pub poll_device_lost: unsafe extern "C" fn(context: *mut c_void) -> bool,
    pub prompt_bytes_available:
        unsafe extern "C" fn(context: *mut c_void, bytes: *mut usize) -> bool,
    pub log_enabled: unsafe extern "C" fn(level: u32) -> bool,
    pub log: unsafe extern "C" fn(
        level: u32,
        component: GufoSchedulerBytes,
        message: GufoSchedulerBytes,
    ),
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerMetrics {
    pub device_lost: *const c_void,
    pub prompt_tokens: *const c_void,
    pub generated_tokens: *const c_void,
    pub draft_rounds: *const c_void,
    pub draft_tokens: *const c_void,
    pub draft_accepted_tokens: *const c_void,
    pub lookup_tokens: *const c_void,
    pub lookup_accepted_tokens: *const c_void,
    pub requests_processing: *const c_void,
    pub requests_deferred: *const c_void,
    pub queue_seconds: *const c_void,
    pub first_token_seconds: *const c_void,
    pub inter_token_seconds: *const c_void,
    pub logical_prompt_tokens: *const c_void,
    pub prefix_cache_queries: *const c_void,
    pub prefix_cache_hits: *const c_void,
    pub request_preemptions: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerSlotMetrics {
    pub prompt_tokens: *const c_void,
    pub prefill_seconds: *const c_void,
    pub generated_tokens: *const c_void,
    pub decode_seconds: *const c_void,
    pub draft_tokens: *const c_void,
    pub draft_accepted_tokens: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerPlan {
    pub width: usize,
    pub batched: bool,
}

#[cfg(test)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerProfile {
    pub unit_tokens: usize,
    pub pass_tokens: usize,
    pub max_layer_groups: usize,
    pub max_yield_decode_width: usize,
    pub shared_pass_tokens: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerOptions {
    pub host: *const GufoSchedulerHost,
    pub metrics: *const GufoSchedulerMetrics,
    pub slots: *const GufoSchedulerSlotMetrics,
    pub plans: *const GufoSchedulerPlan,
    pub capacity: usize,
    pub max_pending_requests: usize,
    pub max_pending_requests_per_client: usize,
    pub max_output_bytes_per_request: usize,
    pub max_buffered_output_bytes_per_request: usize,
    pub max_buffered_output_bytes_total: usize,
    pub device_probe_interval_ms: u64,
    pub idle_interval_ms: u64,
    pub stall_timeout_ms: u64,
    pub restore_beside_decoders_after_us: u64,
    pub restore_beside_rounds: f64,
    pub batched_multi_token_decode_max_width: usize,
    pub shared_prefix_min_tokens: usize,
    pub log_progress: bool,
    pub shared_state: bool,
    pub restores_beside_decode: bool,
    pub incremental_prefill: bool,
    pub skip_final_advance: bool,
    pub incremental_text_is_exact: bool,
    pub multi_token_decode: bool,
    pub constrained_multi_token_decode: bool,
    pub batched_multi_token_decode: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerSubmit {
    pub lane: *mut c_void,
    pub id: u64,
    pub client_id: GufoSchedulerBytes,
    pub stop_sequences: *const GufoSchedulerBytes,
    pub stop_sequence_count: usize,
    pub prompt_tokens: usize,
    pub token_limit: usize,
    pub prompt_state_bytes: usize,
    pub prompt_budget_bytes: usize,
    pub host_shortfall_bytes: usize,
    pub age_ns: i64,
    pub deadline_ns: i64,
    pub stream_start_ns: i64,
    pub host_short: bool,
    pub cache_prompt: bool,
    pub cache_capture: bool,
    pub align_prompt: bool,
    pub adapted: bool,
    pub external_cancellation: bool,
    pub publish_pieces: bool,
    pub publish_progress: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoSchedulerRefusal {
    pub kind: u32,
    pub remaining_bytes: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSchedulerEvent {
    pub kind: u32,
    pub total: usize,
    pub cached: usize,
    pub processed: usize,
    pub time_ms: i64,
    pub text: GufoSchedulerBytes,
    pub logprobs: *const c_void,
    pub failed: bool,
    pub numbers: GufoSchedulerNumbers,
    pub tokens: *const u32,
    pub token_count: usize,
    pub piece_ends: *const usize,
    pub piece_end_count: usize,
    pub stop_sequence: GufoSchedulerBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoSchedulerSession {
    pub request_id: u64,
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub processed_prompt_tokens: usize,
    pub generated_tokens: usize,
    pub remaining_tokens: usize,
    pub draft_rounds: usize,
    pub draft_tokens: usize,
    pub draft_accepted_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub processing: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoSchedulerStats {
    pub buffered_output_bytes: usize,
    pub max_buffered_output_bytes: usize,
    pub prompt_reserved_bytes: usize,
    pub state_waits: u64,
    pub state_pauses: u64,
    pub state_preemptions: u64,
    pub device_lost: bool,
}
impl GufoSchedulerEvent {
    /// An internal error, and what the fields of the other events start from.
    pub fn empty() -> Self {
        Self {
            kind: EVENT_INTERNAL,
            total: 0,
            cached: 0,
            processed: 0,
            time_ms: 0,
            text: GufoSchedulerBytes::EMPTY,
            logprobs: std::ptr::null(),
            failed: false,
            numbers: GufoSchedulerNumbers::default(),
            tokens: std::ptr::null(),
            token_count: 0,
            piece_ends: std::ptr::null(),
            piece_end_count: 0,
            stop_sequence: GufoSchedulerBytes::EMPTY,
        }
    }
}
