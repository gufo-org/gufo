//! `#[repr(C)]` values shared with include/gufo/tp_wire.h.

pub use gufo_ffi::Text as GufoTpText;

/// `sampling::SamplingConfig` without its constraint and reasoning budget,
/// which rank 1 rebuilds from the request.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GufoTpSampling {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub min_keep: u64,
    pub seed: i64,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub repeat_last_n: u64,
    pub presence_penalty: f32,
    /// Zero for none, otherwise the requested count plus one.
    pub logprobs: u32,
}

impl Default for GufoTpSampling {
    /// `sampling::SamplingConfig{}`.
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            min_keep: 0,
            seed: -1,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            logprobs: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GufoTpPosition {
    pub component: u32,
    pub rows: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GufoTpBatchMember {
    pub sequence: u64,
    pub state: u32,
    pub token: i32,
    pub count: u32,
    pub drafts: u32,
    pub rng: u64,
    pub pending: i32,
}

impl Default for GufoTpBatchMember {
    fn default() -> Self {
        Self { sequence: 0, state: 0, token: 0, count: 0, drafts: 0, rng: 0, pending: -1 }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GufoTpLora {
    pub id: u32,
    pub scale: f32,
}

#[repr(C)]
pub struct GufoTpTool {
    pub name: GufoTpText,
    pub description: GufoTpText,
    pub parameters_json: GufoTpText,
    pub definition_json: GufoTpText,
}

/// Flags are 0 or 1.
#[repr(C)]
pub struct GufoTpConstraintSource {
    pub response_format_json: GufoTpText,
    pub tools: *const GufoTpTool,
    pub tool_count: usize,
    pub response_format_responses: u8,
    pub parallel_tool_calls: u8,
    /// `ext::InitialOutputState`, 0 to 3.
    pub initial_output_state: u8,
    pub history_tool_calls: u8,
    pub tool_choice: u8,
}

/// `TpInstruction`.
#[repr(C)]
pub struct GufoTpInstruction {
    pub index: u64,
    pub digest: u64,
    pub rng: u64,
    pub first: u64,
    pub end: u64,
    pub key: u64,
    pub key_first: u64,
    pub positions: *const GufoTpPosition,
    pub position_count: usize,
    pub batch: *const GufoTpBatchMember,
    pub batch_count: usize,
    pub state: u32,
    pub token: i32,
    pub offset: u32,
    pub count: u32,
    pub prompt_size: u32,
    pub pending: i32,
    pub component: u32,
    pub is_private: u32,
    pub batch_drafts: u32,
    pub drafts: u32,
    pub lookahead: u32,
    pub prompt_end: u32,
    pub prefill_plan: u32,
    pub op: u8,
}

/// `TpControlCommand`. Flags are 0 or 1.
#[repr(C)]
pub struct GufoTpCommand {
    pub sequence: u64,
    pub reasoning_budget: u64,
    pub prompt_tokens: *const i32,
    pub prompt_token_count: usize,
    pub lora: *const GufoTpLora,
    pub lora_count: usize,
    pub client_id: GufoTpText,
    pub prompt_context: GufoTpText,
    pub sampling: GufoTpSampling,
    pub constraint_source: GufoTpConstraintSource,
    pub instruction: GufoTpInstruction,
    pub max_tokens: u32,
    pub cache_prefix_tokens: u32,
    pub kind: u8,
    pub cache_prompt: u8,
    pub constrained: u8,
    pub stop_at_eos: u8,
    pub has_constraint_source: u8,
    pub has_reasoning_budget: u8,
    /// The reasoning budget's initial output state
    /// (`ext::InitialOutputState`, 0 to 3); zero without a budget.
    pub reasoning_initial: u8,
}

/// `TpControlResponse`.
#[repr(C)]
pub struct GufoTpResponse {
    pub sequence: u64,
    pub instruction_index: u64,
    pub draft_tokens: u64,
    pub draft_accepted_tokens: u64,
    pub cache_snapshot_bytes: u64,
    pub tokens: *const i32,
    pub token_count: usize,
    pub error: GufoTpText,
    pub cached_prompt_tokens: u32,
    pub kind: u8,
}

/// The settings both ranks must share (`TpControlConfig` without its token).
/// Flags are 0 or 1.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GufoTpConfig {
    /// The disk tier's capacity, 0 without one.
    pub disk_cache_bytes: u64,
    pub rank: u32,
    pub world_size: u32,
    pub max_context: u32,
    pub prefill_chunk_tokens: u32,
    pub max_draft_tokens: u32,
    pub sessions: u32,
    /// A digest of the provider and the model files each rank loaded.
    pub model_identity: [u8; 32],
    pub use_mtp: u8,
    pub vision: u8,
    pub yarn: u8,
    /// The widest decode step the rank's memory fits, 0 for no limit. The
    /// only field that may differ: both ranks then use the narrower one.
    pub decode_rows: u32,
    /// Registered LoRA adapters, and a digest of their files, order, kinds and
    /// initial scales (zero when `lora_count` is zero).
    pub lora_count: u32,
    pub lora_identity: [u8; 32],
}

/// `TpBulkHeader`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GufoTpBulkHeader {
    pub kind: u32,
    pub state: u32,
    pub component: u32,
    pub is_private: u32,
    pub transfer: u64,
    pub first: u64,
    pub end: u64,
    pub bytes: u64,
}

/// One direction's receive queue on an RDMA link: where the sender sends,
/// and how much it may have in flight.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GufoTpLinkInfo {
    pub gid: [u8; 16],
    /// The queue pair number and first packet sequence number (24 bits each).
    pub qp_number: u32,
    pub packet_sequence: u32,
    /// Receive buffers posted at once, and the bytes of each.
    pub slots: u32,
    pub slot_bytes: u32,
    /// The path MTU as `ibv_mtu` (1 = 256 bytes ... 5 = 4096 bytes).
    pub mtu: u32,
    /// This side's send credits: an 8-byte counter, remotely writable under
    /// `credit_key`, where the peer writes how many of its own receive
    /// buffers it has consumed.
    pub credit_address: u64,
    pub credit_key: u32,
}
