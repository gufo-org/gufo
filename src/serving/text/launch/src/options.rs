//! The options of `gufo serve llm` and the checks that need nothing else.

use crate::tp::TpOptions;

/// Deep snapshot captures and device probes after a failure legitimately hold
/// progress for tens of seconds.
const MIN_STALL_TIMEOUT_MS: u64 = 60_000;
/// The longest `std::chrono::milliseconds`.
const MAX_MILLISECONDS: u64 = i64::MAX.unsigned_abs();

/// The command line of a server, as far as the launch decides on it.
#[derive(Clone, Default)]
pub struct Options<'a> {
    pub model: &'a [u8],
    pub served_names: Vec<&'a [u8]>,
    pub host: &'a [u8],
    pub port: i32,
    pub session_count: usize,
    pub limits: Limits,
    pub cache_events: bool,
    pub log_progress: bool,
    pub trace_path: &'a [u8],
    pub reasoning_mode: &'a [u8],
    pub reasoning_effort: &'a [u8],
    pub preserve_thinking: &'a [u8],
    pub reasoning_budget: i64,
    pub speculative_backend: &'a [u8],
    pub dflash_model_path: &'a [u8],
    pub dspark_model_path: &'a [u8],
    pub mtp_model_path: &'a [u8],
    pub prefill_chunk_given: bool,
    pub draft_tokens_given: bool,
    pub min_draft_tokens_given: bool,
    pub draft_policy_given: bool,
    pub lora_given: bool,
    pub tp: TpOptions<'a>,
}

#[derive(Clone, Default)]
pub struct Limits {
    pub max_tokens: i64,
    pub max_pending_requests: usize,
    pub max_pending_requests_per_client: usize,
    pub request_timeout_ms: u64,
    pub stall_timeout_ms: u64,
    pub max_output_bytes: usize,
    pub max_buffered_output_bytes: usize,
    pub max_buffered_output_bytes_total: usize,
    /// The disk cache's capacity, when it has a directory.
    pub cache_disk_bytes: Option<usize>,
}

impl Limits {
    pub fn valid(&self) -> bool {
        (self.max_tokens == -1 || (1..=i64::from(u32::MAX)).contains(&self.max_tokens))
            && self.max_pending_requests_per_client <= self.max_pending_requests
            && self.max_output_bytes != 0
            && self.max_buffered_output_bytes != 0
            && self.max_buffered_output_bytes_total != 0
            && self.cache_disk_bytes != Some(0)
            && self.request_timeout_ms <= MAX_MILLISECONDS
            && (self.stall_timeout_ms == 0
                || (MIN_STALL_TIMEOUT_MS..=MAX_MILLISECONDS).contains(&self.stall_timeout_ms))
    }
}

/// How requests reason that do not say it themselves; `None` leaves it to the
/// model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Reasoning {
    pub enabled: Option<bool>,
    pub effort: Option<Effort>,
    pub preserve_thinking: Option<bool>,
    pub budget: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl Effort {
    fn parse(text: &[u8]) -> Option<Self> {
        Some(match text {
            b"minimal" => Self::Minimal,
            b"low" => Self::Low,
            b"medium" => Self::Medium,
            b"high" => Self::High,
            b"xhigh" => Self::XHigh,
            b"max" => Self::Max,
            _ => return None,
        })
    }
}

fn on_off_auto(text: &[u8]) -> Option<Option<bool>> {
    match text {
        b"on" => Some(Some(true)),
        b"off" => Some(Some(false)),
        b"auto" => Some(None),
        _ => None,
    }
}

/// The reasoning defaults, or the usage error.
pub fn reasoning(options: &Options<'_>) -> Result<Reasoning, &'static str> {
    let mut enabled =
        on_off_auto(options.reasoning_mode).ok_or("--think must be on, off, or auto")?;
    let mut effort = None;
    if options.reasoning_effort != b"auto" {
        effort =
            Some(Effort::parse(options.reasoning_effort).ok_or(
                "--reasoning-effort must be auto, minimal, low, medium, high, xhigh, or max",
            )?);
        if enabled == Some(false) {
            return Err("--reasoning-effort cannot be set while --think is off");
        }
        enabled = Some(true);
    }
    let preserve_thinking = on_off_auto(options.preserve_thinking)
        .ok_or("--preserve-thinking must be on, off, or auto")?;
    if options.reasoning_budget < -1 {
        return Err("--reasoning-budget must be -1 or nonnegative");
    }
    let budget = (options.reasoning_budget >= 0).then_some(options.reasoning_budget);
    Ok(Reasoning { enabled, effort, preserve_thinking, budget })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Drafter {
    None,
    DFlash,
    DSpark,
    Mtp,
}

/// What the runner drafts with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Draft<'a> {
    pub drafter: Drafter,
    /// `--speculative off`, which also stops a drafter of the model's own.
    pub off: bool,
    pub model_path: &'a [u8],
}

/// The draft options, or `None` for a backend there is none of. A missing
/// draft model is the runner's to reject: a checkpoint may carry its own.
pub fn draft<'a>(options: &Options<'a>) -> Option<Draft<'a>> {
    let (drafter, model_path) = match options.speculative_backend {
        // Without a drafter the runner still learns the DFlash2 model.
        b"" | b"off" => (Drafter::None, options.dflash_model_path),
        b"dflash2" => (Drafter::DFlash, options.dflash_model_path),
        b"dspark" => (Drafter::DSpark, options.dspark_model_path),
        b"mtp" => (Drafter::Mtp, options.mtp_model_path),
        _ => return None,
    };
    Some(Draft { drafter, off: options.speculative_backend == b"off", model_path })
}
