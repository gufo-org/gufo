//! The C interface, `include/gufo/text_launch.h`: the options as
//! [`Options`] and the callbacks as a [`TextHost`].

use crate::launch::{Loaded, TextHost, launch};
use crate::options::{Draft, Drafter, Effort, Limits, Options, Reasoning};
use crate::tp::TpOptions;
use gufo_ffi::{guard, guard_or, input};
use gufo_serve_host::{Exit, GufoServeBytes, GufoServeHost, GufoServeWriteFn, HostRef};
use std::ffi::c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoTextDrafter {
    None = 0,
    Dflash = 1,
    Dspark = 2,
    Mtp = 3,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoTextChoice {
    Auto = 0,
    On = 1,
    Off = 2,
}

impl From<Option<bool>> for GufoTextChoice {
    fn from(choice: Option<bool>) -> Self {
        choice.map_or(Self::Auto, |on| if on { Self::On } else { Self::Off })
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoTextEffort {
    Auto = 0,
    Minimal = 1,
    Low = 2,
    Medium = 3,
    High = 4,
    Xhigh = 5,
    Max = 6,
}

impl From<Option<Effort>> for GufoTextEffort {
    fn from(effort: Option<Effort>) -> Self {
        match effort {
            None => Self::Auto,
            Some(Effort::Minimal) => Self::Minimal,
            Some(Effort::Low) => Self::Low,
            Some(Effort::Medium) => Self::Medium,
            Some(Effort::High) => Self::High,
            Some(Effort::XHigh) => Self::Xhigh,
            Some(Effort::Max) => Self::Max,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTextReasoning {
    pub enabled: GufoTextChoice,
    pub effort: GufoTextEffort,
    pub preserve_thinking: GufoTextChoice,
    pub budget: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTextLaunch {
    pub model: GufoServeBytes,
    pub served_names: *const GufoServeBytes,
    pub served_name_count: usize,
    pub host: GufoServeBytes,
    pub port: i32,
    pub session_count: usize,
    pub max_tokens: i64,
    pub max_pending_requests: usize,
    pub max_pending_requests_per_client: usize,
    pub request_timeout_ms: u64,
    pub stall_timeout_ms: u64,
    pub max_output_bytes: usize,
    pub max_buffered_output_bytes: usize,
    pub max_buffered_output_bytes_total: usize,
    pub cache_disk: bool,
    pub cache_disk_bytes: usize,
    pub cache_events: bool,
    pub log_progress: bool,
    pub trace_path: GufoServeBytes,
    pub reasoning_mode: GufoServeBytes,
    pub reasoning_effort: GufoServeBytes,
    pub preserve_thinking: GufoServeBytes,
    pub reasoning_budget: i64,
    pub speculative_backend: GufoServeBytes,
    pub dflash_model_path: GufoServeBytes,
    pub dspark_model_path: GufoServeBytes,
    pub mtp_model_path: GufoServeBytes,
    pub prefill_chunk_given: bool,
    pub draft_tokens_given: bool,
    pub min_draft_tokens_given: bool,
    pub draft_policy_given: bool,
    pub lora_given: bool,
    pub tp_supported: bool,
    pub tp_world_size: u32,
    pub tp_rank: u32,
    pub tp_bind: GufoServeBytes,
    pub tp_peer: GufoServeBytes,
    pub tp_token_file: GufoServeBytes,
    pub tp_transport: GufoServeBytes,
    pub tp_rdma_device: GufoServeBytes,
    pub tp_rdma_port: u32,
    pub tp_gid_index_given: bool,
    pub tp_gid_index: u32,
    pub tp_options_given: bool,
}

impl GufoTextLaunch {
    /// `None` when a range is invalid.
    ///
    /// # Safety
    /// Every range is as `gufo_ffi::input` requires, for `'a`.
    #[allow(unsafe_code)]
    unsafe fn options<'a>(&self) -> Option<Options<'a>> {
        // SAFETY: as the caller guarantees, here and for each range below.
        let get = |range: GufoServeBytes| unsafe { range.get() };
        // SAFETY: as above.
        let names = unsafe { input(self.served_names, self.served_name_count) }?;
        Some(Options {
            model: get(self.model)?,
            served_names: names.iter().map(|name| get(*name)).collect::<Option<_>>()?,
            host: get(self.host)?,
            port: self.port,
            session_count: self.session_count,
            limits: Limits {
                max_tokens: self.max_tokens,
                max_pending_requests: self.max_pending_requests,
                max_pending_requests_per_client: self.max_pending_requests_per_client,
                request_timeout_ms: self.request_timeout_ms,
                stall_timeout_ms: self.stall_timeout_ms,
                max_output_bytes: self.max_output_bytes,
                max_buffered_output_bytes: self.max_buffered_output_bytes,
                max_buffered_output_bytes_total: self.max_buffered_output_bytes_total,
                cache_disk_bytes: self.cache_disk.then_some(self.cache_disk_bytes),
            },
            cache_events: self.cache_events,
            log_progress: self.log_progress,
            trace_path: get(self.trace_path)?,
            reasoning_mode: get(self.reasoning_mode)?,
            reasoning_effort: get(self.reasoning_effort)?,
            preserve_thinking: get(self.preserve_thinking)?,
            reasoning_budget: self.reasoning_budget,
            speculative_backend: get(self.speculative_backend)?,
            dflash_model_path: get(self.dflash_model_path)?,
            dspark_model_path: get(self.dspark_model_path)?,
            mtp_model_path: get(self.mtp_model_path)?,
            prefill_chunk_given: self.prefill_chunk_given,
            draft_tokens_given: self.draft_tokens_given,
            min_draft_tokens_given: self.min_draft_tokens_given,
            draft_policy_given: self.draft_policy_given,
            lora_given: self.lora_given,
            tp: TpOptions {
                supported: self.tp_supported,
                world_size: self.tp_world_size,
                rank: self.tp_rank,
                bind: get(self.tp_bind)?,
                peer: get(self.tp_peer)?,
                token_file: get(self.tp_token_file)?,
                transport: get(self.tp_transport)?,
                rdma_device: get(self.tp_rdma_device)?,
                rdma_port: self.tp_rdma_port,
                gid_index: self.tp_gid_index_given.then_some(self.tp_gid_index),
                any_given: self.tp_options_given,
            },
        })
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoTextLoaded {
    pub context_tokens: u32,
    pub uses_hip: bool,
}

type TellFn = unsafe extern "C" fn(context: *mut c_void);
type AskFn = unsafe extern "C" fn(context: *mut c_void) -> bool;
type WarnFn =
    unsafe extern "C" fn(context: *mut c_void, component: GufoServeBytes, text: GufoServeBytes);
type OpenTraceFn = unsafe extern "C" fn(
    context: *mut c_void,
    write: GufoServeWriteFn,
    write_ctx: *mut c_void,
) -> bool;
type SplitFn = unsafe extern "C" fn(
    context: *mut c_void,
    address: GufoServeBytes,
    write_host: GufoServeWriteFn,
    write_ctx: *mut c_void,
    port: *mut u16,
) -> bool;
type SetDrafterFn = unsafe extern "C" fn(
    context: *mut c_void,
    drafter: GufoTextDrafter,
    off: bool,
    model_path: GufoServeBytes,
);
type DescribeFn = unsafe extern "C" fn(
    context: *mut c_void,
    loaded: *mut GufoTextLoaded,
    write: GufoServeWriteFn,
    write_ctx: *mut c_void,
);
type SetDefaultsFn =
    unsafe extern "C" fn(context: *mut c_void, reasoning: *const GufoTextReasoning);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTextHost {
    pub context: *mut c_void,
    pub warn: Option<WarnFn>,
    pub logs_info: Option<AskFn>,
    pub reserve_host_memory: Option<TellFn>,
    pub record_cache_events: Option<TellFn>,
    pub open_trace: Option<OpenTraceFn>,
    pub sampling_valid: Option<AskFn>,
    pub has_own_mtp: Option<AskFn>,
    pub split_tp_address: Option<SplitFn>,
    pub set_drafter: Option<SetDrafterFn>,
    pub start_loading: Option<TellFn>,
    pub stop_loading: Option<TellFn>,
    pub pair: Option<AskFn>,
    pub fail_rank: Option<TellFn>,
    pub describe: Option<DescribeFn>,
    pub run_worker: Option<TellFn>,
    pub watch_pair: Option<TellFn>,
    pub set_defaults: Option<SetDefaultsFn>,
}

/// A `GufoTextHost` with every callback present, for one launch.
struct TextRef {
    context: *mut c_void,
    warn: WarnFn,
    logs_info: AskFn,
    reserve_host_memory: TellFn,
    record_cache_events: TellFn,
    open_trace: OpenTraceFn,
    sampling_valid: AskFn,
    has_own_mtp: AskFn,
    split_tp_address: SplitFn,
    set_drafter: SetDrafterFn,
    start_loading: TellFn,
    stop_loading: TellFn,
    pair: AskFn,
    fail_rank: TellFn,
    describe: DescribeFn,
    run_worker: TellFn,
    watch_pair: TellFn,
    set_defaults: SetDefaultsFn,
}

impl TextRef {
    /// `None` when `text` is null or lacks a callback.
    ///
    /// # Safety
    /// `text` is null or readable, and its callbacks accept its context for
    /// as long as the returned value lives.
    #[allow(unsafe_code)]
    unsafe fn from_ptr(text: *const GufoTextHost) -> Option<Self> {
        // SAFETY: as the caller guarantees; `as_ref` rejects null.
        let text = unsafe { text.as_ref() }?;
        Some(Self {
            context: text.context,
            warn: text.warn?,
            logs_info: text.logs_info?,
            reserve_host_memory: text.reserve_host_memory?,
            record_cache_events: text.record_cache_events?,
            open_trace: text.open_trace?,
            sampling_valid: text.sampling_valid?,
            has_own_mtp: text.has_own_mtp?,
            split_tp_address: text.split_tp_address?,
            set_drafter: text.set_drafter?,
            start_loading: text.start_loading?,
            stop_loading: text.stop_loading?,
            pair: text.pair?,
            fail_rank: text.fail_rank?,
            describe: text.describe?,
            run_worker: text.run_worker?,
            watch_pair: text.watch_pair?,
            set_defaults: text.set_defaults?,
        })
    }

    #[allow(unsafe_code)]
    fn tell(&self, callback: TellFn) {
        // SAFETY: `from_ptr`'s caller keeps the callback and context valid.
        unsafe { callback(self.context) }
    }

    #[allow(unsafe_code)]
    fn ask(&self, callback: AskFn) -> bool {
        // SAFETY: as for `tell`.
        unsafe { callback(self.context) }
    }
}

#[allow(unsafe_code)]
impl TextHost for TextRef {
    fn warn(&self, component: &str, text: &[u8]) {
        let component = GufoServeBytes::new(component.as_bytes());
        // SAFETY: as for `tell`, with ranges that outlive the call.
        unsafe { (self.warn)(self.context, component, GufoServeBytes::new(text)) }
    }

    fn logs_info(&self) -> bool {
        self.ask(self.logs_info)
    }

    fn reserve_host_memory(&self) {
        self.tell(self.reserve_host_memory);
    }

    fn record_cache_events(&self) {
        self.tell(self.record_cache_events);
    }

    fn open_trace(&self) -> Result<(), Vec<u8>> {
        let mut reason = Vec::new();
        let write_ctx = (&raw mut reason).cast();
        // SAFETY: as for `tell`, with `reason` valid for the call.
        if unsafe { (self.open_trace)(self.context, append, write_ctx) } {
            Ok(())
        } else {
            Err(reason)
        }
    }

    fn sampling_valid(&self) -> bool {
        self.ask(self.sampling_valid)
    }

    fn has_own_mtp(&self) -> bool {
        self.ask(self.has_own_mtp)
    }

    fn split_tp_address(&self, address: &[u8]) -> Option<(Vec<u8>, u16)> {
        let mut host = Vec::new();
        let mut port = 0;
        let write_ctx = (&raw mut host).cast();
        let address = GufoServeBytes::new(address);
        // SAFETY: as for `tell`, with `address`, `host` and `port` valid for
        // the call.
        let split = unsafe {
            (self.split_tp_address)(self.context, address, append, write_ctx, &raw mut port)
        };
        split.then_some((host, port))
    }

    fn set_drafter(&self, draft: &Draft<'_>) {
        let drafter = match draft.drafter {
            Drafter::None => GufoTextDrafter::None,
            Drafter::DFlash => GufoTextDrafter::Dflash,
            Drafter::DSpark => GufoTextDrafter::Dspark,
            Drafter::Mtp => GufoTextDrafter::Mtp,
        };
        let model_path = GufoServeBytes::new(draft.model_path);
        // SAFETY: as for `tell`, with a range that outlives the call.
        unsafe { (self.set_drafter)(self.context, drafter, draft.off, model_path) }
    }

    fn start_loading(&self) {
        self.tell(self.start_loading);
    }

    fn stop_loading(&self) {
        self.tell(self.stop_loading);
    }

    fn pair(&self) -> bool {
        self.ask(self.pair)
    }

    fn fail_rank(&self) {
        self.tell(self.fail_rank);
    }

    fn describe(&self) -> Loaded {
        let mut loaded = GufoTextLoaded::default();
        let mut speculation = Vec::new();
        let write_ctx = (&raw mut speculation).cast();
        // SAFETY: as for `tell`, with `loaded` and `speculation` valid for
        // the call.
        unsafe { (self.describe)(self.context, &raw mut loaded, append, write_ctx) };
        let GufoTextLoaded { context_tokens, uses_hip } = loaded;
        Loaded { context_tokens, uses_hip, speculation }
    }

    fn run_worker(&self) {
        self.tell(self.run_worker);
    }

    fn watch_pair(&self) {
        self.tell(self.watch_pair);
    }

    fn set_defaults(&self, reasoning: &Reasoning) {
        let reasoning = GufoTextReasoning {
            enabled: reasoning.enabled.into(),
            effort: reasoning.effort.into(),
            preserve_thinking: reasoning.preserve_thinking.into(),
            budget: reasoning.budget.unwrap_or(-1),
        };
        // SAFETY: as for `tell`, with `reasoning` valid for the call.
        unsafe { (self.set_defaults)(self.context, &raw const reasoning) }
    }
}

/// Appends to the `Vec<u8>` behind `context`.
#[allow(unsafe_code)]
unsafe extern "C" fn append(context: *mut c_void, data: *const u8, len: usize) {
    guard((), || {
        // SAFETY: `TextRef` passes this context, and the C++ side `len`
        // readable bytes.
        let (out, bytes) = unsafe { (context.cast::<Vec<u8>>().as_mut(), input(data, len)) };
        if let (Some(out), Some(bytes)) = (out, bytes) {
            out.extend_from_slice(bytes);
        }
    });
}

/// Runs the launch of `gufo serve llm`; true when it serves, else `exit_code`
/// holds the status.
///
/// # Safety
/// `host` and `text` are null or valid with their callbacks and contexts for
/// the call, as `options` and its ranges are; `exit_code` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_text_launch(
    host: *const GufoServeHost,
    text: *const GufoTextHost,
    options: *const GufoTextLaunch,
    exit_code: *mut i32,
) -> bool {
    guard_or(false, || {
        // SAFETY: as the caller guarantees.
        let exit_code = unsafe { exit_code.as_mut() }?;
        *exit_code = Exit::RETHROW.0;
        // SAFETY: as above.
        let (host, text, options) = unsafe {
            (HostRef::from_ptr(host)?, TextRef::from_ptr(text)?, options.as_ref()?.options()?)
        };
        match launch(&host, &text, &options) {
            Ok(()) => Some(true),
            Err(exit) => {
                *exit_code = exit.0;
                None
            }
        }
    })
}
