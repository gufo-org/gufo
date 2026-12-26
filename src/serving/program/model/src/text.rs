//! The model of `gufo prompt`, `gufo chat` and `gufo bench`, which C++ opens.

use std::ffi::c_void;

use gufo_text_backend::{Backend, GufoTextModelChat, GufoTextModelChatFacts};

use crate::{GufoCliBytes, GufoCliLora, GufoCliSampling, GufoCliString, GufoCliUnsigned};

/// The draft models given.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliDraft {
    pub mtp_model: GufoCliBytes,
    pub dflash_model: GufoCliBytes,
    pub dspark_model: GufoCliBytes,
}

/// The parsed command line. Options left unset keep the C++ defaults.
#[repr(C)]
pub struct GufoCliTextRequest {
    pub model: GufoCliBytes,
    pub max_context: GufoCliUnsigned,
    pub lora: GufoCliLora,
    pub mmproj: GufoCliBytes,
    pub images: *const GufoCliBytes,
    pub image_count: usize,
    pub add_vision_id: bool,
    /// `--prompt` and the positionals, joined in argument order.
    pub prompt: GufoCliBytes,
    pub file: GufoCliBytes,
    pub system: GufoCliBytes,
    pub max_tokens: GufoCliUnsigned,
    pub sampling: GufoCliSampling,
    /// `--think`.
    pub think: GufoCliString,
    pub reasoning_effort: GufoCliString,
    pub preserve_thinking: GufoCliString,
    /// `--raw`: no chat template.
    pub raw: bool,
    pub no_display_prompt: bool,
    pub draft: GufoCliDraft,
    pub verbose: bool,
    pub cpu: bool,
    pub provider_options: *const GufoCliBytes,
    pub provider_option_count: usize,
}

/// A list of token counts; `set` false keeps the default list.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliSizes {
    pub set: bool,
    pub values: *const u64,
    pub count: usize,
}

/// The parsed command line. Options left unset keep the C++ defaults.
#[repr(C)]
pub struct GufoCliBenchRequest {
    pub model: GufoCliBytes,
    pub lora: GufoCliLora,
    pub n_prompt: GufoCliSizes,
    pub n_gen: GufoCliSizes,
    pub n_depth: GufoCliSizes,
    pub concurrency: GufoCliSizes,
    pub repetitions: GufoCliUnsigned,
    pub validate_prefill: GufoCliUnsigned,
    pub draft: GufoCliDraft,
    pub sampling: GufoCliSampling,
    pub enable_yarn: bool,
    pub verbose: bool,
    pub provider_options: *const GufoCliBytes,
    pub provider_option_count: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTextWorkload {
    pub prompts: *const usize,
    pub prompt_count: usize,
    pub generations: *const usize,
    pub generation_count: usize,
    pub depths: *const usize,
    pub depth_count: usize,
    pub repetitions: usize,
    pub prefill_unit: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTextProvider {
    pub directory: bool,
    pub known: bool,
    pub id: GufoCliBytes,
    pub has_runner: bool,
    pub has_driver: bool,
    pub measures_concurrency: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTextEngine {
    pub backend: *const Backend,
    pub sampling: *const c_void,
    pub max_tokens: usize,
}

pub type GufoCliTextResultFn =
    Option<unsafe extern "C" fn(context: *mut c_void, text: GufoCliBytes)>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTextHost {
    pub create_text: Option<
        unsafe extern "C" fn(
            *mut c_void,
            GufoCliBytes,
            *const GufoCliTextRequest,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> *mut c_void,
    >,
    pub create_bench: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *const GufoCliBenchRequest,
            *mut GufoCliTextWorkload,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> *mut c_void,
    >,
    pub open: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *mut GufoCliTextProvider,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> bool,
    >,
    pub prepare: Option<
        unsafe extern "C" fn(
            *mut c_void,
            GufoCliBytes,
            bool,
            GufoCliBytes,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> i32,
    >,
    pub drive: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    pub has_engine: Option<unsafe extern "C" fn() -> bool>,
    pub load: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *mut GufoCliTextEngine,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> i32,
    >,
    pub message: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            GufoCliBytes,
            GufoCliBytes,
            bool,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> bool,
    >,
    pub conversation: Option<
        unsafe extern "C" fn(*const c_void, *mut GufoTextModelChatFacts) -> *mut GufoTextModelChat,
    >,
    pub free: Option<unsafe extern "C" fn(*mut c_void)>,
    pub native: Option<unsafe extern "C" fn(GufoCliBytes, *mut c_void, GufoCliTextResultFn)>,
}

impl GufoCliTextHost {
    /// Whether every callback is set.
    pub fn complete(&self) -> bool {
        self.create_text.is_some()
            && self.create_bench.is_some()
            && self.open.is_some()
            && self.prepare.is_some()
            && self.drive.is_some()
            && self.has_engine.is_some()
            && self.load.is_some()
            && self.message.is_some()
            && self.conversation.is_some()
            && self.free.is_some()
            && self.native.is_some()
    }
}
