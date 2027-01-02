//! The speech models behind the audio services: `include/gufo/audio_model.h`,
//! the one way to the C++ runners in `cpp/`. It mirrors the tables, owns their
//! references and runs their calls.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod call;

pub use call::{
    Failure, GufoAudioModelFailure, GufoAudioModelFailureKind, GufoAudioModelOut, REFUSED, THREW,
    run,
};
use gufo_serve_host::{GufoServeBytes, GufoServeWriteFn};
use std::ffi::c_void;
use std::ops::Deref;

/// Whether the caller gave up.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioCancel {
    pub call: *mut c_void,
    pub cancelled: unsafe extern "C" fn(call: *mut c_void) -> bool,
}

/// One transcription.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAsrInput {
    pub wav: GufoServeBytes,
    pub pcm16k: *const f32,
    pub pcm16k_count: usize,
    pub prompt: GufoServeBytes,
    pub language: GufoServeBytes,
    pub maximum_new_tokens: usize,
}

/// What a running transcription asks and reports.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTranscriptionEvents {
    pub call: *mut c_void,
    pub cancelled: unsafe extern "C" fn(call: *mut c_void) -> bool,
    /// Absent when only the whole text is wanted.
    pub on_text: Option<unsafe extern "C" fn(call: *mut c_void, text: GufoServeBytes) -> i32>,
}

/// A result, valid until it is freed.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTranscript {
    pub text: GufoServeBytes,
    pub language: GufoServeBytes,
    pub invalid_audio: bool,
    pub invalid_request: bool,
    pub chunks: usize,
    pub audio_tokens: usize,
    pub generated_tokens: usize,
    pub audio_samples: usize,
    pub sample_rate: u32,
    pub decode_audio_ms: f64,
    pub feature_extraction_ms: f64,
    pub audio_encoder_ms: f64,
    pub text_decoder_ms: f64,
    pub total_ms: f64,
    pub queue_ms: f64,
}

impl GufoTranscript {
    /// That of a request that did not reach the model.
    pub const NONE: Self = Self {
        text: GufoServeBytes::EMPTY,
        language: GufoServeBytes::EMPTY,
        invalid_audio: false,
        invalid_request: false,
        chunks: 0,
        audio_tokens: 0,
        generated_tokens: 0,
        audio_samples: 0,
        sample_rate: 0,
        decode_audio_ms: 0.0,
        feature_extraction_ms: 0.0,
        audio_encoder_ms: 0.0,
        text_decoder_ms: 0.0,
        total_ms: 0.0,
        queue_ms: -1.0,
    };
}

/// Settings of a conversation, or of one reply.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioConversationSettings {
    pub instructions: GufoServeBytes,
    pub tools: *const GufoServeBytes,
    pub tool_count: usize,
    pub audio_output: bool,
    pub reasoning: bool,
    pub max_output_tokens: usize,
    pub voice: GufoServeBytes,
    pub response_instructions: GufoServeBytes,
    pub call_tools: bool,
    pub out_of_band: bool,
}

/// C enums cross as raw integers, including any unknown variants.
pub type GufoAudioDuplexState = u32;
pub const GUFO_AUDIO_TURN_BASED: GufoAudioDuplexState = 0;
pub const GUFO_AUDIO_LISTENING: GufoAudioDuplexState = 1;
pub const GUFO_AUDIO_REPLY_READY: GufoAudioDuplexState = 2;

pub type GufoAudioTurn = u32;
pub const GUFO_AUDIO_TURN_ENDED: GufoAudioTurn = 0;
pub const GUFO_AUDIO_TURN_CONTINUES: GufoAudioTurn = 1;
pub const GUFO_AUDIO_TURN_YIELDED: GufoAudioTurn = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoAudioItemFeatures {
    pub images: bool,
    pub system_messages: bool,
    pub consumed: bool,
}

pub type GufoAudioItemRole = u32;
pub const GUFO_AUDIO_ITEM_USER: GufoAudioItemRole = 0;
pub const GUFO_AUDIO_ITEM_SYSTEM: GufoAudioItemRole = 1;
pub const GUFO_AUDIO_ITEM_TOOL: GufoAudioItemRole = 2;

pub type GufoAudioImageDetail = u32;
pub const GUFO_AUDIO_IMAGE_AUTO: GufoAudioImageDetail = 0;
pub const GUFO_AUDIO_IMAGE_LOW: GufoAudioImageDetail = 1;
pub const GUFO_AUDIO_IMAGE_HIGH: GufoAudioImageDetail = 2;

/// A picture when `image` is not empty, and text otherwise.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioItemPart {
    pub text: GufoServeBytes,
    pub image: GufoServeBytes,
    pub detail: GufoAudioImageDetail,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioItem {
    pub id: GufoServeBytes,
    pub role: GufoAudioItemRole,
    pub call_id: GufoServeBytes,
    pub parts: *const GufoAudioItemPart,
    pub part_count: usize,
}

/// How a reply went.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoAudioReply {
    pub cancelled: bool,
    pub incomplete: bool,
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub audio_samples: usize,
    pub first_text_ms: f64,
    pub first_audio_ms: f64,
    pub total_ms: f64,
    pub turn: GufoAudioTurn,
}

/// Takes a reply while it is made.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioReplyEvents {
    pub call: *mut c_void,
    pub on_reasoning: unsafe extern "C" fn(call: *mut c_void, text: GufoServeBytes) -> bool,
    pub on_text: unsafe extern "C" fn(call: *mut c_void, text: GufoServeBytes) -> bool,
    pub on_audio:
        unsafe extern "C" fn(call: *mut c_void, samples: *const f32, sample_count: usize) -> bool,
    pub cancelled: unsafe extern "C" fn(call: *mut c_void) -> bool,
    pub on_tool_call: unsafe extern "C" fn(
        call: *mut c_void,
        name: GufoServeBytes,
        arguments: GufoServeBytes,
        call_id: GufoServeBytes,
    ),
}

type FreeFn = unsafe extern "C" fn(handle: *mut c_void);
pub type SimpleFn =
    unsafe extern "C" fn(handle: *mut c_void, out: *const GufoAudioModelOut) -> bool;
type SamplesFn = unsafe extern "C" fn(
    handle: *mut c_void,
    samples: *const f32,
    sample_count: usize,
    out: *const GufoAudioModelOut,
) -> bool;

/// A model that hears.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAsrModel {
    pub context: *mut c_void,
    pub free: Option<FreeFn>,
    pub name: GufoServeBytes,
    pub backend: GufoServeBytes,
    pub native: bool,
    pub maximum_audio_seconds: u64,
    pub default_new_tokens: usize,
    pub maximum_new_tokens: usize,
    pub input_sample_rate: u32,
    pub supports_live: bool,
    pub supports_voice: bool,
    pub transcribe: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            input: *const GufoAsrInput,
            events: *const GufoTranscriptionEvents,
            result: *mut *mut c_void,
            out: *const GufoAudioModelOut,
        ) -> bool,
    >,
    pub result_read:
        Option<unsafe extern "C" fn(result: *mut c_void, transcript: *mut GufoTranscript)>,
    pub result_timestamps: Option<
        unsafe extern "C" fn(
            result: *mut c_void,
            segments: bool,
            words: bool,
            out: *const GufoAudioModelOut,
        ) -> bool,
    >,
    pub result_free: Option<FreeFn>,
    pub live_open: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            rate: u32,
            language: GufoServeBytes,
            cancel: *const GufoAudioCancel,
            live: *mut *mut c_void,
            out: *const GufoAudioModelOut,
        ) -> bool,
    >,
    pub live_push: Option<SamplesFn>,
    pub live_finish: Option<SimpleFn>,
    pub live_free: Option<FreeFn>,
    pub conversation_open: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            rate: u32,
            conversation: *mut *mut c_void,
            out: *const GufoAudioModelOut,
        ) -> bool,
    >,
    pub conversation_free: Option<FreeFn>,
    pub audio_open: Option<unsafe extern "C" fn(conversation: *mut c_void) -> bool>,
    pub supports_response_options: Option<unsafe extern "C" fn(conversation: *mut c_void) -> bool>,
    pub voices: Option<SimpleFn>,
    pub configure: Option<
        unsafe extern "C" fn(
            conversation: *mut c_void,
            settings: *const GufoAudioConversationSettings,
            out: *const GufoAudioModelOut,
        ) -> bool,
    >,
    pub append_audio: Option<SamplesFn>,
    pub commit_audio: Option<
        unsafe extern "C" fn(
            conversation: *mut c_void,
            committed: *mut bool,
            out: *const GufoAudioModelOut,
        ) -> bool,
    >,
    pub clear_audio: Option<SimpleFn>,
    pub truncate_reply: Option<
        unsafe extern "C" fn(
            conversation: *mut c_void,
            samples: usize,
            out: *const GufoAudioModelOut,
        ) -> bool,
    >,
    pub add_tool_outputs: Option<
        unsafe extern "C" fn(
            conversation: *mut c_void,
            outputs: *const GufoServeBytes,
            output_count: usize,
            out: *const GufoAudioModelOut,
        ) -> bool,
    >,
    pub delete_user_turn: Option<SimpleFn>,
    pub respond: Option<
        unsafe extern "C" fn(
            conversation: *mut c_void,
            settings: *const GufoAudioConversationSettings,
            events: *const GufoAudioReplyEvents,
            reply: *mut GufoAudioReply,
            out: *const GufoAudioModelOut,
        ) -> bool,
    >,
    pub duplex_state:
        Option<unsafe extern "C" fn(conversation: *mut c_void) -> GufoAudioDuplexState>,
    pub duplex_unit_samples: Option<unsafe extern "C" fn(conversation: *mut c_void) -> usize>,
    pub interrupt: Option<SimpleFn>,
    pub item_features: Option<
        unsafe extern "C" fn(conversation: *mut c_void, features: *mut GufoAudioItemFeatures),
    >,
    pub add_item: Option<
        unsafe extern "C" fn(
            conversation: *mut c_void,
            item: *const GufoAudioItem,
            out: *const GufoAudioModelOut,
        ) -> bool,
    >,
    pub take_consumed_items: Option<SimpleFn>,
}

impl GufoAsrModel {
    /// To be filled by a caller.
    pub const EMPTY: Self = Self {
        context: std::ptr::null_mut(),
        free: None,
        name: GufoServeBytes::EMPTY,
        backend: GufoServeBytes::EMPTY,
        native: false,
        maximum_audio_seconds: 0,
        default_new_tokens: 0,
        maximum_new_tokens: 0,
        input_sample_rate: 0,
        supports_live: false,
        supports_voice: false,
        transcribe: None,
        result_read: None,
        result_timestamps: None,
        result_free: None,
        live_open: None,
        live_push: None,
        live_finish: None,
        live_free: None,
        conversation_open: None,
        conversation_free: None,
        audio_open: None,
        supports_response_options: None,
        voices: None,
        configure: None,
        append_audio: None,
        commit_audio: None,
        clear_audio: None,
        truncate_reply: None,
        add_tool_outputs: None,
        delete_user_turn: None,
        respond: None,
        duplex_state: None,
        duplex_unit_samples: None,
        interrupt: None,
        item_features: None,
        add_item: None,
        take_consumed_items: None,
    };
}

/// C enums the model passes, as raw integers: a value outside the enum must
/// not become a Rust enum.
pub type GufoTtsVariant = u32;
pub type GufoTtsMode = u32;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GufoTtsSampling {
    pub max_new_tokens: usize,
    pub sample: bool,
    pub predictor_sample: bool,
    pub seed: u32,
    pub top_k: usize,
    pub predictor_top_k: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub predictor_temperature: f32,
    pub predictor_top_p: f32,
    pub repetition_penalty: f32,
}

impl GufoTtsSampling {
    /// To be filled by a caller.
    pub const EMPTY: Self = Self {
        max_new_tokens: 0,
        sample: false,
        predictor_sample: false,
        seed: 0,
        top_k: 0,
        predictor_top_k: 0,
        temperature: 0.0,
        top_p: 0.0,
        predictor_temperature: 0.0,
        predictor_top_p: 0.0,
        repetition_penalty: 0.0,
    };
}

/// One request to speak.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTtsInput {
    pub text: GufoServeBytes,
    pub speaker: GufoServeBytes,
    pub language: GufoServeBytes,
    pub instruct: GufoServeBytes,
    pub reference_samples: *const f32,
    pub reference_sample_count: usize,
    pub reference_sample_rate: u32,
    pub reference_channels: u32,
    pub reference_text: GufoServeBytes,
    pub speaker_embedding_only: bool,
    pub sampling: GufoTtsSampling,
}

/// What the model gets when it asks for the next text.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoAudioInput {
    Text = 0,
    Waiting = 1,
    End = 2,
    Cancelled = 3,
}

/// Audio of one call, valid during the callback.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSpeechAudio {
    pub samples: *const f32,
    pub sample_count: usize,
    pub sample_rate: u32,
    pub codec_steps: usize,
}

/// What one speak call asks and reports.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSpeechEvents {
    pub call: *mut c_void,
    pub cancelled: unsafe extern "C" fn(call: *mut c_void) -> bool,
    /// Absent when only the whole audio is wanted.
    pub on_audio: Option<
        unsafe extern "C" fn(call: *mut c_void, samples: *const f32, sample_count: usize) -> bool,
    >,
    /// Absent when the request has its whole text.
    pub next_text: Option<
        unsafe extern "C" fn(
            call: *mut c_void,
            wait_ms: u64,
            write: GufoServeWriteFn,
            write_ctx: *mut c_void,
        ) -> GufoAudioInput,
    >,
    pub on_result: unsafe extern "C" fn(call: *mut c_void, audio: *const GufoSpeechAudio),
}

/// A model that speaks.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTtsModel {
    pub context: *mut c_void,
    pub free: Option<FreeFn>,
    pub name: GufoServeBytes,
    pub backend: GufoServeBytes,
    pub sample_rate: u32,
    pub variant: GufoTtsVariant,
    pub unconditioned: bool,
    pub require_voice: bool,
    pub reference_presets: bool,
    pub reference_audio: GufoTtsMode,
    pub instructions: GufoTtsMode,
    pub default_voice: GufoServeBytes,
    pub voices: *const GufoServeBytes,
    pub voice_count: usize,
    pub concurrent: bool,
    pub text_streaming: bool,
    pub defaults: GufoTtsSampling,
    pub speak: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            input: *const GufoTtsInput,
            events: *const GufoSpeechEvents,
            out: *const GufoAudioModelOut,
        ) -> bool,
    >,
}

impl GufoTtsModel {
    /// To be filled by a caller.
    pub const EMPTY: Self = Self {
        context: std::ptr::null_mut(),
        free: None,
        name: GufoServeBytes::EMPTY,
        backend: GufoServeBytes::EMPTY,
        sample_rate: 0,
        variant: 0,
        unconditioned: false,
        require_voice: false,
        reference_presets: false,
        reference_audio: 0,
        instructions: 0,
        default_voice: GufoServeBytes::EMPTY,
        voices: std::ptr::null(),
        voice_count: 0,
        concurrent: false,
        text_streaming: false,
        defaults: GufoTtsSampling::EMPTY,
        speak: None,
    };
}

/// A function of a table. The contract sets all of them; one that is missing
/// fails its call.
pub fn set<F>(function: Option<F>) -> Result<F, Failure> {
    function.ok_or(Failure::Raised)
}

/// A table with its reference to the model.
macro_rules! owner {
    ($(#[$doc:meta])* $name:ident($table:ident)) => {
        $(#[$doc])*
        #[derive(Debug)]
        pub struct $name($table);

        // SAFETY: the contract of the table lets any thread call the model,
        // several at a time, and free it.
        #[allow(unsafe_code)]
        unsafe impl Send for $name {}
        // SAFETY: as above.
        #[allow(unsafe_code)]
        unsafe impl Sync for $name {}

        #[allow(unsafe_code)]
        impl $name {
            /// # Safety
            /// `table` is as `audio_model.h` says, and its reference to the
            /// model goes to this value.
            pub unsafe fn new(table: $table) -> Self {
                Self(table)
            }
        }

        impl Deref for $name {
            type Target = $table;
            fn deref(&self) -> &$table {
                &self.0
            }
        }

        #[allow(unsafe_code)]
        impl Drop for $name {
            fn drop(&mut self) {
                if let Some(free) = self.0.free {
                    // SAFETY: `new` got the reference, which ends here.
                    unsafe { free(self.0.context) }
                }
            }
        }
    };
}

owner! {
    /// The model of a transcription service.
    AsrModel(GufoAsrModel)
}
owner! {
    /// The model of a speech service.
    TtsModel(GufoTtsModel)
}
