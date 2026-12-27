use std::ffi::c_void;

use crate::GufoCliBytes;
use crate::values::GufoCliOut;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoCliTranscribeModel {
    pub default_new_tokens: u64,
    pub supports_live: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoCliTranscribeProvider {
    pub opens: bool,
    pub takes_mmproj: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTranscribeOptions {
    pub language: GufoCliBytes,
    pub context: GufoCliBytes,
    pub maximum_new_tokens: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTranscript {
    pub backend: GufoCliBytes,
    pub language: GufoCliBytes,
    pub text: GufoCliBytes,
    pub audio_samples: usize,
    pub sample_rate: u32,
    pub mel_frames: usize,
    pub audio_tokens: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub chunks: usize,
    pub decode_audio_ms: f64,
    pub feature_extraction_ms: f64,
    pub audio_encoder_ms: f64,
    pub text_decoder_ms: f64,
    pub total_ms: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTranscribeHost {
    pub create: Option<
        unsafe extern "C" fn(*mut c_void, *const GufoCliBytes, usize, GufoCliOut) -> *mut c_void,
    >,
    pub probe: Option<
        unsafe extern "C" fn(*mut c_void, GufoCliBytes, *mut GufoCliTranscribeProvider) -> bool,
    >,
    pub find: Option<
        unsafe extern "C" fn(*mut c_void, GufoCliBytes, *mut GufoCliTranscribeProvider) -> bool,
    >,
    pub load: Option<
        unsafe extern "C" fn(
            *mut c_void,
            GufoCliBytes,
            GufoCliBytes,
            u64,
            *mut GufoCliTranscribeModel,
            GufoCliOut,
        ) -> bool,
    >,
    pub run: Option<
        unsafe extern "C" fn(
            *mut c_void,
            GufoCliBytes,
            *const GufoCliTranscribeOptions,
            *mut GufoCliTranscript,
            GufoCliOut,
        ) -> bool,
    >,
    pub facts: Option<unsafe extern "C" fn(*mut c_void, GufoCliOut) -> bool>,
    pub live_audio: Option<
        unsafe extern "C" fn(*mut c_void, GufoCliBytes, *mut usize, *mut u32, GufoCliOut) -> bool,
    >,
    pub live_open: Option<
        unsafe extern "C" fn(*mut c_void, *const GufoCliTranscribeOptions, GufoCliOut) -> bool,
    >,
    pub live_push: Option<unsafe extern "C" fn(*mut c_void, usize, usize, GufoCliOut) -> bool>,
    pub live_finish: Option<unsafe extern "C" fn(*mut c_void, GufoCliOut) -> bool>,
    pub live_text: Option<unsafe extern "C" fn(*mut c_void) -> GufoCliBytes>,
    pub free: Option<unsafe extern "C" fn(*mut c_void)>,
    pub native: Option<unsafe extern "C" fn(GufoCliBytes, GufoCliOut)>,
}

impl GufoCliTranscribeHost {
    pub fn complete(&self) -> bool {
        self.create.is_some()
            && self.probe.is_some()
            && self.find.is_some()
            && self.load.is_some()
            && self.run.is_some()
            && self.facts.is_some()
            && self.live_audio.is_some()
            && self.live_open.is_some()
            && self.live_push.is_some()
            && self.live_finish.is_some()
            && self.live_text.is_some()
            && self.free.is_some()
            && self.native.is_some()
    }
}
