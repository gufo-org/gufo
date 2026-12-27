use std::ffi::c_void;

use crate::GufoCliBytes;

#[repr(C)]
pub struct GufoCliSpeakRequest {
    pub model: GufoCliBytes,
    pub mmproj: GufoCliBytes,
    pub text: GufoCliBytes,
    pub audio: GufoCliBytes,
    pub mode: GufoCliBytes,
    pub system: GufoCliBytes,
    pub tools: GufoCliBytes,
    pub reasoning: bool,
    pub language: GufoCliBytes,
    pub voice: GufoCliBytes,
    pub output: GufoCliBytes,
    pub format: GufoCliBytes,
    pub max_frames: u64,
    pub context: u64,
    pub temperature: f32,
    pub top_k: i32,
    pub seed: u64,
    pub positionals: *const GufoCliBytes,
    pub positional_count: usize,
}

#[repr(C)]
pub struct GufoCliSpeakProvider {
    pub id: GufoCliBytes,
    pub has_driver: bool,
    pub has_create: bool,
}

pub type GufoCliSpeakProviderFn =
    Option<unsafe extern "C" fn(context: *mut c_void, provider: *const GufoCliSpeakProvider)>;

pub type GufoCliSpeakProbeFn = Option<
    unsafe extern "C" fn(
        model: GufoCliBytes,
        context: *mut c_void,
        provider: GufoCliSpeakProviderFn,
    ) -> bool,
>;

pub type GufoCliSpeakDriverFn = Option<
    unsafe extern "C" fn(provider: GufoCliBytes, request: *const GufoCliSpeakRequest) -> i32,
>;
