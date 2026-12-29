use crate::values::GufoCliOut;
use std::ffi::c_void;

use crate::{GufoCliBytes, GufoCliLoraFile};
use gufo_video_parameters::GufoVideoParameters;

#[repr(C)]
pub struct GufoCliVideoRequest {
    pub model: GufoCliBytes,
    pub output: GufoCliBytes,
    pub first_frame: GufoCliBytes,
    pub last_frame: GufoCliBytes,
    /// Images, videos and audio files, in the order the prompt numbers them.
    pub references: *const GufoCliBytes,
    pub reference_count: usize,
    pub frames_dir: GufoCliBytes,
    pub latents_dir: GufoCliBytes,
    pub has_manifest: bool,
    pub manifest: GufoCliBytes,
    pub prompt: GufoCliBytes,
    pub seed: u64,
    pub progress: GufoCliVideoProgressFn,
    pub parameters: GufoVideoParameters,
    /// In the order they apply, all of kind 0.
    pub loras: *const GufoCliLoraFile,
    pub lora_count: usize,
}

pub type GufoCliVideoProgressFn = Option<unsafe extern "C" fn(GufoCliBytes, i32, i32)>;

pub type GufoCliVideoParametersFn =
    Option<unsafe extern "C" fn(*mut c_void, *const GufoVideoParameters)>;

/// `video_preset`, once it is known to be set.
pub type PresetFn =
    unsafe extern "C" fn(GufoCliBytes, *mut c_void, GufoCliVideoParametersFn, GufoCliOut);
/// `video_reference_frames`, once it is known to be set.
pub type ReferenceFramesFn = unsafe extern "C" fn(*const GufoCliBytes, usize, *mut i32, GufoCliOut);
/// `video_describe`, once it is known to be set.
pub type DescribeFn =
    unsafe extern "C" fn(*const GufoVideoParameters, u64, GufoCliBytes, GufoCliOut);
/// `video_generate`, once it is known to be set.
pub type GenerateFn = unsafe extern "C" fn(*const GufoCliVideoRequest, GufoCliOut);

pub type GufoCliVideoPresetFn = Option<PresetFn>;

pub type GufoCliVideoReferenceFramesFn = Option<ReferenceFramesFn>;

pub type GufoCliVideoDescribeFn = Option<DescribeFn>;

pub type GufoCliVideoGenerateFn = Option<GenerateFn>;
