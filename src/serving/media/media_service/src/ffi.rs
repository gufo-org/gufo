//! `include/gufo/media_service.h`: its types, how callbacks report failures,
//! and the constructor for tests.

use crate::model::Capability;
use crate::service::{GufoMediaService, ServeConfig, ServiceOptions, serve};
use crate::work::{Limits, Stop};
use gufo_ffi::{export_free, guard, guard_or, input, try_box};
use gufo_serve_host::{
    Exit, GufoServeBytes, GufoServeHost, GufoServeWriteFn, HostRef, served_names,
};
use std::ffi::{c_int, c_void};

pub const GUFO_MEDIA_AUDIO_GENERATION: u32 = 0;
pub const GUFO_MEDIA_FRAME_POSTPROCESS: u32 = 1;
pub const GUFO_MEDIA_OBJECT_GENERATION: u32 = 2;

pub const GUFO_MEDIA_UNSUPPORTED: u32 = 0;
pub const GUFO_MEDIA_REQUIRED: u32 = 2;

pub const GUFO_MEDIA_BOOLEAN: u32 = 0;
pub const GUFO_MEDIA_INTEGER: u32 = 1;
pub const GUFO_MEDIA_NUMBER: u32 = 2;
pub const GUFO_MEDIA_STRING: u32 = 3;
pub const GUFO_MEDIA_PATH: u32 = 4;

pub const GUFO_MEDIA_OPENED: c_int = 0;
pub const GUFO_MEDIA_OPEN_INVALID: c_int = 1;

const GUFO_MEDIA_OK: c_int = 0;
const GUFO_MEDIA_FAILED: c_int = 1;
const GUFO_MEDIA_RAISED_INVALID: c_int = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaOption {
    pub name: GufoServeBytes,
    pub kind: u32,
    pub boolean: bool,
    pub integer: i64,
    pub number: f64,
    pub text: GufoServeBytes,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaFacts {
    pub capability: u32,
    pub model_id: GufoServeBytes,
    pub description: GufoServeBytes,
    pub prompt: u32,
    pub image: u32,
    pub video: u32,
    pub reference_audio: u32,
    pub seed: bool,
    pub steps: bool,
    pub guidance: bool,
    pub formats: *const GufoServeBytes,
    pub formats_len: usize,
    pub options: *const GufoMediaOption,
    pub options_len: usize,
    pub interpolate: bool,
    pub factors: *const i32,
    pub factors_len: usize,
    pub max_width: i32,
    pub max_height: i32,
    pub max_times: i32,
    pub sample_rate: u32,
    pub channels: u32,
    pub plan_only: bool,
    pub score_output: bool,
    pub exact_duration: bool,
    pub video_fps: f64,
    pub video_max_width: i32,
    pub video_max_height: i32,
}

#[repr(C)]
pub struct GufoMediaImage {
    _private: [u8; 0],
}

#[repr(C)]
pub struct GufoMediaAudio {
    _private: [u8; 0],
}

#[repr(C)]
pub struct GufoMediaWork {
    _private: [u8; 0],
}

pub type GufoMediaRefuseFn = unsafe extern "C" fn(
    out: *mut c_void,
    status: c_int,
    param: GufoServeBytes,
    message: GufoServeBytes,
    code: GufoServeBytes,
);

#[repr(C)]
pub struct GufoMediaAudioRequest {
    pub music: bool,
    pub prompt: GufoServeBytes,
    pub negative_prompt: GufoServeBytes,
    pub lyrics: GufoServeBytes,
    pub language: *const GufoServeBytes,
    pub bpm: *const f64,
    pub key: *const GufoServeBytes,
    pub beats_per_bar: *const i32,
    pub duration: *const f64,
    pub score: GufoServeBytes,
    pub score_format: GufoServeBytes,
    pub plan_only: bool,
    pub guidance: *const f32,
    pub steps: *const i32,
    pub seed: *const u64,
    pub video: bool,
    pub image: *mut GufoMediaImage,
    pub reference_audio: *mut GufoMediaAudio,
    pub options: *const GufoMediaOption,
    pub options_len: usize,
}

#[repr(C)]
pub struct GufoMediaObjectRequest {
    pub prompt: GufoServeBytes,
    pub image: *mut GufoMediaImage,
    pub seed: *const u64,
    pub steps: *const i32,
    pub guidance: *const f32,
    pub format: GufoServeBytes,
    pub options: *const GufoMediaOption,
    pub options_len: usize,
}

#[repr(C)]
pub struct GufoMediaControl {
    pub job: *const c_void,
    pub cancelled: unsafe extern "C" fn(job: *const c_void) -> bool,
    pub progress: unsafe extern "C" fn(
        job: *const c_void,
        phase: GufoServeBytes,
        completed: u64,
        total: u64,
    ) -> bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaSamples {
    pub data: *const f32,
    pub count: usize,
    pub sample_rate: u32,
    pub channels: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaAudioResult {
    pub samples: GufoMediaSamples,
    pub score: GufoServeBytes,
    pub score_format: GufoServeBytes,
    pub truncated: bool,
    pub has_seed: bool,
    pub seed: u64,
    pub telemetry: GufoServeBytes,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaFrame {
    pub width: i32,
    pub height: i32,
    pub rgba: GufoServeBytes,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaScheduled {
    pub index: usize,
    pub time: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaObjectResult {
    pub data: GufoServeBytes,
    pub has_seed: bool,
    pub seed: u64,
    pub telemetry: GufoServeBytes,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaModel {
    pub context: *mut c_void,
    pub device_lost: unsafe extern "C" fn(context: *mut c_void) -> bool,
    pub decode_image: unsafe extern "C" fn(
        bytes: GufoServeBytes,
        width: *mut i32,
        height: *mut i32,
        set_error: GufoServeWriteFn,
        error_ctx: *mut c_void,
    ) -> *mut GufoMediaImage,
    pub image_free: unsafe extern "C" fn(image: *mut GufoMediaImage),
    pub decode_audio: unsafe extern "C" fn(
        bytes: GufoServeBytes,
        set_error: GufoServeWriteFn,
        error_ctx: *mut c_void,
    ) -> *mut GufoMediaAudio,
    pub audio_free: unsafe extern "C" fn(audio: *mut GufoMediaAudio),
    pub audio_new: unsafe extern "C" fn(
        context: *mut c_void,
        request: *const GufoMediaAudioRequest,
        refuse: GufoMediaRefuseFn,
        out: *mut c_void,
    ) -> *mut GufoMediaWork,
    pub frames_new: unsafe extern "C" fn(
        context: *mut c_void,
        image: *const GufoMediaImage,
        options: *const GufoMediaOption,
        options_len: usize,
        refuse: GufoMediaRefuseFn,
        out: *mut c_void,
    ) -> *mut GufoMediaWork,
    pub object_new: unsafe extern "C" fn(
        context: *mut c_void,
        request: *const GufoMediaObjectRequest,
        refuse: GufoMediaRefuseFn,
        out: *mut c_void,
    ) -> *mut GufoMediaWork,
    pub work_free: unsafe extern "C" fn(work: *mut GufoMediaWork),
    pub frame: unsafe extern "C" fn(work: *mut GufoMediaWork, width: i32, height: i32) -> *mut u8,
    pub end_video: unsafe extern "C" fn(
        work: *mut GufoMediaWork,
        fps: f64,
        frames: usize,
        set_error: GufoServeWriteFn,
        error_ctx: *mut c_void,
    ) -> c_int,
    pub set_duration: unsafe extern "C" fn(
        work: *mut GufoMediaWork,
        seconds: f64,
        set_error: GufoServeWriteFn,
        error_ctx: *mut c_void,
    ) -> c_int,
    pub generate_audio: unsafe extern "C" fn(
        work: *mut GufoMediaWork,
        control: *const GufoMediaControl,
        result: *mut GufoMediaAudioResult,
        set_error: GufoServeWriteFn,
        error_ctx: *mut c_void,
    ) -> c_int,
    pub prepare: unsafe extern "C" fn(
        work: *mut GufoMediaWork,
        width: i32,
        height: i32,
        set_error: GufoServeWriteFn,
        error_ctx: *mut c_void,
    ) -> c_int,
    pub upscale: unsafe extern "C" fn(
        work: *mut GufoMediaWork,
        factor: i32,
        control: *const GufoMediaControl,
        output: *mut GufoMediaFrame,
        set_error: GufoServeWriteFn,
        error_ctx: *mut c_void,
    ) -> c_int,
    pub advance: unsafe extern "C" fn(work: *mut GufoMediaWork),
    pub interpolate: unsafe extern "C" fn(
        work: *mut GufoMediaWork,
        times: *const f32,
        count: usize,
        control: *const GufoMediaControl,
        outputs: *mut *const GufoMediaFrame,
        output_count: *mut usize,
        set_error: GufoServeWriteFn,
        error_ctx: *mut c_void,
    ) -> c_int,
    pub schedule: unsafe extern "C" fn(
        work: *mut GufoMediaWork,
        frames: u64,
        source_fps: f64,
        target_fps: f64,
        entries: *mut *const GufoMediaScheduled,
        count: *mut usize,
        set_error: GufoServeWriteFn,
        error_ctx: *mut c_void,
    ) -> c_int,
    pub generate_object: unsafe extern "C" fn(
        work: *mut GufoMediaWork,
        control: *const GufoMediaControl,
        result: *mut GufoMediaObjectResult,
        set_error: GufoServeWriteFn,
        error_ctx: *mut c_void,
    ) -> c_int,
}

pub type GufoMediaModelFn = unsafe extern "C" fn(
    out: *mut c_void,
    facts: *const GufoMediaFacts,
    model: *const GufoMediaModel,
);

#[repr(C)]
pub struct GufoMediaProgram {
    pub probe: bool,
    pub arguments: *const GufoServeBytes,
    pub count: usize,
    pub output: GufoServeBytes,
    pub control: *const GufoMediaControl,
}

pub type LogFn = unsafe extern "C" fn(warning: bool, line: GufoServeBytes);
pub type RunProgramFn = unsafe extern "C" fn(
    program: *const GufoMediaProgram,
    status: *mut i32,
    write: GufoServeWriteFn,
    write_ctx: *mut c_void,
    set_error: GufoServeWriteFn,
    error_ctx: *mut c_void,
) -> c_int;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaHost {
    pub context: *mut c_void,
    pub select_provider: unsafe extern "C" fn(
        context: *mut c_void,
        write: GufoServeWriteFn,
        write_ctx: *mut c_void,
    ) -> c_int,
    pub open_model: unsafe extern "C" fn(
        context: *mut c_void,
        opened: GufoMediaModelFn,
        out: *mut c_void,
        set_error: GufoServeWriteFn,
        error_ctx: *mut c_void,
    ) -> c_int,
    pub lock_root: unsafe extern "C" fn(
        root: GufoServeBytes,
        set_error: GufoServeWriteFn,
        error_ctx: *mut c_void,
    ) -> *mut c_void,
    pub unlock_root: unsafe extern "C" fn(lock: *mut c_void),
    pub log: LogFn,
    pub run_program: RunProgramFn,
}

/// What C++ calls an allocation failure.
pub const NO_MEMORY: &[u8] = b"std::bad_alloc";

/// A copy of what a callback passed, or [`NO_MEMORY`].
pub fn copy(bytes: &[u8]) -> Result<Vec<u8>, Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(bytes.len()).map_err(|_| NO_MEMORY.to_vec())?;
    out.extend_from_slice(bytes);
    Ok(out)
}

/// Keeps what a callback writes at once in the `Vec<u8>` behind `context`.
#[allow(unsafe_code)]
unsafe extern "C" fn keep(context: *mut c_void, data: *const u8, len: usize) {
    guard((), || {
        // SAFETY: `written` passes this context, and the callback `len`
        // readable bytes.
        let (out, bytes) = unsafe { (context.cast::<Vec<u8>>().as_mut(), input(data, len)) };
        if let (Some(out), Some(bytes)) = (out, bytes) {
            *out = copy(bytes).unwrap_or_else(|no_memory| no_memory);
        }
    });
}

/// Runs `call` with a writer and returns what was written as well.
pub fn written<T>(call: impl FnOnce(GufoServeWriteFn, *mut c_void) -> T) -> (T, Vec<u8>) {
    let mut text = Vec::new();
    let result = call(keep, (&raw mut text).cast());
    (result, text)
}

/// Runs a callback that returns a `GufoMediaStatus`.
pub fn checked(call: impl FnOnce(GufoServeWriteFn, *mut c_void) -> c_int) -> Result<(), Stop> {
    match written(call) {
        (GUFO_MEDIA_OK, _) => Ok(()),
        (GUFO_MEDIA_FAILED, reason) => Err(Stop::Failed(reason)),
        // GUFO_MEDIA_RAISED, or a value outside the enum.
        (status, reason) => {
            Err(Stop::Raised { reason, is_invalid: status == GUFO_MEDIA_RAISED_INVALID })
        }
    }
}

#[repr(C)]
pub struct GufoMediaServiceOptions {
    pub root: GufoServeBytes,
    pub queue_capacity: usize,
    pub ttl_seconds: i64,
    pub names: *const GufoServeBytes,
    pub names_len: usize,
    pub default_name: GufoServeBytes,
    pub max_frames: u64,
    pub max_frame_pixels: u64,
    pub max_total_pixels: u64,
}

/// Starts a service without a launch, for tests.
///
/// # Safety
/// `host` and `options` are null or valid with their ranges for the call, the
/// callbacks of `host` and of its model until the service is freed, and
/// `set_error` accepts `error_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_service_new(
    host: *const GufoMediaHost,
    options: *const GufoMediaServiceOptions,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> *mut GufoMediaService {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: as the caller guarantees.
        let (host, options, set_error) =
            unsafe { (*host.as_ref()?, options.as_ref()?, set_error?) };
        // SAFETY: as above.
        let (root, default_name, names) = unsafe {
            (
                options.root.get()?,
                options.default_name.get()?,
                served_names(options.names, options.names_len)?,
            )
        };
        let options = ServiceOptions {
            root: crate::os::path(root),
            queue_capacity: options.queue_capacity,
            ttl_seconds: options.ttl_seconds,
            names,
            default_name: default_name.to_vec(),
            limits: Limits {
                max_frames: options.max_frames,
                max_frame_pixels: options.max_frame_pixels,
                max_total_pixels: options.max_total_pixels,
            },
        };
        // SAFETY: as above.
        match unsafe { GufoMediaService::open(host, options) } {
            Ok(service) => Some(try_box(service)),
            Err(error) => {
                let reason = error.into_reason();
                // SAFETY: as above.
                unsafe { set_error(error_ctx, reason.as_ptr(), reason.len()) };
                None
            }
        }
    })
}

/// Runs the launch of the serve command.
///
/// # Safety
/// As for `serve`; `model` and `options` are valid for the call, and `service`
/// is writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_service_launch(
    host: *const GufoServeHost,
    capability: u32,
    model: GufoServeBytes,
    options: *const GufoMediaServiceOptions,
    service: *mut *mut GufoMediaService,
) -> i32 {
    guard_or(Exit::RETHROW.0, || {
        // SAFETY: as the caller guarantees.
        let (host, options, service) =
            unsafe { (HostRef::from_ptr(host)?, options.as_ref()?, service.as_mut()?) };
        let capability = Capability::of(capability)?;
        // SAFETY: as above.
        let started = unsafe {
            let (model, root) = (model.get()?, options.root.get());
            let names = served_names(options.names, options.names_len)?;
            let ttl_seconds = Some(options.ttl_seconds.cast_unsigned());
            serve(&host, &ServeConfig { capability, model, root, ttl_seconds, names })
        };
        Some(match started {
            Ok(started) => {
                *service = try_box(started);
                0
            }
            Err(exit) => exit.0,
        })
    })
}

export_free! {
    /// Drops a service of `gufo_media_service_new`.
    gufo_media_service_free(GufoMediaService)
}
