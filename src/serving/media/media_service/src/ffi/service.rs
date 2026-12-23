//! FFmpeg, what a runner declares, and the launch.

use super::work::{GufoMediaDecodeOptions, GufoMediaVideoInfo};
use super::{Writer, accepted, lend, written};
use crate::check::{RequestOption, check_audio, check_factors, check_options};
use crate::ffmpeg::{self, Programs};
use crate::launch::{LaunchConfig, MediaHost, OpenError, launch as run_launch};
use crate::os;
use gufo_ffi::{guard_or, input};
use gufo_serve_host::Exit;
use gufo_serve_host::{GufoServeBytes, GufoServeHost, GufoServeWriteFn, HostRef};
use std::ffi::{c_int, c_void};
use std::path::Path;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaPrograms {
    pub context: *mut c_void,
    pub ffmpeg: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            arguments: *const GufoServeBytes,
            count: usize,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> c_int,
    >,
    pub ffprobe: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            arguments: *const GufoServeBytes,
            count: usize,
            write: GufoServeWriteFn,
            write_ctx: *mut c_void,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> bool,
    >,
}

fn lend_all(arguments: &[&[u8]]) -> Vec<GufoServeBytes> {
    arguments.iter().map(|argument| lend(argument)).collect()
}

const MISSING: &[u8] = b"a callback is missing";

#[allow(unsafe_code)]
impl Programs for GufoMediaPrograms {
    fn ffmpeg(&self, arguments: &[&[u8]]) -> Result<i32, Vec<u8>> {
        let ffmpeg = self.ffmpeg.ok_or(MISSING)?;
        let arguments = lend_all(arguments);
        // SAFETY: the exported functions' callers keep the callback and
        // context valid; the arguments outlive the call.
        let (status, reason) = written(|write, context| unsafe {
            ffmpeg(self.context, arguments.as_ptr(), arguments.len(), write, context)
        });
        if status < 0 { Err(reason) } else { Ok(status) }
    }

    fn ffprobe(&self, arguments: &[&[u8]]) -> Result<Vec<u8>, Vec<u8>> {
        let ffprobe = self.ffprobe.ok_or(MISSING)?;
        let arguments = lend_all(arguments);
        let (result, output) = written(|write, write_ctx| {
            // SAFETY: as above.
            accepted(|set_error, error_ctx| unsafe {
                ffprobe(
                    self.context,
                    arguments.as_ptr(),
                    arguments.len(),
                    write,
                    write_ctx,
                    set_error,
                    error_ctx,
                )
            })
        });
        result.map(|_| output)
    }
}

/// Decodes a video.
///
/// # Safety
/// `programs` and `options` are null or valid with their callbacks for the
/// call, `info` is null or writable, the paths are as `gufo_ffi::input`
/// requires, and `set_error` accepts `error_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_ffmpeg_decode(
    programs: *const GufoMediaPrograms,
    input: GufoServeBytes,
    options: *const GufoMediaDecodeOptions,
    raw: GufoServeBytes,
    info: *mut GufoMediaVideoInfo,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> bool {
    guard_or(false, || {
        let writer = Writer::new(set_error, error_ctx)?;
        // SAFETY: as the caller guarantees.
        let (programs, options, info) =
            unsafe { (programs.as_ref()?, options.as_ref()?.read(), info.as_mut()?) };
        // SAFETY: as above.
        let (input, raw) = unsafe { (os::path(input.get()?), os::path(raw.get()?)) };
        let decoded = ffmpeg::decode(programs, &input, &options, &raw)
            .map(|decoded| *info = GufoMediaVideoInfo::new(&decoded));
        Some(writer.accept(decoded))
    })
}

/// Encodes raw frames.
///
/// # Safety
/// As `gufo_media_ffmpeg_decode`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_ffmpeg_encode(
    programs: *const GufoMediaPrograms,
    raw: GufoServeBytes,
    width: i32,
    height: i32,
    fps: f64,
    audio_source: GufoServeBytes,
    output: GufoServeBytes,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> bool {
    guard_or(false, || {
        let writer = Writer::new(set_error, error_ctx)?;
        // SAFETY: as the caller guarantees.
        let (programs, raw, audio_source, output) = unsafe {
            (
                programs.as_ref()?,
                os::path(raw.get()?),
                os::path(audio_source.get()?),
                os::path(output.get()?),
            )
        };
        let sound = Some(&*audio_source).filter(|path: &&Path| !path.as_os_str().is_empty());
        let encoded = ffmpeg::encode(programs, &raw, (width, height), fps, sound, &output);
        Some(writer.accept(encoded))
    })
}

/// Replaces the audio of a video.
///
/// # Safety
/// As `gufo_media_ffmpeg_decode`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_ffmpeg_replace_audio(
    programs: *const GufoMediaPrograms,
    video: GufoServeBytes,
    wav: GufoServeBytes,
    output: GufoServeBytes,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> bool {
    guard_or(false, || {
        let writer = Writer::new(set_error, error_ctx)?;
        // SAFETY: as the caller guarantees.
        let (programs, video, wav, output) = unsafe {
            (
                programs.as_ref()?,
                os::path(video.get()?),
                os::path(wav.get()?),
                os::path(output.get()?),
            )
        };
        Some(writer.accept(ffmpeg::replace_audio(programs, &video, &wav, &output)))
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaRequestOption {
    pub name: GufoServeBytes,
    pub is_path: bool,
}

/// Checks the request options a runner declares.
///
/// # Safety
/// `options` holds `count` options whose names are as `gufo_ffi::input`
/// requires; `set_error` accepts `error_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_check_options(
    options: *const GufoMediaRequestOption,
    count: usize,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> bool {
    guard_or(false, || {
        let writer = Writer::new(set_error, error_ctx)?;
        // SAFETY: as the caller guarantees.
        let options = unsafe { input(options, count) }?
            .iter()
            .map(|option| {
                // SAFETY: as above.
                let name = unsafe { option.name.get() }?;
                Some(RequestOption { name, is_path: option.is_path })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(writer.accept(check_options(&options)))
    })
}

/// Checks what an audio runner declares.
///
/// # Safety
/// `set_error` accepts `error_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_check_audio(
    sample_rate: u32,
    channels: u32,
    plan_only: bool,
    score_output: bool,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> bool {
    guard_or(false, || {
        let writer = Writer::new(set_error, error_ctx)?;
        Some(writer.accept(check_audio(sample_rate, channels, plan_only, score_output)))
    })
}

/// Checks the upscale factors a frame runner declares.
///
/// # Safety
/// `factors` holds `count` integers; `set_error` accepts `error_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_check_factors(
    factors: *const i32,
    count: usize,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> bool {
    guard_or(false, || {
        let writer = Writer::new(set_error, error_ctx)?;
        // SAFETY: as the caller guarantees.
        Some(writer.accept(check_factors(unsafe { input(factors, count) }?)))
    })
}

type OpenFn = unsafe extern "C" fn(
    context: *mut c_void,
    write: GufoServeWriteFn,
    write_ctx: *mut c_void,
) -> c_int;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaLaunch {
    pub model: GufoServeBytes,
    pub ttl_seconds: u64,
    pub subcommand: GufoServeBytes,
    pub capability: GufoServeBytes,
    pub context: *mut c_void,
    pub check_root: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> bool,
    >,
    pub select_provider: Option<OpenFn>,
    pub open_service: Option<OpenFn>,
}

impl GufoMediaLaunch {
    #[allow(unsafe_code)]
    fn open(&self, open: Option<OpenFn>) -> Result<Vec<u8>, OpenError> {
        let open = open.ok_or_else(|| OpenError::Failed(MISSING.to_vec()))?;
        // SAFETY: `gufo_media_launch`'s caller keeps the callback and context
        // valid for the call.
        let (status, text) =
            written(|write, context| unsafe { open(self.context, write, context) });
        match status {
            0 => Ok(text),
            1 => Err(OpenError::Invalid(text)),
            3 => Err(OpenError::NotReady(text)),
            // GUFO_MEDIA_OPEN_FAILED, or a value outside the enum.
            _ => Err(OpenError::Failed(text)),
        }
    }
}

impl MediaHost for GufoMediaLaunch {
    #[allow(unsafe_code)]
    fn check_root(&self) -> Result<(), Vec<u8>> {
        let check_root = self.check_root.ok_or(MISSING)?;
        // SAFETY: as in `open`.
        accepted(|write, context| unsafe { check_root(self.context, write, context) }).map(drop)
    }

    fn select_provider(&self) -> Result<Vec<u8>, OpenError> {
        self.open(self.select_provider)
    }

    fn open_service(&self) -> Result<Vec<u8>, OpenError> {
        self.open(self.open_service)
    }
}

/// Runs the launch of a media subcommand; true when it serves, else
/// `exit_code` holds the status.
///
/// # Safety
/// `host` and `launch` are null or valid with their ranges, callbacks and
/// contexts for the call; `exit_code` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_launch(
    host: *const GufoServeHost,
    launch: *const GufoMediaLaunch,
    exit_code: *mut i32,
) -> bool {
    guard_or(false, || {
        // SAFETY: as the caller guarantees.
        let exit_code = unsafe { exit_code.as_mut() }?;
        *exit_code = Exit::RETHROW.0;
        // SAFETY: as above.
        let (host, launch) = unsafe { (HostRef::from_ptr(host)?, launch.as_ref()?) };
        // SAFETY: as above.
        let (model, subcommand, capability) =
            unsafe { (launch.model.get()?, launch.subcommand.get()?, launch.capability.get()?) };
        let config = LaunchConfig {
            model,
            ttl_seconds: launch.ttl_seconds,
            subcommand: std::str::from_utf8(subcommand).ok()?,
            capability: std::str::from_utf8(capability).ok()?,
        };
        match run_launch(&host, launch, &config) {
            Ok(()) => Some(true),
            Err(exit) => {
                *exit_code = exit.0;
                None
            }
        }
    })
}
