//! The work of a job: the runner, the codec and the job reached through C
//! callbacks.

use super::{GufoMediaStatus, Writer, checked, lend};
use crate::audio::{AudioJob, AudioResult, AudioRunner, run_audio};
use crate::frames::{
    Frame, FrameBounds, FrameRunner, Scheduled, TargetRate, run_interpolate, run_upscale,
    upscale_image,
};
use crate::object::{ObjectRunner, run_object};
use crate::os;
use crate::wav::{self, Samples};
use crate::work::{Codec, DecodeOptions, Limits, Member, Stop, Task, Turn, VideoInfo, frame_bytes};
use gufo_ffi::{guard_or, input, output};
use gufo_serve_host::{GufoServeBytes, GufoServeWriteFn};
use std::ffi::{c_int, c_void};
use std::io;
use std::path::{Path, PathBuf};

#[repr(C)]
pub struct GufoMediaMember {
    pub name: GufoServeBytes,
    pub is_number: bool,
    pub number: f64,
    pub text: GufoServeBytes,
}

type AskFn = unsafe extern "C" fn(context: *mut c_void) -> bool;
type TellFn = unsafe extern "C" fn(context: *mut c_void);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaTask {
    pub context: *mut c_void,
    pub directory: GufoServeBytes,
    pub cancelled: Option<AskFn>,
    pub progress: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            phase: GufoServeBytes,
            completed: u64,
            total: u64,
        ) -> bool,
    >,
    pub publish: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            name: GufoServeBytes,
            media_type: GufoServeBytes,
        ),
    >,
    pub set_error_code: Option<unsafe extern "C" fn(context: *mut c_void, code: GufoServeBytes)>,
    pub set_metadata: Option<
        unsafe extern "C" fn(context: *mut c_void, members: *const GufoMediaMember, count: usize),
    >,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoMediaLimits {
    pub max_frames: u64,
    pub max_frame_pixels: u64,
    pub max_total_pixels: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoMediaDecodeOptions {
    pub fps: f64,
    pub max_width: i32,
    pub max_height: i32,
    pub limits: GufoMediaLimits,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoMediaVideoInfo {
    pub width: i32,
    pub height: i32,
    pub fps: f64,
    pub frames: u64,
    pub has_audio: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaCodec {
    pub context: *mut c_void,
    pub limits: GufoMediaLimits,
    pub decode: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            input: GufoServeBytes,
            options: *const GufoMediaDecodeOptions,
            raw: GufoServeBytes,
            info: *mut GufoMediaVideoInfo,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> c_int,
    >,
    pub encode: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            raw: GufoServeBytes,
            width: i32,
            height: i32,
            fps: f64,
            audio_source: GufoServeBytes,
            output: GufoServeBytes,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> c_int,
    >,
    pub replace_audio: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            video: GufoServeBytes,
            wav: GufoServeBytes,
            output: GufoServeBytes,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> c_int,
    >,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaTurn {
    pub context: *mut c_void,
    pub lock: Option<AskFn>,
    pub unlock: Option<TellFn>,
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
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaAudio {
    pub turn: GufoMediaTurn,
    pub video_input: bool,
    pub fps: f64,
    pub max_width: i32,
    pub max_height: i32,
    pub duration_from_video: bool,
    pub plan_only: bool,
    pub mp4: bool,
    pub float32: bool,
    pub sample_rate: u32,
    pub channels: u32,
    pub add_frame:
        Option<unsafe extern "C" fn(context: *mut c_void, width: i32, height: i32) -> *mut u8>,
    pub end_video: Option<unsafe extern "C" fn(context: *mut c_void, fps: f64, frames: usize)>,
    pub set_duration: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            seconds: f64,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> c_int,
    >,
    pub generate: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            result: *mut GufoMediaAudioResult,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> c_int,
    >,
    pub set_telemetry: Option<TellFn>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaFrame {
    pub width: i32,
    pub height: i32,
    pub rgba: GufoServeBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoMediaScheduled {
    pub index: usize,
    pub time: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaFrames {
    pub turn: GufoMediaTurn,
    pub max_width: i32,
    pub max_height: i32,
    pub max_times: i32,
    pub frame:
        Option<unsafe extern "C" fn(context: *mut c_void, width: i32, height: i32) -> *mut u8>,
    pub advance: Option<TellFn>,
    pub prepare: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            width: i32,
            height: i32,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> c_int,
    >,
    pub upscale: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            factor: i32,
            output: *mut GufoMediaFrame,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> c_int,
    >,
    pub interpolate: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            times: *const f32,
            count: usize,
            outputs: *mut *const GufoMediaFrame,
            output_count: *mut usize,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> c_int,
    >,
    pub schedule: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            frames: u64,
            source_fps: f64,
            target_fps: f64,
            entries: *mut *const GufoMediaScheduled,
            count: *mut usize,
        ) -> bool,
    >,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaObjectResult {
    pub data: GufoServeBytes,
    pub has_seed: bool,
    pub seed: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaObject {
    pub turn: GufoMediaTurn,
    pub format: GufoServeBytes,
    pub generate: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            result: *mut GufoMediaObjectResult,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> c_int,
    >,
    pub set_telemetry: Option<TellFn>,
}

// The wrappers below are made only by the exported functions, whose callers
// guarantee that the callbacks accept their contexts for the call. A missing
// callback stops the job as an internal failure.

struct TaskRef<'a> {
    c: &'a GufoMediaTask,
    directory: PathBuf,
}

impl<'a> TaskRef<'a> {
    /// # Safety
    /// `task` is null or valid with its directory, callbacks and context for
    /// the lifetime the caller picks.
    #[allow(unsafe_code)]
    unsafe fn new(task: *const GufoMediaTask) -> Option<Self> {
        // SAFETY: as the caller guarantees.
        let c = unsafe { task.as_ref() }?;
        // SAFETY: as above.
        Some(Self { c, directory: os::path(unsafe { c.directory.get() }?) })
    }
}

#[allow(unsafe_code)]
impl Task for TaskRef<'_> {
    fn directory(&self) -> &Path {
        &self.directory
    }

    fn cancelled(&self) -> bool {
        // SAFETY: `new`'s caller keeps the callback and context valid.
        self.c.cancelled.is_none_or(|cancelled| unsafe { cancelled(self.c.context) })
    }

    fn progress(&self, phase: &str, completed: u64, total: u64) -> bool {
        // SAFETY: as above, with a range that outlives the call.
        self.c.progress.is_some_and(|progress| unsafe {
            progress(self.c.context, lend(phase.as_bytes()), completed, total)
        })
    }

    fn publish(&self, name: &str, media_type: &str) {
        if let Some(publish) = self.c.publish {
            // SAFETY: as above.
            unsafe { publish(self.c.context, lend(name.as_bytes()), lend(media_type.as_bytes())) }
        }
    }

    fn set_error_code(&self, code: &str) {
        if let Some(set_error_code) = self.c.set_error_code {
            // SAFETY: as above.
            unsafe { set_error_code(self.c.context, lend(code.as_bytes())) }
        }
    }

    fn set_metadata(&self, members: &[(&str, Member)]) {
        let members: Vec<GufoMediaMember> = members
            .iter()
            .map(|(name, value)| {
                let (is_number, number, text) = match value {
                    Member::Text(text) => (false, 0.0, lend(text)),
                    Member::Number(number) => (true, *number, GufoServeBytes::EMPTY),
                };
                GufoMediaMember { name: lend(name.as_bytes()), is_number, number, text }
            })
            .collect();
        if let Some(set_metadata) = self.c.set_metadata {
            // SAFETY: as above, with an array that outlives the call.
            unsafe { set_metadata(self.c.context, members.as_ptr(), members.len()) }
        }
    }
}

struct CodecRef<'a>(&'a GufoMediaCodec);

fn limits(c: &GufoMediaLimits) -> Limits {
    Limits {
        max_frames: c.max_frames,
        max_frame_pixels: c.max_frame_pixels,
        max_total_pixels: c.max_total_pixels,
    }
}

impl GufoMediaDecodeOptions {
    pub(super) fn read(&self) -> DecodeOptions {
        DecodeOptions {
            fps: self.fps,
            max_width: self.max_width,
            max_height: self.max_height,
            limits: limits(&self.limits),
        }
    }
}

impl GufoMediaVideoInfo {
    const EMPTY: Self = Self { width: 0, height: 0, fps: 0.0, frames: 0, has_audio: false };

    pub(super) fn new(info: &VideoInfo) -> Self {
        let VideoInfo { width, height, fps, frames, has_audio } = *info;
        Self { width, height, fps, frames, has_audio }
    }
}

#[allow(unsafe_code)]
impl Codec for CodecRef<'_> {
    fn limits(&self) -> Limits {
        limits(&self.0.limits)
    }

    fn decode(&self, input: &Path, options: &DecodeOptions, raw: &Path) -> Result<VideoInfo, Stop> {
        let decode = self.0.decode.ok_or(Stop::Raised)?;
        let options = GufoMediaDecodeOptions {
            fps: options.fps,
            max_width: options.max_width,
            max_height: options.max_height,
            limits: GufoMediaLimits {
                max_frames: options.limits.max_frames,
                max_frame_pixels: options.limits.max_frame_pixels,
                max_total_pixels: options.limits.max_total_pixels,
            },
        };
        let mut info = GufoMediaVideoInfo::EMPTY;
        // SAFETY: the codec's callback and context, valid for the call as
        // are the paths, `options` and `info`.
        checked(|write, context| unsafe {
            decode(
                self.0.context,
                lend(os::bytes(input)),
                &raw const options,
                lend(os::bytes(raw)),
                &raw mut info,
                write,
                context,
            )
        })?;
        let GufoMediaVideoInfo { width, height, fps, frames, has_audio } = info;
        Ok(VideoInfo { width, height, fps, frames, has_audio })
    }

    fn encode(
        &self,
        raw: &Path,
        (width, height): (i32, i32),
        fps: f64,
        audio_source: Option<&Path>,
        output: &Path,
    ) -> Result<(), Stop> {
        let encode = self.0.encode.ok_or(Stop::Raised)?;
        // SAFETY: as for `decode`.
        checked(|write, context| unsafe {
            encode(
                self.0.context,
                lend(os::bytes(raw)),
                width,
                height,
                fps,
                lend(audio_source.map_or(&[], os::bytes)),
                lend(os::bytes(output)),
                write,
                context,
            )
        })
    }

    fn replace_audio(&self, video: &Path, wav: &Path, output: &Path) -> Result<(), Stop> {
        let replace_audio = self.0.replace_audio.ok_or(Stop::Raised)?;
        // SAFETY: as for `decode`.
        checked(|write, context| unsafe {
            replace_audio(
                self.0.context,
                lend(os::bytes(video)),
                lend(os::bytes(wav)),
                lend(os::bytes(output)),
                write,
                context,
            )
        })
    }
}

#[allow(unsafe_code)]
impl Turn for GufoMediaTurn {
    fn lock(&self) -> bool {
        // Without a way to unlock it is never taken.
        // SAFETY: the turn's callback and context, valid for the call.
        self.unlock.and(self.lock).is_some_and(|lock| unsafe { lock(self.context) })
    }

    fn unlock(&self) {
        if let Some(unlock) = self.unlock {
            // SAFETY: as above.
            unsafe { unlock(self.context) }
        }
    }
}

/// The buffer a callback lends for a frame of that size.
///
/// # Safety
/// `data` is null or holds four writable bytes per pixel for the lifetime the
/// caller picks.
#[allow(unsafe_code)]
unsafe fn frame_buffer<'a>(data: *mut u8, width: i32, height: i32) -> Result<&'a mut [u8], Stop> {
    let len = frame_bytes(width, height).ok_or(Stop::Raised)?;
    // SAFETY: as the caller guarantees.
    unsafe { output(data, len) }.ok_or(Stop::Raised)
}

struct AudioRef<'a>(&'a GufoMediaAudio);

/// # Safety
/// The samples are readable for the lifetime the caller picks.
#[allow(unsafe_code)]
unsafe fn samples<'a>(c: &GufoMediaSamples) -> Option<Samples<'a>> {
    // SAFETY: as the caller guarantees.
    let data = unsafe { input(c.data, c.count) }?;
    Some(Samples { data, sample_rate: c.sample_rate, channels: c.channels })
}

#[allow(unsafe_code)]
impl AudioRunner for AudioRef<'_> {
    fn add_frame(&mut self, width: i32, height: i32) -> Result<&mut [u8], Stop> {
        let add_frame = self.0.add_frame.ok_or(Stop::Raised)?;
        // SAFETY: the runner's callback and context; the frame stays until
        // the next callback, which needs this borrow to end.
        unsafe { frame_buffer(add_frame(self.0.turn.context, width, height), width, height) }
    }

    fn end_video(&mut self, fps: f64, frames: usize) {
        if let Some(end_video) = self.0.end_video {
            // SAFETY: as above.
            unsafe { end_video(self.0.turn.context, fps, frames) }
        }
    }

    fn set_duration(&mut self, seconds: f64) -> Result<(), Stop> {
        let set_duration = self.0.set_duration.ok_or(Stop::Raised)?;
        // SAFETY: as above.
        checked(|write, context| unsafe {
            set_duration(self.0.turn.context, seconds, write, context)
        })
    }

    fn generate(&mut self) -> Result<AudioResult<'_>, Stop> {
        let generate = self.0.generate.ok_or(Stop::Raised)?;
        let mut result = GufoMediaAudioResult {
            samples: GufoMediaSamples {
                data: std::ptr::null(),
                count: 0,
                sample_rate: 0,
                channels: 0,
            },
            score: GufoServeBytes::EMPTY,
            score_format: GufoServeBytes::EMPTY,
            truncated: false,
            has_seed: false,
            seed: 0,
        };
        // SAFETY: as above, with `result` valid for the call.
        checked(|write, context| unsafe {
            generate(self.0.turn.context, &raw mut result, write, context)
        })?;
        // SAFETY: the runner keeps its result until the work returns.
        let views =
            unsafe { (samples(&result.samples), result.score.get(), result.score_format.get()) };
        let (Some(samples), Some(score), Some(score_format)) = views else {
            return Err(Stop::Raised);
        };
        let seed = result.has_seed.then_some(result.seed);
        Ok(AudioResult { samples, score, score_format, truncated: result.truncated, seed })
    }

    fn set_telemetry(&mut self) {
        if let Some(set_telemetry) = self.0.set_telemetry {
            // SAFETY: as above.
            unsafe { set_telemetry(self.0.turn.context) }
        }
    }
}

struct FramesRef<'a>(&'a GufoMediaFrames);

impl GufoMediaFrames {
    fn bounds(&self) -> FrameBounds {
        FrameBounds {
            max_width: self.max_width,
            max_height: self.max_height,
            max_times: self.max_times,
        }
    }
}

/// # Safety
/// The frame's bytes are readable for the lifetime the caller picks.
#[allow(unsafe_code)]
unsafe fn frame<'a>(c: &GufoMediaFrame) -> Option<Frame<'a>> {
    // SAFETY: as the caller guarantees.
    Some(Frame { width: c.width, height: c.height, rgba: unsafe { c.rgba.get() }? })
}

#[allow(unsafe_code)]
impl FrameRunner for FramesRef<'_> {
    fn frame(&mut self, width: i32, height: i32) -> Result<&mut [u8], Stop> {
        let frame = self.0.frame.ok_or(Stop::Raised)?;
        // SAFETY: the runner's callback and context; the frame stays until
        // the next callback, which needs this borrow to end.
        unsafe { frame_buffer(frame(self.0.turn.context, width, height), width, height) }
    }

    fn advance(&mut self) {
        if let Some(advance) = self.0.advance {
            // SAFETY: as above.
            unsafe { advance(self.0.turn.context) }
        }
    }

    fn prepare(&mut self, width: i32, height: i32) -> Result<(), Stop> {
        let prepare = self.0.prepare.ok_or(Stop::Raised)?;
        // SAFETY: as above.
        checked(|write, context| unsafe {
            prepare(self.0.turn.context, width, height, write, context)
        })
    }

    fn upscale(&mut self, factor: i32) -> Result<Frame<'_>, Stop> {
        let upscale = self.0.upscale.ok_or(Stop::Raised)?;
        let mut output = GufoMediaFrame { width: 0, height: 0, rgba: GufoServeBytes::EMPTY };
        // SAFETY: as above, with `output` valid for the call.
        checked(|write, context| unsafe {
            upscale(self.0.turn.context, factor, &raw mut output, write, context)
        })?;
        // SAFETY: the frame stays until the next callback, as in `frame`.
        unsafe { frame(&output) }.ok_or(Stop::Raised)
    }

    fn interpolate(&mut self, times: &[f32]) -> Result<Vec<Frame<'_>>, Stop> {
        let interpolate = self.0.interpolate.ok_or(Stop::Raised)?;
        let mut outputs = std::ptr::null();
        let mut count = 0;
        // SAFETY: as above, with the times and both outputs valid for the
        // call.
        checked(|write, context| unsafe {
            interpolate(
                self.0.turn.context,
                times.as_ptr(),
                times.len(),
                &raw mut outputs,
                &raw mut count,
                write,
                context,
            )
        })?;
        // SAFETY: the frames stay until the next callback, as in `frame`.
        unsafe { input(outputs, count) }
            // SAFETY: as above.
            .and_then(|outputs| outputs.iter().map(|output| unsafe { frame(output) }).collect())
            .ok_or(Stop::Raised)
    }

    fn schedule(
        &mut self,
        frames: u64,
        source_fps: f64,
        target: f64,
    ) -> Result<Vec<Scheduled>, Stop> {
        let schedule = self.0.schedule.ok_or(Stop::Raised)?;
        let mut entries = std::ptr::null();
        let mut count = 0;
        // SAFETY: as above, with both outputs valid for the call.
        let made = unsafe {
            schedule(
                self.0.turn.context,
                frames,
                source_fps,
                target,
                &raw mut entries,
                &raw mut count,
            )
        };
        if !made {
            return Err(Stop::Raised);
        }
        // SAFETY: the entries stay until the next callback.
        let entries: &[GufoMediaScheduled] =
            unsafe { input(entries, count) }.ok_or(Stop::Raised)?;
        Ok(entries
            .iter()
            .map(|&GufoMediaScheduled { index, time }| Scheduled { index, time })
            .collect())
    }
}

struct ObjectRef<'a>(&'a GufoMediaObject);

#[allow(unsafe_code)]
impl ObjectRunner for ObjectRef<'_> {
    fn generate(&mut self) -> Result<(&[u8], Option<u64>), Stop> {
        let generate = self.0.generate.ok_or(Stop::Raised)?;
        let mut result =
            GufoMediaObjectResult { data: GufoServeBytes::EMPTY, has_seed: false, seed: 0 };
        // SAFETY: the runner's callback and context, with `result` valid for
        // the call.
        checked(|write, context| unsafe {
            generate(self.0.turn.context, &raw mut result, write, context)
        })?;
        // SAFETY: the runner keeps its result until the work returns.
        let data = unsafe { result.data.get() }.ok_or(Stop::Raised)?;
        Ok((data, result.has_seed.then_some(result.seed)))
    }

    fn set_telemetry(&mut self) {
        if let Some(set_telemetry) = self.0.set_telemetry {
            // SAFETY: as above.
            unsafe { set_telemetry(self.0.turn.context) }
        }
    }
}

/// Runs an audio job.
///
/// # Safety
/// `task`, `codec` and `audio` are null or valid with their ranges, callbacks
/// and contexts for the call; `set_error` accepts `error_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_run_audio(
    task: *const GufoMediaTask,
    codec: *const GufoMediaCodec,
    audio: *const GufoMediaAudio,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> GufoMediaStatus {
    guard_or(GufoMediaStatus::Raised, || {
        let writer = Writer::new(set_error, error_ctx)?;
        // SAFETY: as the caller guarantees.
        let (task, codec, audio) =
            unsafe { (TaskRef::new(task)?, codec.as_ref()?, audio.as_ref()?) };
        let job = AudioJob {
            video_input: audio.video_input,
            fps: audio.fps,
            max_width: audio.max_width,
            max_height: audio.max_height,
            duration_from_video: audio.duration_from_video,
            plan_only: audio.plan_only,
            mp4: audio.mp4,
            float32: audio.float32,
            sample_rate: audio.sample_rate,
            channels: audio.channels,
        };
        let mut runner = AudioRef(audio);
        Some(writer.status(run_audio(&task, &CodecRef(codec), &mut runner, &audio.turn, &job)))
    })
}

/// Upscales the staged video.
///
/// # Safety
/// As `gufo_media_run_audio`, for `frames`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_run_upscale(
    task: *const GufoMediaTask,
    codec: *const GufoMediaCodec,
    frames: *const GufoMediaFrames,
    factor: i32,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> GufoMediaStatus {
    guard_or(GufoMediaStatus::Raised, || {
        let writer = Writer::new(set_error, error_ctx)?;
        // SAFETY: as the caller guarantees.
        let (task, codec, frames) =
            unsafe { (TaskRef::new(task)?, codec.as_ref()?, frames.as_ref()?) };
        let (mut runner, bounds) = (FramesRef(frames), frames.bounds());
        let codec = CodecRef(codec);
        Some(writer.status(run_upscale(&task, &codec, &mut runner, &frames.turn, &bounds, factor)))
    })
}

/// Raises the frame rate of the staged video.
///
/// # Safety
/// As `gufo_media_run_audio`, for `frames`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_run_interpolate(
    task: *const GufoMediaTask,
    codec: *const GufoMediaCodec,
    frames: *const GufoMediaFrames,
    fps: f64,
    multiplier: f64,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> GufoMediaStatus {
    guard_or(GufoMediaStatus::Raised, || {
        let writer = Writer::new(set_error, error_ctx)?;
        // SAFETY: as the caller guarantees.
        let (task, codec, frames) =
            unsafe { (TaskRef::new(task)?, codec.as_ref()?, frames.as_ref()?) };
        let (mut runner, bounds) = (FramesRef(frames), frames.bounds());
        let (codec, rate) = (CodecRef(codec), TargetRate { fps, multiplier });
        Some(writer.status(run_interpolate(
            &task,
            &codec,
            &mut runner,
            &frames.turn,
            &bounds,
            &rate,
        )))
    })
}

/// Runs an object job.
///
/// # Safety
/// As `gufo_media_run_audio`, for `object`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_run_object(
    task: *const GufoMediaTask,
    object: *const GufoMediaObject,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> GufoMediaStatus {
    guard_or(GufoMediaStatus::Raised, || {
        let writer = Writer::new(set_error, error_ctx)?;
        // SAFETY: as the caller guarantees.
        let (task, object) = unsafe { (TaskRef::new(task)?, object.as_ref()?) };
        // SAFETY: as above.
        let format = unsafe { object.format.get() }?;
        Some(writer.status(run_object(&task, &mut ObjectRef(object), &object.turn, format)))
    })
}

/// Scales the current frame of `frames`.
///
/// # Safety
/// As `gufo_media_run_audio`, for `frames`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_upscale_image(
    frames: *const GufoMediaFrames,
    width: i32,
    height: i32,
    factor: i32,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> GufoMediaStatus {
    guard_or(GufoMediaStatus::Raised, || {
        let writer = Writer::new(set_error, error_ctx)?;
        // SAFETY: as the caller guarantees.
        let frames = unsafe { frames.as_ref() }?;
        let mut runner = FramesRef(frames);
        Some(writer.status(upscale_image(&mut runner, &frames.turn, (width, height), factor)))
    })
}

impl io::Write for Writer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.put(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Writes a WAVE file.
///
/// # Safety
/// `samples` is null or readable with its data; `write` accepts `write_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_encode_wav(
    samples: *const GufoMediaSamples,
    float32: bool,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> bool {
    guard_or(false, || {
        let mut writer = Writer::new(write, write_ctx)?;
        // SAFETY: as the caller guarantees.
        let samples = unsafe { self::samples(samples.as_ref()?) }?;
        Some(wav::write(&mut writer, &samples, float32).is_ok())
    })
}
