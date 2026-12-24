//! The C interface, `include/gufo/video_jobs.h`: the service behind an
//! opaque handle, and the host's callbacks behind [`Host`].

use crate::host::{Generation, Host, HostFailed, LogLevel, Signals, Telemetry};
use crate::launch::{self, LaunchConfig};
use crate::model::{Output, Parameters};
use crate::os;
use crate::service::{Content, Options, Refusal, Refused, Request, Service};
use crate::snapshot::{Snapshot, Status};
use gufo_ffi::{guard, guard_or, input, try_box};
use gufo_serve_host::{Exit, GufoServeBytes, GufoServeHost, HostRef};
use gufo_video_parameters::GufoVideoParameters;
use std::ffi::c_void;
use std::path::Path;

pub use gufo_ffi::Text as GufoVideoJobsBytes;

/// The service handle.
pub struct GufoVideoJobs {
    service: Service<CHost>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoVideoJobStatus {
    Queued = 0,
    InProgress = 1,
    Completed = 2,
    Failed = 3,
    Cancelled = 4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoVideoJobResult {
    Ok = 0,
    Invalid = 1,
    QueueFull = 2,
    NotFound = 3,
    NotReady = 4,
    IoError = 5,
    Internal = 6,
}

/// The host's answer about a duration, as a raw integer: a value outside
/// the C enum must not become a Rust enum. FAILED, and any value but KNOWN
/// and UNKNOWN, reads as a failure.
pub type GufoVideoJobDuration = i32;
const KNOWN: i32 = 0;
const UNKNOWN: i32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoVideoJobLogLevel {
    Info = 0,
    Error = 1,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoVideoJobSnapshot {
    pub id: GufoVideoJobsBytes,
    pub status: GufoVideoJobStatus,
    pub progress: i32,
    pub created_at: i64,
    pub completed_at: i64,
    pub expires_at: i64,
    pub model: GufoVideoJobsBytes,
    pub size: GufoVideoJobsBytes,
    pub seconds: GufoVideoJobsBytes,
    pub output_format: GufoVideoJobsBytes,
    pub error_code: GufoVideoJobsBytes,
    pub error_message: GufoVideoJobsBytes,
    pub first_frame_sha256: GufoVideoJobsBytes,
    pub last_frame_sha256: GufoVideoJobsBytes,
}

pub type GufoVideoJobsBytesFn =
    unsafe extern "C" fn(context: *mut c_void, data: *const u8, len: usize);
pub type GufoVideoJobSnapshotFn =
    unsafe extern "C" fn(context: *mut c_void, job: *const GufoVideoJobSnapshot);
pub type GufoVideoJobContentFn = unsafe extern "C" fn(
    context: *mut c_void,
    path: GufoVideoJobsBytes,
    media_type: GufoVideoJobsBytes,
    bytes: u64,
);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoVideoJobRequest {
    pub model: GufoVideoJobsBytes,
    pub size: GufoVideoJobsBytes,
    pub seconds: GufoVideoJobsBytes,
    pub output_format: GufoVideoJobsBytes,
    pub parameters: GufoVideoParameters,
    pub seed: u64,
    pub first_frame: GufoVideoJobsBytes,
    pub last_frame: GufoVideoJobsBytes,
    pub accepted: bool,
    pub payload: *mut c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoVideoJobGeneration {
    pub output_path: GufoVideoJobsBytes,
    pub frames_directory: GufoVideoJobsBytes,
    pub first_frame_path: GufoVideoJobsBytes,
    pub last_frame_path: GufoVideoJobsBytes,
    pub progress: Option<
        unsafe extern "C" fn(
            job: *const c_void,
            phase: *const u8,
            phase_len: usize,
            completed: i32,
            total: i32,
        ),
    >,
    pub cancelled: Option<unsafe extern "C" fn(job: *const c_void) -> bool>,
    pub job: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoVideoJobsHost {
    pub context: *mut c_void,
    pub now: Option<unsafe extern "C" fn(context: *mut c_void, now: *mut i64) -> bool>,
    pub new_id: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            write: GufoVideoJobsBytesFn,
            write_ctx: *mut c_void,
        ) -> bool,
    >,
    pub duration_frames: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            seconds: *const u8,
            seconds_len: usize,
            frames: *mut i32,
        ) -> GufoVideoJobDuration,
    >,
    pub parameters_json: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            payload: *mut c_void,
            write: GufoVideoJobsBytesFn,
            write_ctx: *mut c_void,
        ) -> bool,
    >,
    pub generate: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            payload: *mut c_void,
            generation: *const GufoVideoJobGeneration,
            telemetry: GufoVideoJobsBytesFn,
            telemetry_ctx: *mut c_void,
            set_error: GufoVideoJobsBytesFn,
            error_ctx: *mut c_void,
        ) -> bool,
    >,
    pub release: Option<unsafe extern "C" fn(context: *mut c_void, payload: *mut c_void)>,
    pub log: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            level: GufoVideoJobLogLevel,
            text: *const u8,
            len: usize,
            memory: bool,
        ),
    >,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoVideoJobsOptions {
    pub storage_root: GufoVideoJobsBytes,
    pub queue_capacity: usize,
    pub artifact_ttl_seconds: i64,
}

type ReleaseFn = unsafe extern "C" fn(context: *mut c_void, payload: *mut c_void);

/// The host's callbacks, all present.
struct Callbacks {
    now: unsafe extern "C" fn(*mut c_void, *mut i64) -> bool,
    new_id: unsafe extern "C" fn(*mut c_void, GufoVideoJobsBytesFn, *mut c_void) -> bool,
    duration_frames:
        unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut i32) -> GufoVideoJobDuration,
    parameters_json:
        unsafe extern "C" fn(*mut c_void, *mut c_void, GufoVideoJobsBytesFn, *mut c_void) -> bool,
    generate: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const GufoVideoJobGeneration,
        GufoVideoJobsBytesFn,
        *mut c_void,
        GufoVideoJobsBytesFn,
        *mut c_void,
    ) -> bool,
    release: ReleaseFn,
    log: unsafe extern "C" fn(*mut c_void, GufoVideoJobLogLevel, *const u8, usize, bool),
}

struct CHost {
    context: *mut c_void,
    callbacks: Callbacks,
}

#[allow(unsafe_code)]
// SAFETY: the host's contract (video_jobs.h) makes its callbacks callable from
// any thread with its context, for as long as the service lives.
unsafe impl Send for CHost {}
#[allow(unsafe_code)]
// SAFETY: as above; the callbacks are thread-safe.
unsafe impl Sync for CHost {}

/// A job's payload, released to the host when dropped.
struct CPayload {
    payload: *mut c_void,
    context: *mut c_void,
    release: ReleaseFn,
}

#[allow(unsafe_code)]
// SAFETY: the host owns the payload's contents and releases it from any
// thread (video_jobs.h); the service hands it on, never sharing it.
unsafe impl Send for CPayload {}

impl Drop for CPayload {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: the host gave this payload to the service, which releases
        // it once, here.
        unsafe { (self.release)(self.context, self.payload) }
    }
}

/// What a host callback wrote through `collect`.
#[derive(Default)]
struct Collected {
    bytes: Vec<u8>,
    written: bool,
    /// Some bytes were lost: an invalid range, or memory ran out.
    lost: bool,
}

impl Collected {
    fn context(&mut self) -> *mut c_void {
        (&raw mut *self).cast()
    }

    /// The bytes, unless the callback failed (`ok` false), wrote nothing,
    /// or some of them were lost.
    fn result(self, ok: bool) -> Result<Vec<u8>, HostFailed> {
        if ok && self.written && !self.lost { Ok(self.bytes) } else { Err(HostFailed) }
    }
}

/// Appends the bytes a callback writes to the `Collected` behind `context`.
#[allow(unsafe_code)]
unsafe extern "C" fn collect(context: *mut c_void, data: *const u8, len: usize) {
    guard((), || {
        // SAFETY: `context` is the `Collected` a caller below passed.
        let Some(sink) = (unsafe { context.cast::<Collected>().as_mut() }) else { return };
        sink.written = true;
        // Lost until the bytes are in, also when this panics.
        let lost = std::mem::replace(&mut sink.lost, true);
        // SAFETY: the writer supplies `len` readable bytes.
        let Some(bytes) = (unsafe { input(data, len) }) else { return };
        if sink.bytes.try_reserve(bytes.len()).is_ok() {
            sink.bytes.extend_from_slice(bytes);
            sink.lost = lost;
        }
    });
}

/// The signals of the running job behind `job`, a `&dyn Signals`.
///
/// # Safety
/// `job` is the `GufoVideoJobGeneration::job` of a generation still running.
#[allow(unsafe_code)]
unsafe fn signals<'a>(job: *const c_void) -> Option<&'a dyn Signals> {
    // SAFETY: as the caller guarantees; `generate` below set it.
    unsafe { job.cast::<&'a dyn Signals>().as_ref() }.copied()
}

#[allow(unsafe_code)]
unsafe extern "C" fn report_progress(
    job: *const c_void,
    phase: *const u8,
    phase_len: usize,
    completed: i32,
    total: i32,
) {
    guard((), || {
        // SAFETY: the host calls this while the generation runs, with its `job`.
        let Some(signals) = (unsafe { signals(job) }) else { return };
        // SAFETY: the host passes `phase_len` readable bytes.
        let Some(phase) = (unsafe { input(phase, phase_len) }) else { return };
        signals.progress(&String::from_utf8_lossy(phase), completed, total);
    });
}

#[allow(unsafe_code)]
unsafe extern "C" fn report_cancelled(job: *const c_void) -> bool {
    // A broken signal stops the generation.
    guard_or(true, || {
        // SAFETY: the host calls this while the generation runs, with its `job`.
        Some(unsafe { signals(job) }?.cancelled())
    })
}

fn path_bytes(path: Option<&Path>) -> GufoVideoJobsBytes {
    GufoVideoJobsBytes::new(path.map_or(&[][..], os::bytes))
}

impl Host for CHost {
    type Payload = CPayload;

    #[allow(unsafe_code)]
    fn now(&self) -> Result<i64, HostFailed> {
        let mut now = 0;
        // SAFETY: a host callback with its context (see `CHost`), and `now`
        // valid for the call.
        let ok = unsafe { (self.callbacks.now)(self.context, &raw mut now) };
        if ok { Ok(now) } else { Err(HostFailed) }
    }

    #[allow(unsafe_code)]
    fn new_id(&self) -> Result<Vec<u8>, HostFailed> {
        let mut id = Collected::default();
        // SAFETY: as for `now`; `collect` writes into `id`, which outlives
        // the call.
        let ok = unsafe { (self.callbacks.new_id)(self.context, collect, id.context()) };
        id.result(ok)
    }

    #[allow(unsafe_code)]
    fn duration_frames(&self, seconds: &str) -> Result<Option<i32>, HostFailed> {
        let mut frames = 0;
        // SAFETY: as for `now`, with `seconds` and `frames` valid for the call.
        let answer = unsafe {
            (self.callbacks.duration_frames)(
                self.context,
                gufo_ffi::pointer(seconds.as_bytes()),
                seconds.len(),
                &raw mut frames,
            )
        };
        match answer {
            KNOWN => Ok(Some(frames)),
            UNKNOWN => Ok(None),
            _ => Err(HostFailed),
        }
    }

    #[allow(unsafe_code)]
    fn parameters_json(&self, payload: &CPayload) -> Result<Vec<u8>, HostFailed> {
        let mut report = Collected::default();
        // SAFETY: as for `new_id`, with the payload the host gave.
        let ok = unsafe {
            (self.callbacks.parameters_json)(
                self.context,
                payload.payload,
                collect,
                report.context(),
            )
        };
        report.result(ok)
    }

    #[allow(unsafe_code)]
    fn generate(
        &self,
        payload: &mut CPayload,
        generation: &Generation<'_>,
        signals: &dyn Signals,
    ) -> Result<Telemetry, String> {
        let job: &dyn Signals = signals;
        let c_generation = GufoVideoJobGeneration {
            output_path: path_bytes(Some(generation.output_path)),
            frames_directory: path_bytes(generation.frames_directory),
            first_frame_path: path_bytes(generation.first_frame_path),
            last_frame_path: path_bytes(generation.last_frame_path),
            progress: Some(report_progress),
            cancelled: Some(report_cancelled),
            job: (&raw const job).cast(),
        };
        let mut telemetry = Collected::default();
        let mut error = Collected::default();
        // SAFETY: as for `parameters_json`; `c_generation`, the paths and
        // signals it points to, `telemetry` and `error` outlive the call.
        let ok = unsafe {
            (self.callbacks.generate)(
                self.context,
                payload.payload,
                &raw const c_generation,
                collect,
                telemetry.context(),
                collect,
                error.context(),
            )
        };
        if !ok {
            return Err(String::from_utf8_lossy(&error.bytes).into_owned());
        }
        Ok(telemetry.result(true).map_or(Telemetry::Unavailable, Telemetry::Report))
    }

    #[allow(unsafe_code)]
    fn log(&self, level: LogLevel, text: &str, memory: bool) {
        let level = match level {
            LogLevel::Info => GufoVideoJobLogLevel::Info,
            LogLevel::Error => GufoVideoJobLogLevel::Error,
        };
        // SAFETY: as for `now`, with `text` valid for the call.
        unsafe {
            (self.callbacks.log)(
                self.context,
                level,
                gufo_ffi::pointer(text.as_bytes()),
                text.len(),
                memory,
            );
        }
    }
}

impl CHost {
    /// # Safety
    /// `host` is null or valid for the call, its callbacks and context as
    /// video_jobs.h requires.
    #[allow(unsafe_code)]
    unsafe fn from_ptr(host: *const GufoVideoJobsHost) -> Option<Self> {
        // SAFETY: as the caller guarantees; `as_ref` rejects null.
        let host = unsafe { host.as_ref() }?;
        Some(Self {
            context: host.context,
            callbacks: Callbacks {
                now: host.now?,
                new_id: host.new_id?,
                duration_frames: host.duration_frames?,
                parameters_json: host.parameters_json?,
                generate: host.generate?,
                release: host.release?,
                log: host.log?,
            },
        })
    }
}

/// Writes `text` through an optional callback.
#[allow(unsafe_code)]
fn write(callback: Option<GufoVideoJobsBytesFn>, context: *mut c_void, text: &str) {
    if let Some(callback) = callback {
        // SAFETY: the caller's callback and context, valid for the call.
        unsafe { callback(context, gufo_ffi::pointer(text.as_bytes()), text.len()) };
    }
}

fn status(status: Status) -> GufoVideoJobStatus {
    match status {
        Status::Queued => GufoVideoJobStatus::Queued,
        Status::InProgress => GufoVideoJobStatus::InProgress,
        Status::Completed => GufoVideoJobStatus::Completed,
        Status::Failed => GufoVideoJobStatus::Failed,
        Status::Cancelled => GufoVideoJobStatus::Cancelled,
    }
}

/// Reports a job through `on_job`, borrowed for the call.
#[allow(unsafe_code)]
fn report_job(on_job: Option<GufoVideoJobSnapshotFn>, context: *mut c_void, job: &Snapshot) {
    let Some(on_job) = on_job else { return };
    let bytes = |value: &String| GufoVideoJobsBytes::new(value.as_bytes());
    let snapshot = GufoVideoJobSnapshot {
        id: bytes(&job.id),
        status: status(job.status),
        progress: job.progress,
        created_at: job.created_at,
        completed_at: job.completed_at,
        expires_at: job.expires_at,
        model: bytes(&job.model),
        size: bytes(&job.size),
        seconds: bytes(&job.seconds),
        output_format: bytes(&job.output_format),
        error_code: bytes(&job.error_code),
        error_message: bytes(&job.error_message),
        first_frame_sha256: bytes(&job.first_frame_sha256),
        last_frame_sha256: bytes(&job.last_frame_sha256),
    };
    // SAFETY: the caller's callback and context; `snapshot` and the fields
    // it borrows outlive the call.
    unsafe { on_job(context, &raw const snapshot) };
}

/// The result code of a refused call, after writing its message.
fn refusal(
    refused: &Refused,
    set_error: Option<GufoVideoJobsBytesFn>,
    context: *mut c_void,
) -> GufoVideoJobResult {
    write(set_error, context, &refused.message);
    match refused.kind {
        Refusal::Invalid => GufoVideoJobResult::Invalid,
        Refusal::QueueFull => GufoVideoJobResult::QueueFull,
        Refusal::NotFound => GufoVideoJobResult::NotFound,
        Refusal::NotReady => GufoVideoJobResult::NotReady,
        Refusal::IoError => GufoVideoJobResult::IoError,
        Refusal::Internal => GufoVideoJobResult::Internal,
    }
}

/// `bytes` as text; `None` when memory runs out. Invalid UTF-8 reads as U+FFFD
/// alone: no field that holds it names a model, size, duration, format or
/// preset the service accepts.
fn text(bytes: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(bytes).unwrap_or("\u{fffd}");
    let mut owned = String::new();
    owned.try_reserve_exact(text.len()).ok()?;
    owned.push_str(text);
    Some(owned)
}

/// A job for `GufoVideoJobs::create`, besides its prompt and parameters.
#[derive(Debug, Clone, Copy)]
pub struct Job<'a> {
    pub model: &'a [u8],
    pub size: &'a [u8],
    pub seconds: &'a [u8],
    pub output_format: &'a [u8],
    pub seed: u64,
    /// Encoded keyframes; empty when there is none.
    pub first_frame: &'a [u8],
    pub last_frame: &'a [u8],
    /// The provider accepts the parameters, and the prompt has no NUL byte.
    pub accepted: bool,
}

impl GufoVideoJobs {
    fn own(&self, payload: *mut c_void) -> CPayload {
        let host = self.service.host();
        CPayload { payload, context: host.context, release: host.callbacks.release }
    }

    /// Queues a job.
    ///
    /// # Safety
    /// `payload` is one for the host's callbacks. The service owns it from the
    /// call on, and releases it whatever the call returns.
    #[allow(unsafe_code)]
    pub unsafe fn create(
        &self,
        job: &Job<'_>,
        parameters: &gufo_video_parameters::Parameters,
        payload: *mut c_void,
    ) -> Result<Snapshot, Refused> {
        // Owned first, so that it goes back to the host whatever happens.
        let payload = self.own(payload);
        let output = || {
            Some(Output {
                model: text(job.model)?,
                size: text(job.size)?,
                seconds: text(job.seconds)?,
                output_format: text(job.output_format)?,
                parameters: Parameters {
                    preset: text(&parameters.preset)?,
                    frames: parameters.frames,
                    evaluations: parameters.evaluations,
                    internal_width: parameters.internal_width,
                    internal_height: parameters.internal_height,
                    output_width: parameters.output_width,
                    output_height: parameters.output_height,
                    mux: parameters.mux,
                    decode_audio: parameters.decode_audio,
                    selected_frames: parameters.selected_frames.len(),
                    first_selected_frame: parameters.selected_frames.first().copied().unwrap_or(0),
                },
                seed: job.seed,
            })
        };
        let Some(output) = output() else {
            let message = "std::bad_alloc".to_owned();
            return Err(Refused { kind: Refusal::Internal, message });
        };
        let Job { first_frame, last_frame, accepted, .. } = *job;
        self.service.create(Request { output, first_frame, last_frame, accepted, payload })
    }

    pub fn get(&self, id: &[u8]) -> Result<Snapshot, Refused> {
        self.service.get(id)
    }

    /// A completed job's output.
    pub fn content(&self, id: &[u8]) -> Result<Content, Refused> {
        self.service.content(id)
    }

    /// Cancels a job that has not finished, and removes it.
    pub fn delete(&self, id: &[u8]) -> Result<Snapshot, Refused> {
        self.service.delete(id)
    }
}

/// Whether `name` is a MiniMax H3 model name.
///
/// # Safety
/// `name` points to `len` readable bytes, or `len` is 0.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_video_jobs_known_model(name: *const u8, len: usize) -> bool {
    guard_or(false, || {
        // SAFETY: as the caller guarantees.
        let name = unsafe { input(name, len) }?;
        Some(std::str::from_utf8(name).is_ok_and(crate::model::is_h3_model))
    })
}

/// Writes the queued and running job counts, read without the service lock.
/// `false` when `jobs` is null.
///
/// # Safety
/// `jobs` is null or a live service; `queued` and `running` are null or
/// valid for a write.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_video_jobs_counts(
    jobs: *const GufoVideoJobs,
    queued: *mut u64,
    running: *mut u64,
) -> bool {
    guard_or(false, || {
        // SAFETY: as the caller guarantees.
        let jobs = unsafe { jobs.as_ref() }?;
        let (queued_jobs, running_jobs) = jobs.service.counts();
        // SAFETY: as the caller guarantees.
        if let Some(out) = unsafe { queued.as_mut() } {
            *out = queued_jobs as u64;
        }
        // SAFETY: as the caller guarantees.
        if let Some(out) = unsafe { running.as_mut() } {
            *out = running_jobs as u64;
        }
        Some(true)
    })
}

/// Creates the storage directory, recovers its completed jobs and starts the
/// worker; null on failure, with an error through `set_error` unless the
/// failure is internal.
///
/// # Safety
/// `options` and `host` are valid for the call; the host's callbacks and
/// context outlive the service (video_jobs.h); `set_error` is null or valid
/// with `error_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_video_jobs_new(
    options: *const GufoVideoJobsOptions,
    host: *const GufoVideoJobsHost,
    set_error: Option<GufoVideoJobsBytesFn>,
    error_ctx: *mut c_void,
) -> *mut GufoVideoJobs {
    guard(std::ptr::null_mut(), || {
        // SAFETY: as the caller guarantees.
        let (Some(options), Some(host)) =
            (unsafe { options.as_ref() }, unsafe { CHost::from_ptr(host) })
        else {
            return std::ptr::null_mut();
        };
        // SAFETY: as the caller guarantees for `options`.
        let Some(root) = (unsafe { options.storage_root.get() }) else {
            return std::ptr::null_mut();
        };
        let options = Options {
            storage_root: os::path(root),
            queue_capacity: options.queue_capacity,
            artifact_ttl: options.artifact_ttl_seconds,
        };
        match Service::new(options, host) {
            Ok(service) => try_box(GufoVideoJobs { service }),
            Err(message) => {
                write(set_error, error_ctx, &message);
                std::ptr::null_mut()
            }
        }
    })
}

gufo_ffi::export_free! {
    /// Cancels the running job, wipes the queued prompts and waits for the
    /// worker; `handle` comes from `gufo_video_jobs_new`.
    gufo_video_jobs_free(GufoVideoJobs)
}

/// Admits a job; the service owns `request->payload` from the call on.
///
/// # Safety
/// `jobs` is a live service; `request` and its ranges are valid for the
/// call; the callbacks are null or valid with their contexts.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_video_jobs_create(
    jobs: *mut GufoVideoJobs,
    request: *const GufoVideoJobRequest,
    on_job: Option<GufoVideoJobSnapshotFn>,
    job_ctx: *mut c_void,
    set_error: Option<GufoVideoJobsBytesFn>,
    error_ctx: *mut c_void,
) -> GufoVideoJobResult {
    guard_or(GufoVideoJobResult::Internal, || {
        // SAFETY: as the caller guarantees.
        let jobs = unsafe { jobs.as_ref() }?;
        // SAFETY: as the caller guarantees.
        let request = unsafe { request.as_ref() }?;
        // SAFETY: as the caller guarantees for the request's ranges.
        let parts = unsafe {
            || {
                let job = Job {
                    model: request.model.get()?,
                    size: request.size.get()?,
                    seconds: request.seconds.get()?,
                    output_format: request.output_format.get()?,
                    seed: request.seed,
                    first_frame: request.first_frame.get()?,
                    last_frame: request.last_frame.get()?,
                    accepted: request.accepted,
                };
                Some((job, gufo_video_parameters::Parameters::read(&request.parameters)?))
            }
        };
        let Some((job, parameters)) = parts() else {
            drop(jobs.own(request.payload));
            return None;
        };
        // SAFETY: the caller hands over the payload.
        Some(match unsafe { jobs.create(&job, &parameters, request.payload) } {
            Ok(job) => {
                report_job(on_job, job_ctx, &job);
                GufoVideoJobResult::Ok
            }
            Err(refused) => refusal(&refused, set_error, error_ctx),
        })
    })
}

/// A lookup by ID: `call` with the service and the ID.
///
/// # Safety
/// `jobs` is null or a live service; `id` points to `id_len` readable bytes.
#[allow(unsafe_code)]
unsafe fn lookup<T>(
    jobs: *mut GufoVideoJobs,
    id: *const u8,
    id_len: usize,
    call: impl FnOnce(&Service<CHost>, &[u8]) -> T,
) -> Option<T> {
    // SAFETY: as the caller guarantees.
    let jobs = unsafe { jobs.as_ref() }?;
    // SAFETY: as the caller guarantees.
    let id = unsafe { input(id, id_len) }?;
    Some(call(&jobs.service, id))
}

/// A job by ID.
///
/// # Safety
/// `jobs` is a live service; `id` points to `id_len` readable bytes; the
/// callbacks are null or valid with their contexts.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_video_jobs_get(
    jobs: *mut GufoVideoJobs,
    id: *const u8,
    id_len: usize,
    on_job: Option<GufoVideoJobSnapshotFn>,
    job_ctx: *mut c_void,
    set_error: Option<GufoVideoJobsBytesFn>,
    error_ctx: *mut c_void,
) -> GufoVideoJobResult {
    guard_or(GufoVideoJobResult::Internal, || {
        // SAFETY: as the caller guarantees.
        unsafe {
            lookup(jobs, id, id_len, |service, id| match service.get(id) {
                Ok(job) => {
                    report_job(on_job, job_ctx, &job);
                    GufoVideoJobResult::Ok
                }
                Err(refused) => refusal(&refused, set_error, error_ctx),
            })
        }
    })
}

/// A completed job's output.
///
/// # Safety
/// As `gufo_video_jobs_get`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_video_jobs_content(
    jobs: *mut GufoVideoJobs,
    id: *const u8,
    id_len: usize,
    on_content: Option<GufoVideoJobContentFn>,
    content_ctx: *mut c_void,
    set_error: Option<GufoVideoJobsBytesFn>,
    error_ctx: *mut c_void,
) -> GufoVideoJobResult {
    guard_or(GufoVideoJobResult::Internal, || {
        // SAFETY: as the caller guarantees.
        unsafe {
            lookup(jobs, id, id_len, |service, id| match service.content(id) {
                Ok(content) => {
                    if let Some(on_content) = on_content {
                        // SAFETY: the caller's callback and context; the
                        // ranges outlive the call.
                        on_content(
                            content_ctx,
                            GufoVideoJobsBytes::new(os::bytes(&content.path)),
                            GufoVideoJobsBytes::new(content.media_type.as_bytes()),
                            content.bytes,
                        );
                    }
                    GufoVideoJobResult::Ok
                }
                Err(refused) => refusal(&refused, set_error, error_ctx),
            })
        }
    })
}

/// Deletes a job, cancelling it when it runs.
///
/// # Safety
/// As `gufo_video_jobs_get`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_video_jobs_delete(
    jobs: *mut GufoVideoJobs,
    id: *const u8,
    id_len: usize,
    on_job: Option<GufoVideoJobSnapshotFn>,
    job_ctx: *mut c_void,
    set_error: Option<GufoVideoJobsBytesFn>,
    error_ctx: *mut c_void,
) -> GufoVideoJobResult {
    guard_or(GufoVideoJobResult::Internal, || {
        // SAFETY: as the caller guarantees.
        unsafe {
            lookup(jobs, id, id_len, |service, id| match service.delete(id) {
                Ok(job) => {
                    report_job(on_job, job_ctx, &job);
                    GufoVideoJobResult::Ok
                }
                Err(refused) => refusal(&refused, set_error, error_ctx),
            })
        }
    })
}

/// Runs the launch of `gufo serve video`; true when it serves, else
/// `exit_code` holds the status.
///
/// # Safety
/// `host` is null or valid with its callbacks and context for the call, as
/// `model` is; `exit_code` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_video_jobs_launch(
    host: *const GufoServeHost,
    model: GufoServeBytes,
    ttl_seconds: u64,
    exit_code: *mut i32,
) -> bool {
    guard_or(false, || {
        // SAFETY: as the caller guarantees.
        let exit_code = unsafe { exit_code.as_mut() }?;
        *exit_code = Exit::RETHROW.0;
        // SAFETY: as above.
        let (host, model) = unsafe { (HostRef::from_ptr(host)?, model.get()?) };
        match launch::launch(&host, &LaunchConfig { model, ttl_seconds }) {
            Ok(()) => Some(true),
            Err(exit) => {
                *exit_code = exit.0;
                None
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{Collected, collect};

    /// What `collect` gathers from `chunks`, where `None` is a chunk that
    /// does not arrive (null bytes).
    #[allow(unsafe_code)]
    fn collected(chunks: &[Option<&[u8]>]) -> Collected {
        let mut sink = Collected::default();
        for chunk in chunks {
            let (data, len) =
                chunk.map_or((std::ptr::null(), 4), |bytes| (bytes.as_ptr(), bytes.len()));
            // SAFETY: `sink` outlives the call, and `data` is null or has
            // `len` readable bytes.
            unsafe { collect(sink.context(), data, len) };
        }
        sink
    }

    #[test]
    fn collected_bytes_are_whole_or_a_failure() {
        assert_eq!(collected(&[Some(b"ab"), Some(b"c")]).result(true).ok(), Some(b"abc".to_vec()));
        assert!(collected(&[Some(b"ab"), None, Some(b"c")]).result(true).is_err(), "a lost chunk");
        assert!(collected(&[Some(b"ab")]).result(false).is_err(), "a failed callback");
        assert!(collected(&[]).result(true).is_err(), "nothing written");
    }
}
