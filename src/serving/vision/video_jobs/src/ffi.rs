//! The C interface, `include/gufo/video_jobs.h`: the service behind an
//! opaque handle, and the callbacks of the model behind [`Host`].

use crate::host::{Generation, Host, HostFailed, LogLevel, Signals, Telemetry};
use crate::launch::{LaunchConfig, launch};
use crate::model::{Output, Parameters};
use crate::os;
use crate::provider::{Provider, Raised};
use crate::service::{Content, INVALID, Options, Refusal, Refused, Request, Service};
use crate::snapshot::Snapshot;
use gufo_ffi::{guard, guard_or, input, try_box};
use gufo_serve_host::{Exit, GufoServeBytes, GufoServeHost, GufoServeWriteFn, HostRef, written};
use gufo_video_parameters::GufoVideoParameters;
use std::borrow::Cow;
use std::ffi::{c_int, c_void};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};

pub use gufo_ffi::Text as GufoVideoJobsBytes;

/// The service, and the names of its model.
pub struct GufoVideoJobs {
    service: Service<CHost>,
    /// Beside the names of MiniMax H3.
    aliases: Vec<Vec<u8>>,
    loras: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoVideoJobLogLevel {
    Info = 0,
    Error = 1,
}

pub type GufoVideoJobsBytesFn =
    unsafe extern "C" fn(context: *mut c_void, data: *const u8, len: usize);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoVideoJobGeneration {
    pub output_path: GufoVideoJobsBytes,
    pub frames_directory: GufoVideoJobsBytes,
    pub first_frame_path: GufoVideoJobsBytes,
    pub last_frame_path: GufoVideoJobsBytes,
    pub reference_paths: *const GufoVideoJobsBytes,
    pub reference_count: usize,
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

pub(crate) type ReadUrlFn = unsafe extern "C" fn(
    url: GufoVideoJobsBytes,
    bytes: GufoVideoJobsBytesFn,
    error: GufoVideoJobsBytesFn,
    out: *mut c_void,
) -> c_int;

pub type GufoVideoParametersFn =
    unsafe extern "C" fn(out: *mut c_void, parameters: *const GufoVideoParameters);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoVideoProvider {
    pub preset: Option<
        unsafe extern "C" fn(
            name: GufoVideoJobsBytes,
            parameters: GufoVideoParametersFn,
            message: GufoVideoJobsBytesFn,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub duration_frames: Option<
        unsafe extern "C" fn(
            seconds: GufoVideoJobsBytes,
            frames: *mut i32,
            message: GufoVideoJobsBytesFn,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub validate: Option<
        unsafe extern "C" fn(
            parameters: *const GufoVideoParameters,
            message: GufoVideoJobsBytesFn,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub read_image_url: Option<ReadUrlFn>,
    pub read_reference_url: Option<ReadUrlFn>,
    pub is_image: Option<unsafe extern "C" fn(bytes: GufoVideoJobsBytes) -> bool>,
    pub payload: Option<
        unsafe extern "C" fn(
            prompt: GufoVideoJobsBytes,
            parameters: *const GufoVideoParameters,
            seed: u64,
            error: GufoVideoJobsBytesFn,
            out: *mut c_void,
        ) -> *mut c_void,
    >,
}

type NowFn = unsafe extern "C" fn(context: *mut c_void, now: *mut i64) -> bool;
type CheckReferencesFn = unsafe extern "C" fn(
    context: *mut c_void,
    payload: *mut c_void,
    paths: *const GufoVideoJobsBytes,
    count: usize,
    seconds: Option<GufoVideoJobsBytesFn>,
    seconds_ctx: *mut c_void,
    message: GufoVideoJobsBytesFn,
    message_ctx: *mut c_void,
) -> c_int;
type NewIdFn = unsafe extern "C" fn(
    context: *mut c_void,
    write: GufoVideoJobsBytesFn,
    write_ctx: *mut c_void,
) -> bool;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoVideoJobsHost {
    pub context: *mut c_void,
    pub provider: GufoVideoProvider,
    pub now: Option<NowFn>,
    pub new_id: Option<NewIdFn>,
    pub parameters_json: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            payload: *mut c_void,
            write: GufoVideoJobsBytesFn,
            write_ctx: *mut c_void,
        ) -> bool,
    >,
    pub check_references: Option<CheckReferencesFn>,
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
    pub device_lost: Option<unsafe extern "C" fn(context: *mut c_void) -> bool>,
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
    pub aliases: *const GufoServeBytes,
    pub aliases_len: usize,
    pub loras: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoVideoHost {
    pub context: *mut c_void,
    pub open_model: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            model: *mut GufoVideoJobsHost,
            write: GufoServeWriteFn,
            write_ctx: *mut c_void,
        ) -> bool,
    >,
}

type ReleaseFn = unsafe extern "C" fn(context: *mut c_void, payload: *mut c_void);

/// The host's callbacks, all present but those of tests.
struct Callbacks {
    now: Option<NowFn>,
    new_id: Option<NewIdFn>,
    parameters_json:
        unsafe extern "C" fn(*mut c_void, *mut c_void, GufoVideoJobsBytesFn, *mut c_void) -> bool,
    check_references: CheckReferencesFn,
    generate: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const GufoVideoJobGeneration,
        GufoVideoJobsBytesFn,
        *mut c_void,
        GufoVideoJobsBytesFn,
        *mut c_void,
    ) -> bool,
    device_lost: unsafe extern "C" fn(*mut c_void) -> bool,
    release: ReleaseFn,
    log: unsafe extern "C" fn(*mut c_void, GufoVideoJobLogLevel, *const u8, usize, bool),
}

struct CHost {
    context: *mut c_void,
    provider: Provider,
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

/// Valid while `paths` are.
fn path_list(paths: &[PathBuf]) -> Vec<GufoVideoJobsBytes> {
    paths.iter().map(|path| path_bytes(Some(path))).collect()
}

fn random_id() -> Vec<u8> {
    let random = || RandomState::new().build_hasher().finish();
    format!("video_{:016x}{:08x}", random(), random() & 0xffff_ffff).into_bytes()
}

impl Host for CHost {
    type Payload = CPayload;

    #[allow(unsafe_code)]
    fn now(&self) -> Result<i64, HostFailed> {
        let Some(call) = self.callbacks.now else { return Ok(os::unix_now()) };
        let mut now = 0;
        // SAFETY: a host callback with its context (see `CHost`), and `now`
        // valid for the call.
        let ok = unsafe { call(self.context, &raw mut now) };
        if ok { Ok(now) } else { Err(HostFailed) }
    }

    #[allow(unsafe_code)]
    fn new_id(&self) -> Result<Vec<u8>, HostFailed> {
        let Some(call) = self.callbacks.new_id else { return Ok(random_id()) };
        let mut id = Collected::default();
        // SAFETY: as for `now`; `collect` writes into `id`, which outlives
        // the call.
        let ok = unsafe { call(self.context, collect, id.context()) };
        id.result(ok)
    }

    fn duration_frames(&self, seconds: &str) -> Result<Option<i32>, HostFailed> {
        let frames = self.provider.duration_frames(seconds.as_bytes()).map_err(|_| HostFailed)?;
        Ok(frames.ok())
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
    fn check_references(
        &self,
        payload: &mut CPayload,
        paths: &[PathBuf],
        seconds: &mut String,
    ) -> Result<Option<String>, HostFailed> {
        let paths = path_list(paths);
        let mut reason = Collected::default();
        let mut length = Collected::default();
        let wanted = seconds.is_empty();
        // SAFETY: as for `parameters_json`; `paths`, `length` and `reason`
        // outlive the call.
        let answer = unsafe {
            (self.callbacks.check_references)(
                self.context,
                payload.payload,
                paths.as_ptr(),
                paths.len(),
                wanted.then_some(collect as GufoVideoJobsBytesFn),
                length.context(),
                collect,
                reason.context(),
            )
        };
        match answer {
            1 if wanted => {
                *seconds = String::from_utf8(length.result(true)?).map_err(|_| HostFailed)?;
                Ok(None)
            }
            1 => Ok(None),
            0 => Ok(Some(String::from_utf8_lossy(&reason.bytes).into_owned())),
            _ => Err(HostFailed),
        }
    }

    #[allow(unsafe_code)]
    fn generate(
        &self,
        payload: &mut CPayload,
        generation: &Generation<'_>,
        signals: &dyn Signals,
    ) -> Result<Telemetry, String> {
        let job: &dyn Signals = signals;
        let references = path_list(generation.reference_paths);
        let c_generation = GufoVideoJobGeneration {
            output_path: path_bytes(Some(generation.output_path)),
            frames_directory: path_bytes(generation.frames_directory),
            first_frame_path: path_bytes(generation.first_frame_path),
            last_frame_path: path_bytes(generation.last_frame_path),
            reference_paths: references.as_ptr(),
            reference_count: references.len(),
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
            // SAFETY: as the caller guarantees.
            provider: unsafe { Provider::new(host.provider) },
            callbacks: Callbacks {
                now: host.now,
                new_id: host.new_id,
                parameters_json: host.parameters_json?,
                check_references: host.check_references?,
                generate: host.generate?,
                device_lost: host.device_lost?,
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
    /// Encoded images, videos and audio files, in the request's order.
    pub references: &'a [Cow<'a, [u8]>],
}

impl GufoVideoJobs {
    fn own(&self, payload: *mut c_void) -> CPayload {
        let host = self.service.host();
        CPayload { payload, context: host.context, release: host.callbacks.release }
    }

    /// Whether a failed job left the device unusable.
    #[allow(unsafe_code)]
    pub fn device_lost(&self) -> bool {
        let host = self.service.host();
        // SAFETY: `from_ptr` requires callbacks valid from any thread while
        // the service lives.
        unsafe { (host.callbacks.device_lost)(host.context) }
    }

    /// What the provider says of a request.
    pub fn provider(&self) -> &Provider {
        &self.service.host().provider
    }

    /// The names beside those of MiniMax H3.
    pub fn aliases(&self) -> &[Vec<u8>] {
        &self.aliases
    }

    /// Whether the model runs with LoRAs, which the Turbo presets need.
    pub fn has_loras(&self) -> bool {
        self.loras
    }

    /// Queued jobs and running jobs (0 or 1).
    pub fn counts(&self) -> (usize, usize) {
        self.service.counts()
    }

    /// Queues a job whose parameters the provider accepts, or says why not.
    pub fn create(
        &self,
        job: &Job<'_>,
        prompt: &[u8],
        parameters: &gufo_video_parameters::Parameters,
    ) -> Result<Result<Snapshot, Refused>, Raised> {
        // Owned first, so that it goes back to the host whatever happens.
        let payload = self.own(self.provider().payload(prompt, parameters, job.seed)?);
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
            return Ok(Err(Refused { kind: Refusal::Internal, message }));
        };
        let Job { first_frame, last_frame, references, .. } = *job;
        let accepted = !prompt.contains(&0);
        let frames = (first_frame, last_frame);
        Ok(self.service.create(Request { output, frames, references, accepted, payload }))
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

/// The names in a C array; `None` for an invalid range.
///
/// # Safety
/// `names` holds `count` ranges, each as `gufo_ffi::input` requires.
#[allow(unsafe_code)]
unsafe fn copied(names: *const GufoServeBytes, count: usize) -> Option<Vec<Vec<u8>>> {
    // SAFETY: as the caller guarantees.
    let names = unsafe { input(names, count) }?;
    // SAFETY: as the caller guarantees, for each range.
    names.iter().map(|name| unsafe { name.get() }.map(<[u8]>::to_vec)).collect()
}

/// Opens the model of a launch and starts its service, or says why not.
///
/// # Safety
/// As for `serve`.
#[allow(unsafe_code)]
unsafe fn open(
    host: &GufoVideoHost,
    options: Options,
    aliases: Vec<Vec<u8>>,
    loras: bool,
) -> Result<GufoVideoJobs, Vec<u8>> {
    let missing = || b"the video model has no callbacks".to_vec();
    let open_model = host.open_model.ok_or_else(missing)?;
    if options.storage_root.as_os_str().is_empty() {
        return Err(INVALID.into());
    }
    let mut model = MaybeUninit::uninit();
    // SAFETY: as the caller guarantees.
    let (opened, reason) =
        written(|write, out| unsafe { open_model(host.context, model.as_mut_ptr(), write, out) });
    if !opened {
        return Err(reason);
    }
    // SAFETY: the callback fills `model` when it succeeds, as `serve` requires.
    let model = unsafe { CHost::from_ptr(model.as_ptr()) }.ok_or_else(missing)?;
    let service = Service::new(options, model).map_err(String::into_bytes)?;
    Ok(GufoVideoJobs { service, aliases, loras })
}

/// Runs the launch of the serve command.
///
/// # Safety
/// The modality of `host` is null or a `GufoVideoHost`, whose callback is
/// valid for the call, and those of its model until the service is dropped,
/// on any thread.
#[allow(unsafe_code)]
pub unsafe fn serve(host: &HostRef, config: LaunchConfig<'_>) -> Result<GufoVideoJobs, Exit> {
    // SAFETY: as the caller guarantees.
    let video = unsafe { host.modality().cast::<GufoVideoHost>().as_ref() }.ok_or(Exit::RETHROW)?;
    let loras = config.loras > 0;
    // SAFETY: as above.
    launch(host, config, |options, aliases| unsafe { open(video, options, aliases, loras) })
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
        // SAFETY: as above.
        let Some(aliases) = (unsafe { copied(options.aliases, options.aliases_len) }) else {
            return std::ptr::null_mut();
        };
        let loras = options.loras;
        let options = Options {
            storage_root: os::path(root),
            queue_capacity: options.queue_capacity,
            artifact_ttl: options.artifact_ttl_seconds,
        };
        match Service::new(options, host) {
            Ok(service) => try_box(GufoVideoJobs { service, aliases, loras }),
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

/// Runs the launch of the serve command; the exit status, and the service
/// unless it ended.
///
/// # Safety
/// As for `serve`; `model`, `root` and `aliases` are valid for the call, and
/// `service` is writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_video_jobs_launch(
    host: *const GufoServeHost,
    model: GufoServeBytes,
    root: GufoServeBytes,
    ttl_seconds: u64,
    aliases: *const GufoServeBytes,
    aliases_len: usize,
    service: *mut *mut GufoVideoJobs,
) -> i32 {
    guard_or(Exit::RETHROW.0, || {
        // SAFETY: as the caller guarantees.
        let (host, service, aliases) =
            unsafe { (HostRef::from_ptr(host)?, service.as_mut()?, copied(aliases, aliases_len)?) };
        // SAFETY: as above.
        let (model, root) = unsafe { (model.get()?, root.get()?) };
        let config = LaunchConfig {
            model,
            root: Some(root),
            ttl_seconds: Some(ttl_seconds),
            aliases,
            loras: 0,
        };
        // SAFETY: as above.
        Some(match unsafe { serve(&host, config) } {
            Ok(started) => {
                *service = try_box(started);
                0
            }
            Err(exit) => exit.0,
        })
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
