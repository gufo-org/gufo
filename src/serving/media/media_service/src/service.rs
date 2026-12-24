//! The service of a media server: one loaded model, its jobs, and the images
//! it upscales at once.

use crate::audio::{AudioJob, run_audio};
use crate::check::check;
use crate::ffi::{
    GufoMediaControl, GufoMediaFacts, GufoMediaHost, GufoMediaModel, GufoMediaProgram, checked,
    written,
};
use crate::ffmpeg::{self, Programs};
use crate::frames::{FrameBounds, TargetRate, run_interpolate, run_upscale, upscale_image};
use crate::jobs::{self, NewJob, Refusal, Running, Store};
use crate::launch::{LaunchConfig, MediaHost, OpenError, launch};
use crate::model::{
    Audio, AudioRequest, AudioWork, Capability, Control, Facts, FramesWork, Image, Model,
    ObjectRequest, ObjectWork, OptionValue, Refused,
};
use crate::object::run_object;
use crate::os;
use crate::work::{
    CONTENT, Codec, DecodeOptions, INPUT_VIDEO, Limits, Member, Stop, Task, Turn, VideoInfo,
};
use gufo_ffi::guard;
use gufo_json::{Number, Object, Value};
use gufo_serve_host::{Exit, GufoServeBytes, HostRef, ServedNames};
use std::borrow::Cow;
use std::ffi::c_void;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const INTERNAL: &str = "Rust media service failed internally";

type Options<'a> = &'a [(&'a str, OptionValue<'a>)];

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn number(value: f64) -> Value {
    Number::new(value).map_or(Value::Null, Value::Number)
}

fn text(bytes: &[u8]) -> Value {
    Value::String(String::from_utf8_lossy(bytes).into_owned())
}

/// The checked request of a job, until it runs.
enum Work {
    Audio(AudioJob, AudioWork<'static>),
    Upscale(i32, FramesWork<'static>),
    Interpolate(TargetRate, FramesWork<'static>),
    Object(Vec<u8>, ObjectWork<'static>),
}

/// What the store keeps for a job.
pub struct Payload {
    work: Mutex<Option<Work>>,
    metadata: Mutex<Object>,
}

impl Payload {
    /// The public fields of the job's kind.
    pub fn metadata(&self) -> Object {
        lock(&self.metadata).clone()
    }
}

pub type Job = jobs::Job<Payload>;

struct JobTask<'a> {
    running: &'a Running<'a>,
    payload: &'a Payload,
}

impl Task for JobTask<'_> {
    fn directory(&self) -> &Path {
        self.running.directory
    }
    fn cancelled(&self) -> bool {
        self.running.cancelled()
    }
    fn progress(&self, phase: &str, completed: u64, total: u64) -> bool {
        self.running.progress(phase.as_bytes(), completed, total)
    }
    fn publish(&self, name: &str, media_type: &str) {
        self.running.publish(name.as_bytes(), media_type.as_bytes());
    }
    fn set_error_code(&self, code: &str) {
        self.running.set_error_code(code.as_bytes());
    }
    fn set_metadata(&self, members: &[(&str, Member)]) {
        let mut metadata = lock(&self.payload.metadata);
        for (name, member) in members {
            let value = match member {
                Member::Text(value) => text(value),
                Member::Number(value) => number(*value),
                Member::Json(value) => value.clone(),
            };
            match metadata.get_mut(name) {
                Some(old) => *old = value,
                // Without memory the job lacks a field.
                None => drop(metadata.push((*name).to_owned(), value)),
            }
        }
    }
}

/// Whose turn it is to use the model.
#[derive(Default)]
struct ModelLock {
    held: Mutex<bool>,
    changed: Condvar,
}

/// A job waits as long as it takes. A request stops when its client leaves or
/// the server ends, for a video holds the model for its whole clip.
struct Waiting<'a> {
    model: &'a ModelLock,
    cancelled: Option<&'a (dyn Fn() -> bool + Sync)>,
}

impl Turn for Waiting<'_> {
    fn lock(&self) -> bool {
        let ModelLock { held, changed } = self.model;
        let mut held = lock(held);
        while *held {
            held = if let Some(cancelled) = self.cancelled {
                if cancelled() {
                    return false;
                }
                let waited = changed.wait_timeout(held, Duration::from_millis(10));
                waited.unwrap_or_else(PoisonError::into_inner).0
            } else {
                changed.wait(held).unwrap_or_else(PoisonError::into_inner)
            };
        }
        *held = true;
        true
    }

    fn unlock(&self) {
        *lock(&self.model.held) = false;
        self.model.changed.notify_all();
    }
}

/// The programs of one step, which writes `output`.
struct StepPrograms<'a> {
    host: &'a GufoMediaHost,
    control: &'a GufoMediaControl,
    output: &'a Path,
}

impl StepPrograms<'_> {
    #[allow(unsafe_code)]
    fn run(&self, probe: bool, arguments: &[&[u8]]) -> Result<(i32, Vec<u8>), Stop> {
        let arguments: Vec<_> = arguments.iter().map(|text| GufoServeBytes::new(text)).collect();
        let program = GufoMediaProgram {
            probe,
            arguments: arguments.as_ptr(),
            count: arguments.len(),
            output: GufoServeBytes::new(os::bytes(self.output)),
            control: self.control,
        };
        let mut status = 0;
        let (result, printed) = written(|write, write_ctx| {
            // SAFETY: `GufoMediaService::open` requires valid callbacks, and
            // everything passed outlives the call.
            checked(|set_error, error_ctx| unsafe {
                let (program, status) = (&raw const program, &raw mut status);
                (self.host.run_program)(program, status, write, write_ctx, set_error, error_ctx)
            })
        });
        result.map(|()| (status, printed))
    }
}

impl Programs for StepPrograms<'_> {
    fn ffmpeg(&self, arguments: &[&[u8]]) -> Result<i32, Stop> {
        self.run(false, arguments).map(|(status, _)| status)
    }
    fn ffprobe(&self, arguments: &[&[u8]]) -> Result<Vec<u8>, Stop> {
        self.run(true, arguments).map(|(_, printed)| printed)
    }
}

/// The FFmpeg of one job.
struct Ffmpeg<'a> {
    worker: &'a Worker,
    control: GufoMediaControl,
}

impl Ffmpeg<'_> {
    fn writing<'a>(&'a self, output: &'a Path) -> StepPrograms<'a> {
        StepPrograms { host: &self.worker.host, control: &self.control, output }
    }
}

impl Codec for Ffmpeg<'_> {
    fn limits(&self) -> Limits {
        self.worker.limits
    }
    fn decode(&self, input: &Path, options: &DecodeOptions, raw: &Path) -> Result<VideoInfo, Stop> {
        ffmpeg::decode(&self.writing(raw), input, options, raw)
    }
    fn encode(
        &self,
        raw: &Path,
        size: (i32, i32),
        fps: f64,
        audio_source: Option<&Path>,
        output: &Path,
    ) -> Result<(), Stop> {
        ffmpeg::encode(&self.writing(output), raw, size, fps, audio_source, output)
    }
    fn replace_audio(&self, video: &Path, wav: &Path, output: &Path) -> Result<(), Stop> {
        ffmpeg::replace_audio(&self.writing(output), video, wav, output)
    }
}

/// Runs the jobs of the store.
struct Worker {
    host: GufoMediaHost,
    model: Arc<Model>,
    facts: Facts,
    limits: Limits,
    turn: ModelLock,
}

// SAFETY: media_service.h makes `log` and `run_program`, all that is used of
// the host here, callable from any thread.
#[allow(unsafe_code)]
unsafe impl Send for Worker {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for Worker {}

impl Worker {
    fn work(&self, work: Work, task: &JobTask<'_>) -> Result<(), Stop> {
        let cancelled = || task.running.cancelled();
        let control = Control { cancelled: &cancelled, job: Some(task.running) };
        let codec = Ffmpeg { worker: self, control: control.view() };
        let turn = Waiting { model: &self.turn, cancelled: None };
        let Facts { max_width, max_height, max_times, .. } = self.facts;
        let bounds = FrameBounds { max_width, max_height, max_times };
        match work {
            Work::Audio(job, work) => {
                run_audio(task, &codec, &mut work.controlled(&control), &turn, &job)
            }
            Work::Upscale(factor, work) => {
                let mut work = work.controlled(&control);
                run_upscale(task, &codec, &mut work, &turn, &bounds, factor)
            }
            Work::Interpolate(rate, work) => {
                let mut work = work.controlled(&control);
                run_interpolate(task, &codec, &mut work, &turn, &bounds, &rate)
            }
            Work::Object(format, work) => {
                run_object(task, &mut work.controlled(&control), &turn, &format)
            }
        }
    }
}

impl jobs::Host for Worker {
    type Payload = Payload;

    fn now(&self) -> i64 {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        i64::try_from(now.as_secs()).unwrap_or(0)
    }

    fn run(&self, payload: &Payload, running: &Running<'_>) -> Result<(), Vec<u8>> {
        // Freed when the job ends: it can hold large inputs.
        let work = lock(&payload.work).take();
        let mut result = Err(Stop::Failed(INTERNAL.into()));
        guard((), || {
            if let Some(work) = work {
                result = self.work(work, &JobTask { running, payload });
            }
        });
        result.map_err(Stop::into_reason)
    }

    fn log(&self, warning: bool, line: &[u8]) {
        // SAFETY: as in `StepPrograms::run`.
        #[allow(unsafe_code)]
        unsafe {
            (self.host.log)(warning, GufoServeBytes::new(line));
        }
    }
}

/// The root of the jobs, which belongs to this process: startup removes the
/// jobs under it, so two servers must not share one.
struct RootLock {
    raw: *mut c_void,
    unlock: unsafe extern "C" fn(lock: *mut c_void),
}

// SAFETY: only `drop` uses the lock, on any one thread.
#[allow(unsafe_code)]
unsafe impl Send for RootLock {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for RootLock {}

impl RootLock {
    #[allow(unsafe_code)]
    fn take(host: &GufoMediaHost, root: &Path) -> Result<Self, Vec<u8>> {
        // SAFETY: as in `StepPrograms::run`.
        let (raw, reason) = written(|write, context| unsafe {
            (host.lock_root)(GufoServeBytes::new(os::bytes(root)), write, context)
        });
        if raw.is_null() { Err(reason) } else { Ok(Self { raw, unlock: host.unlock_root }) }
    }
}

impl Drop for RootLock {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: `take` got the lock, and it is given up once.
        unsafe { (self.unlock)(self.raw) }
    }
}

pub struct ServiceOptions {
    pub root: PathBuf,
    pub queue_capacity: usize,
    pub ttl_seconds: i64,
    /// Without a primary name the model's own is used.
    pub names: ServedNames,
    /// For a model without a name.
    pub default_name: Vec<u8>,
    pub limits: Limits,
}

/// The input video of a job.
pub enum Video<'a> {
    None,
    /// An upload.
    Bytes(Cow<'a, [u8]>),
    /// The content of a completed video job.
    Job(&'a [u8]),
}

impl Video<'_> {
    /// An empty upload is none.
    pub fn is_present(&self) -> bool {
        !matches!(self, Self::None) && !matches!(self, Self::Bytes(bytes) if bytes.is_empty())
    }
}

/// A job whose request the model accepted.
pub struct Prepared<'a> {
    prefix: &'static str,
    kind: &'static str,
    video: Video<'a>,
    metadata: Object,
    work: Work,
}

/// A job that was queued.
pub struct Created {
    pub id: Vec<u8>,
    pub created_at: i64,
    pub metadata: Object,
}

/// An upscaled image.
pub struct Upscaled {
    pub width: i32,
    pub height: i32,
    pub png: Vec<u8>,
}

/// Dropping it cancels every job and waits for the running one.
pub struct GufoMediaService {
    // In this order: the jobs end before another server can take the root.
    store: Store<Worker>,
    _root: RootLock,
    names: ServedNames,
}

fn fields(members: impl IntoIterator<Item = (&'static str, Value)>) -> Result<Object, Refused> {
    let mut object = Object::new();
    for (name, value) in members {
        object
            .push(name.to_owned(), value)
            .map_err(|_| Refused::internal(crate::ffi::NO_MEMORY))?;
    }
    Ok(object)
}

fn random_suffix() -> Vec<u8> {
    // Every `RandomState` has keys of its own.
    let random = || RandomState::new().build_hasher().finish();
    let mut suffix = format!("{:016x}{:016x}", random(), random()).into_bytes();
    suffix.truncate(24);
    suffix
}

/// Why the store refused the job `id`, for the client.
fn refused(id: &[u8], refusal: Refusal) -> Refused {
    match refusal {
        Refusal::QueueFull => Refused::new(429, "the media job queue is full", "queue_full"),
        Refusal::Exists => {
            Refused::new(409, [b"job ", id, b" already exists"].concat(), "job_exists")
        }
        Refusal::Stage(reason) => Refused::new(400, reason, "invalid_request"),
        Refusal::Io(reason) => {
            let message = format!("cannot create the job directory: {reason}");
            Refused::new(503, message, "storage_unavailable")
        }
        Refusal::NotFound | Refusal::NotReady => Refused::new(503, "", "storage_unavailable"),
    }
}

impl GufoMediaService {
    /// Opens the model of `host`.
    ///
    /// # Safety
    /// The callbacks of `host`, and those of the model it opens, are valid
    /// until the service is dropped.
    #[allow(unsafe_code)]
    pub unsafe fn open(host: GufoMediaHost, options: ServiceOptions) -> Result<Self, OpenError> {
        type Opened = Option<(Facts, GufoMediaModel)>;
        unsafe extern "C" fn opened(
            out: *mut c_void,
            facts: *const GufoMediaFacts,
            model: *const GufoMediaModel,
        ) {
            // SAFETY: `open` passes an `Opened`, and the callback valid facts
            // and callbacks.
            guard((), || unsafe {
                if let (Some(facts), Some(model)) = (facts.as_ref(), model.as_ref()) {
                    *out.cast::<Opened>() = Facts::read(facts).map(|facts| (facts, *model));
                }
            });
        }
        let mut model: Opened = None;
        // SAFETY: as the caller guarantees.
        let (status, reason) = written(|write, context| unsafe {
            (host.open_model)(host.context, opened, (&raw mut model).cast(), write, context)
        });
        OpenError::check(status, reason)?;
        let Some((facts, model)) = model else { return Err(OpenError::Failed(INTERNAL.into())) };
        check(&facts).map_err(OpenError::Invalid)?;
        let ServiceOptions { root, mut names, limits, .. } = options;
        if names.primary.is_empty() {
            let own = &facts.model_id;
            names.primary = if own.is_empty() { options.default_name } else { own.clone() };
        }
        let lock = RootLock::take(&host, &root).map_err(OpenError::NotReady)?;
        // SAFETY: as the caller guarantees.
        let model = Arc::new(unsafe { Model::new(model) });
        let worker = Worker { host, model, facts, limits, turn: ModelLock::default() };
        let store = Store::new(worker, root, options.queue_capacity, options.ttl_seconds)
            .map_err(|_| OpenError::Failed(b"cannot start the media job store".to_vec()))?;
        Ok(Self { store, _root: lock, names })
    }

    fn model(&self) -> &Arc<Model> {
        &self.store.host().model
    }

    pub fn facts(&self) -> &Facts {
        &self.store.host().facts
    }

    pub fn names(&self) -> &ServedNames {
        &self.names
    }

    pub fn device_lost(&self) -> bool {
        self.model().device_lost()
    }

    /// Decodes an image, or says why it cannot.
    pub fn decode_image(&self, bytes: &[u8]) -> Result<Image, Vec<u8>> {
        self.model().decode_image(bytes)
    }

    /// Decodes audio, or says why it cannot.
    pub fn decode_audio(&self, bytes: &[u8]) -> Result<Audio, Vec<u8>> {
        self.model().decode_audio(bytes)
    }

    /// Checks a request for audio as `format`: wav, `wav_float` or mp4.
    pub fn audio<'v>(
        &self,
        request: &AudioRequest<'_>,
        format: &[u8],
        video: Video<'v>,
    ) -> Result<Prepared<'v>, Refused> {
        let (facts, plan_only) = (self.facts(), request.plan_only);
        let work = self.model().audio(request, video.is_present())?;
        let mut metadata =
            fields([("response_format", text(if plan_only { b"score" } else { format }))])?;
        if let Some(seconds) = request.duration {
            // One more small member; without memory the job lacks it.
            drop(metadata.push("duration".to_owned(), number(seconds)));
        }
        let job = AudioJob {
            video_input: video.is_present(),
            fps: facts.video_fps,
            max_width: facts.video_size.0,
            max_height: facts.video_size.1,
            // An exact-length model follows the video when no duration was
            // asked.
            duration_from_video: request.duration.is_none() && facts.exact_duration,
            plan_only,
            mp4: format == b"mp4",
            float32: format == b"wav_float",
            sample_rate: facts.sample_rate,
            channels: facts.channels,
        };
        let kind = if request.music { "music" } else { "sound_effects" };
        Ok(Prepared { prefix: "audio", kind, video, metadata, work: Work::Audio(job, work) })
    }

    /// Checks a request to scale a video.
    pub fn upscale<'v>(
        &self,
        factor: i32,
        options: Options<'_>,
        video: Video<'v>,
    ) -> Result<Prepared<'v>, Refused> {
        Ok(Prepared {
            prefix: "video",
            kind: "video_upscale",
            video,
            metadata: fields([("scale", number(factor.into()))])?,
            work: Work::Upscale(factor, self.model().frames(None, options)?),
        })
    }

    /// Checks a request for a video of a higher rate: `fps`, or else
    /// `multiplier` times its own.
    pub fn interpolate<'v>(
        &self,
        fps: Option<f64>,
        multiplier: Option<f64>,
        options: Options<'_>,
        video: Video<'v>,
    ) -> Result<Prepared<'v>, Refused> {
        let rate =
            TargetRate { fps: fps.unwrap_or_default(), multiplier: multiplier.unwrap_or_default() };
        let field = if fps.is_some() {
            ("fps", number(rate.fps))
        } else {
            ("multiplier", number(rate.multiplier))
        };
        Ok(Prepared {
            prefix: "video",
            kind: "video_interpolate",
            video,
            metadata: fields([field])?,
            work: Work::Interpolate(rate, self.model().frames(None, options)?),
        })
    }

    /// Checks a request for a 3D object.
    pub fn object(&self, request: &ObjectRequest<'_>) -> Result<Prepared<'static>, Refused> {
        Ok(Prepared {
            prefix: "object",
            kind: "object",
            video: Video::None,
            metadata: fields([("format", text(request.format))])?,
            work: Work::Object(request.format.to_vec(), self.model().object(request)?),
        })
    }

    fn stage(&self, video: &Video<'_>, directory: &Path) -> Result<(), Vec<u8>> {
        let destination = directory.join(INPUT_VIDEO);
        match video {
            Video::None => Ok(()),
            Video::Bytes(bytes) if bytes.is_empty() => Ok(()),
            Video::Bytes(bytes) => std::fs::write(destination, bytes)
                .map_err(|_| b"cannot store the uploaded video".to_vec()),
            Video::Job(id) => match self.file(id, CONTENT) {
                Ok((path, ..)) if std::fs::copy(&path, &destination).is_ok() => Ok(()),
                _ => Err(b"the video_id content is no longer available".to_vec()),
            },
        }
    }

    /// Queues a job. The end of its ID is random when `suffix` is empty.
    pub fn create(&self, job: Prepared<'_>, suffix: &[u8]) -> Result<Created, Refused> {
        let Prepared { prefix, kind, video, metadata, work } = job;
        let random = if suffix.is_empty() { random_suffix() } else { Vec::new() };
        let id = [prefix.as_bytes(), b"_", suffix, &random].concat();
        let new = NewJob {
            id: id.clone(),
            kind: kind.into(),
            model: self.names.primary.clone(),
            payload: Payload { work: Mutex::new(Some(work)), metadata: Mutex::new(metadata) },
        };
        let created = |job: &Job| Created {
            id: job.id.clone(),
            created_at: job.created_at,
            metadata: job.payload.metadata(),
        };
        self.store
            .create(new, |directory| self.stage(&video, directory), created)
            .map_err(|refusal| refused(&id, refusal))
    }

    /// Scales an image once the model is free, unless the request is cancelled
    /// first.
    pub fn upscale_image(
        &self,
        image: &Image,
        factor: i32,
        options: Options<'_>,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<Upscaled, Refused> {
        let control = Control { cancelled, job: None };
        let mut work = self.model().frames(Some(image), options)?.controlled(&control);
        let turn = Waiting { model: &self.store.host().turn, cancelled: Some(cancelled) };
        let size = (image.width, image.height);
        let scaled = upscale_image(&mut work, &turn, size, factor).map_err(|stop| match stop {
            Stop::Raised { reason, is_invalid: true } => {
                Refused::new(400, reason, "invalid_request")
            }
            stop => Refused::internal(stop.into_reason()),
        })?;
        let (width, height) = (scaled.width, scaled.height);
        let png = gufo_png::encode_rgba8(scaled.rgba, width.unsigned_abs(), height.unsigned_abs())
            .map_err(|_| Refused::internal("cannot encode output PNG"))?;
        Ok(Upscaled { width, height, png })
    }

    /// The queued and the running jobs, without waiting for other calls.
    pub fn counts(&self) -> (u64, u64) {
        self.store.counts()
    }

    pub fn get(&self, id: &[u8]) -> Option<Arc<Job>> {
        self.store.get(id)
    }

    /// The path and media type of a file a completed job published.
    pub fn file(&self, id: &[u8], name: &str) -> Result<(PathBuf, Vec<u8>), Refusal> {
        self.store.file(id, name.as_bytes()).map(|(path, media_type, _)| (path, media_type))
    }

    /// Cancels a job and forgets it.
    pub fn delete(&self, id: &[u8]) -> Option<Arc<Job>> {
        self.store.delete(id)
    }

    /// Waits until the job ended, `timeout` passed or `stop` returned true;
    /// `None` once the job is gone.
    pub fn wait(&self, id: &[u8], timeout: Duration, stop: impl Fn() -> bool) -> Option<Arc<Job>> {
        self.store.wait(id, timeout, stop)
    }
}

/// The command line of a server.
pub struct ServeConfig<'a> {
    pub capability: Capability,
    pub model: &'a [u8],
    /// Of the jobs; media-jobs by default.
    pub root: Option<&'a [u8]>,
    /// How long a finished job is kept; an hour by default.
    pub ttl_seconds: Option<u64>,
    pub names: ServedNames,
}

/// Of a server's videos. All pixels are 8 GiB of raw RGBA.
const LIMITS: Limits =
    Limits { max_frames: 3600, max_frame_pixels: 3840 * 2160, max_total_pixels: 2 << 30 };

/// The launch of a server on its C++ host.
struct Launching<'a> {
    host: GufoMediaHost,
    root: PathBuf,
    ttl_seconds: u64,
    names: &'a ServedNames,
}

#[allow(unsafe_code)]
impl MediaHost for Launching<'_> {
    type Service = GufoMediaService;

    fn check_root(&self) -> Result<(), Vec<u8>> {
        RootLock::take(&self.host, &self.root).map(drop)
    }

    fn select_provider(&self) -> Result<Vec<u8>, OpenError> {
        // SAFETY: `serve`'s caller keeps the callbacks valid.
        let (status, text) = written(|write, context| unsafe {
            (self.host.select_provider)(self.host.context, write, context)
        });
        OpenError::check(status, text)
    }

    fn open_service(&self, provider: &[u8]) -> Result<(GufoMediaService, Vec<u8>), OpenError> {
        let options = ServiceOptions {
            root: self.root.clone(),
            queue_capacity: 4,
            ttl_seconds: i64::try_from(self.ttl_seconds).unwrap_or(i64::MAX),
            names: self.names.clone(),
            default_name: provider.to_vec(),
            limits: LIMITS,
        };
        // SAFETY: as above.
        let service = unsafe { GufoMediaService::open(self.host, options) }?;
        let model_id = service.names.primary.clone();
        Ok((service, model_id))
    }
}

/// Loads the model and returns the service to start, or the exit status after
/// the error was reported.
///
/// # Safety
/// The modality of `host` is null or a `GufoMediaHost` whose callbacks are
/// valid until the service is dropped.
#[allow(unsafe_code)]
pub unsafe fn serve(host: &HostRef, config: &ServeConfig<'_>) -> Result<GufoMediaService, Exit> {
    // SAFETY: as the caller guarantees.
    let media = unsafe { host.modality().cast::<GufoMediaHost>().as_ref() };
    let launching = Launching {
        host: *media.ok_or(Exit::RETHROW)?,
        root: os::path(config.root.unwrap_or(b"media-jobs")),
        ttl_seconds: config.ttl_seconds.unwrap_or(3600),
        names: &config.names,
    };
    let (capability, model) = (config.capability, config.model);
    let ttl_seconds = launching.ttl_seconds;
    launch(host, &launching, &LaunchConfig { model, ttl_seconds, capability })
}

#[cfg(test)]
#[path = "scenarios.rs"]
mod scenarios;
