//! The job store behind an opaque handle.

use super::{Writer, accepted, lend};
use crate::jobs::{Host, Job, NewJob, Record, Refusal, Running, Status, Store};
use crate::os;
use gufo_ffi::{export_free, guard, guard_or, try_box};
use gufo_serve_host::{GufoServeBytes, GufoServeWriteFn};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoMediaJobStatus {
    Queued = 0,
    InProgress = 1,
    Completed = 2,
    Failed = 3,
    Cancelled = 4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoMediaJobResult {
    Ok = 0,
    QueueFull = 1,
    NotFound = 2,
    NotReady = 3,
    Exists = 4,
    StageFailed = 5,
    IoError = 6,
    Internal = 7,
}

#[repr(C)]
pub struct GufoMediaJobFile {
    pub name: GufoServeBytes,
    pub media_type: GufoServeBytes,
}

#[repr(C)]
pub struct GufoMediaJob {
    pub id: GufoServeBytes,
    pub kind: GufoServeBytes,
    pub model: GufoServeBytes,
    pub status: GufoMediaJobStatus,
    pub created_at: i64,
    pub completed_at: i64,
    pub expires_at: i64,
    pub phase: GufoServeBytes,
    pub completed: u64,
    pub total: u64,
    pub error_code: GufoServeBytes,
    pub error_message: GufoServeBytes,
    pub files: *const GufoMediaJobFile,
    pub file_count: usize,
    pub payload: *mut c_void,
}

#[repr(C)]
pub struct GufoMediaJobRun {
    pub directory: GufoServeBytes,
    pub job: *const c_void,
    pub cancelled: Option<unsafe extern "C" fn(job: *const c_void) -> bool>,
    pub progress: Option<
        unsafe extern "C" fn(
            job: *const c_void,
            phase: GufoServeBytes,
            completed: u64,
            total: u64,
        ) -> bool,
    >,
    pub publish: Option<
        unsafe extern "C" fn(job: *const c_void, name: GufoServeBytes, media_type: GufoServeBytes),
    >,
    pub set_error_code: Option<unsafe extern "C" fn(job: *const c_void, code: GufoServeBytes)>,
}

type NowFn = unsafe extern "C" fn(context: *mut c_void) -> i64;
type RunFn = unsafe extern "C" fn(
    context: *mut c_void,
    payload: *mut c_void,
    run: *const GufoMediaJobRun,
    set_error: GufoServeWriteFn,
    error_ctx: *mut c_void,
) -> bool;
type ReleaseFn = unsafe extern "C" fn(context: *mut c_void, payload: *mut c_void);
type LogFn = unsafe extern "C" fn(context: *mut c_void, warning: bool, text: GufoServeBytes);
type MetadataFn = unsafe extern "C" fn(
    context: *mut c_void,
    payload: *mut c_void,
    write: GufoServeWriteFn,
    write_ctx: *mut c_void,
) -> bool;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaJobsHost {
    pub context: *mut c_void,
    pub now: Option<NowFn>,
    pub run: Option<RunFn>,
    pub release: Option<ReleaseFn>,
    pub log: Option<LogFn>,
    pub metadata: Option<MetadataFn>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaJobsOptions {
    pub root: GufoServeBytes,
    pub queue_capacity: usize,
    pub ttl_seconds: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMediaJobRequest {
    pub id: GufoServeBytes,
    pub kind: GufoServeBytes,
    pub model: GufoServeBytes,
    pub payload: *mut c_void,
    pub stage_context: *mut c_void,
    pub stage: Option<
        unsafe extern "C" fn(
            stage_context: *mut c_void,
            directory: GufoServeBytes,
            set_error: GufoServeWriteFn,
            error_ctx: *mut c_void,
        ) -> bool,
    >,
}

pub type GufoMediaJobFn = unsafe extern "C" fn(context: *mut c_void, job: *const GufoMediaJob);
pub type GufoMediaJobFileFn = unsafe extern "C" fn(
    context: *mut c_void,
    path: GufoServeBytes,
    media_type: GufoServeBytes,
    bytes: u64,
);

/// The host with its callbacks, all present.
struct HostRef {
    context: *mut c_void,
    now: NowFn,
    run: RunFn,
    release: ReleaseFn,
    log: LogFn,
    metadata: MetadataFn,
}

#[allow(unsafe_code)]
// SAFETY: media_service.h makes the callbacks callable from any thread with
// the context, for as long as the store lives.
unsafe impl Send for HostRef {}
#[allow(unsafe_code)]
// SAFETY: as above.
unsafe impl Sync for HostRef {}

/// A job's payload, released to the host when dropped.
struct Payload {
    payload: *mut c_void,
    context: *mut c_void,
    release: ReleaseFn,
}

#[allow(unsafe_code)]
// SAFETY: this side never looks into the payload; the host uses and releases
// it from any thread.
unsafe impl Send for Payload {}
#[allow(unsafe_code)]
// SAFETY: as above.
unsafe impl Sync for Payload {}

impl Drop for Payload {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: the host gave the payload to the store, which releases it
        // once, here.
        unsafe { (self.release)(self.context, self.payload) }
    }
}

/// The running job behind `job`.
///
/// # Safety
/// `job` is the `GufoMediaJobRun::job` of a `run` call that has not returned.
#[allow(unsafe_code)]
unsafe fn running<'a>(job: *const c_void) -> Option<&'a Running<'a>> {
    // SAFETY: as the caller guarantees; `HostRef::run` set it.
    unsafe { job.cast::<Running<'a>>().as_ref() }
}

#[allow(unsafe_code)]
unsafe extern "C" fn cancelled(job: *const c_void) -> bool {
    // A broken signal stops the job.
    // SAFETY: the host calls this during `run`, with its `job`.
    guard_or(true, || Some(unsafe { running(job) }?.cancelled()))
}

#[allow(unsafe_code)]
unsafe extern "C" fn progress(
    job: *const c_void,
    phase: GufoServeBytes,
    completed: u64,
    total: u64,
) -> bool {
    guard_or(false, || {
        // SAFETY: as for `cancelled`, with a readable phase.
        let (job, phase) = unsafe { (running(job)?, phase.get()?) };
        Some(job.progress(phase, completed, total))
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn publish(job: *const c_void, name: GufoServeBytes, media_type: GufoServeBytes) {
    guard((), || {
        // SAFETY: as for `cancelled`, with readable texts.
        let (job, name, media_type) = unsafe { (running(job), name.get(), media_type.get()) };
        if let (Some(job), Some(name), Some(media_type)) = (job, name, media_type) {
            job.publish(name, media_type);
        }
    });
}

#[allow(unsafe_code)]
unsafe extern "C" fn set_error_code(job: *const c_void, code: GufoServeBytes) {
    guard((), || {
        // SAFETY: as for `cancelled`, with a readable code.
        if let (Some(job), Some(code)) = unsafe { (running(job), code.get()) } {
            job.set_error_code(code);
        }
    });
}

impl Host for HostRef {
    type Payload = Payload;

    #[allow(unsafe_code)]
    fn now(&self) -> i64 {
        // SAFETY: a callback of the host with its context.
        unsafe { (self.now)(self.context) }
    }

    #[allow(unsafe_code)]
    fn run(&self, payload: &Payload, run: &Running<'_>) -> Result<(), Vec<u8>> {
        let view = GufoMediaJobRun {
            directory: lend(os::bytes(run.directory)),
            job: (&raw const *run).cast(),
            cancelled: Some(cancelled),
            progress: Some(progress),
            publish: Some(publish),
            set_error_code: Some(set_error_code),
        };
        // SAFETY: as for `now`, with the host's payload; `view` and what it
        // points to outlive the call.
        accepted(|write, context| unsafe {
            (self.run)(self.context, payload.payload, &raw const view, write, context)
        })
        .map(drop)
    }

    #[allow(unsafe_code)]
    fn log(&self, warning: bool, text: &[u8]) {
        // SAFETY: as for `now`, with a text that outlives the call.
        unsafe { (self.log)(self.context, warning, lend(text)) }
    }
}

/// The store behind the C handle.
pub struct GufoMediaJobs(Store<HostRef>);

/// A job of the store, for the routes in Rust.
pub struct JobView<'a> {
    host: &'a HostRef,
    job: Arc<Job<Payload>>,
}

impl JobView<'_> {
    pub fn id(&self) -> &[u8] {
        &self.job.id
    }

    pub fn kind(&self) -> &[u8] {
        &self.job.kind
    }

    pub fn model(&self) -> &[u8] {
        &self.job.model
    }

    /// Unix seconds.
    pub fn created_at(&self) -> i64 {
        self.job.created_at
    }

    /// The part that changes, as it is now.
    pub fn record(&self) -> Record {
        self.job.record().clone()
    }

    /// The kind's own public fields, a JSON object, or why there are none.
    pub fn metadata(&self) -> Result<Vec<u8>, Vec<u8>> {
        let (host, payload) = (self.host, self.job.payload.payload);
        // SAFETY: the host's callback and context; the job keeps its payload.
        #[allow(unsafe_code)]
        accepted(|write, context| unsafe { (host.metadata)(host.context, payload, write, context) })
    }
}

impl GufoMediaJobs {
    fn view(&self, job: Option<Arc<Job<Payload>>>) -> Option<JobView<'_>> {
        job.map(|job| JobView { host: self.0.host(), job })
    }

    pub fn get(&self, id: &[u8]) -> Option<JobView<'_>> {
        self.view(self.0.get(id))
    }

    /// The path and media type of a file that a completed job published.
    pub fn file(&self, id: &[u8], name: &[u8]) -> Result<(PathBuf, Vec<u8>), Refusal> {
        self.0.file(id, name).map(|(path, media_type, _)| (path, media_type))
    }

    /// Forgets the job and cancels it.
    pub fn delete(&self, id: &[u8]) -> Option<JobView<'_>> {
        self.view(self.0.delete(id))
    }

    /// Waits until the job ended, `timeout` passed or `stop` returned true;
    /// `None` once the job is gone.
    pub fn wait(
        &self,
        id: &[u8],
        timeout: Duration,
        stop: impl Fn() -> bool,
    ) -> Option<JobView<'_>> {
        self.view(self.0.wait(id, timeout, stop))
    }
}

/// Reports a job, borrowed for the call.
#[allow(unsafe_code)]
fn report(emit: Option<GufoMediaJobFn>, context: *mut c_void, job: &Job<Payload>) {
    let Some(emit) = emit else { return };
    let record = job.record();
    let files: Vec<GufoMediaJobFile> = record
        .files
        .iter()
        .map(|(name, media_type)| GufoMediaJobFile {
            name: lend(name),
            media_type: lend(media_type),
        })
        .collect();
    let view = GufoMediaJob {
        id: lend(&job.id),
        kind: lend(&job.kind),
        model: lend(&job.model),
        status: match record.status {
            Status::Queued => GufoMediaJobStatus::Queued,
            Status::InProgress => GufoMediaJobStatus::InProgress,
            Status::Completed => GufoMediaJobStatus::Completed,
            Status::Failed => GufoMediaJobStatus::Failed,
            Status::Cancelled => GufoMediaJobStatus::Cancelled,
        },
        created_at: job.created_at,
        completed_at: record.completed_at,
        expires_at: record.expires_at,
        phase: lend(&record.phase),
        completed: record.completed,
        total: record.total,
        error_code: lend(&record.error_code),
        error_message: lend(&record.error_message),
        files: files.as_ptr(),
        file_count: files.len(),
        payload: job.payload.payload,
    };
    // SAFETY: the caller's callback and context; `view` and what it borrows
    // outlive the call.
    unsafe { emit(context, &raw const view) }
}

fn found(
    emit: Option<GufoMediaJobFn>,
    context: *mut c_void,
    job: Option<Arc<Job<Payload>>>,
) -> GufoMediaJobResult {
    match job {
        Some(job) => {
            report(emit, context, &job);
            GufoMediaJobResult::Ok
        }
        None => GufoMediaJobResult::NotFound,
    }
}

/// Starts a store; null on failure.
///
/// # Safety
/// `options` and `host` are null or readable, the root as `gufo_ffi::input`
/// requires, and the callbacks accept the context from any thread until the
/// store is freed.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_jobs_new(
    options: *const GufoMediaJobsOptions,
    host: *const GufoMediaJobsHost,
) -> *mut GufoMediaJobs {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: as the caller guarantees.
        let (options, host) = unsafe { (options.as_ref()?, host.as_ref()?) };
        // SAFETY: as above.
        let root = os::path(unsafe { options.root.get() }?);
        let host = HostRef {
            context: host.context,
            now: host.now?,
            run: host.run?,
            release: host.release?,
            log: host.log?,
            metadata: host.metadata?,
        };
        let store = Store::new(host, root, options.queue_capacity, options.ttl_seconds).ok()?;
        Some(try_box(GufoMediaJobs(store)))
    })
}

export_free! {
    /// Cancels every job, waits for the running one and frees the store.
    gufo_media_jobs_free(GufoMediaJobs)
}

/// Queues a job.
///
/// # Safety
/// `jobs` is null or live, `request` null or readable with its ranges and
/// callback. The store owns the payload unless `jobs` or `request` is null.
/// `emit` accepts `emit_ctx` and `set_error` accepts `error_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_jobs_create(
    jobs: *mut GufoMediaJobs,
    request: *const GufoMediaJobRequest,
    emit: Option<GufoMediaJobFn>,
    emit_ctx: *mut c_void,
    set_error: Option<GufoServeWriteFn>,
    error_ctx: *mut c_void,
) -> GufoMediaJobResult {
    guard_or(GufoMediaJobResult::Internal, || {
        // SAFETY: as the caller guarantees.
        let (GufoMediaJobs(store), request) = unsafe { (jobs.as_ref()?, request.as_ref()?) };
        let host = store.host();
        // First, so every way out releases it.
        let payload =
            Payload { payload: request.payload, context: host.context, release: host.release };
        let writer = Writer::new(set_error, error_ctx)?;
        // SAFETY: as above.
        let (id, kind, model) =
            unsafe { (request.id.get()?, request.kind.get()?, request.model.get()?) };
        let job = NewJob { id: id.to_vec(), kind: kind.to_vec(), model: model.to_vec(), payload };
        let stage = |directory: &Path| match request.stage {
            None => Ok(()),
            // SAFETY: the caller's callback and context, with a path that
            // outlives the call.
            Some(stage) => accepted(|write, context| unsafe {
                stage(request.stage_context, lend(os::bytes(directory)), write, context)
            })
            .map(drop),
        };
        let refused = store.create(job, stage, |job| report(emit, emit_ctx, job));
        let (result, reason) = match refused {
            Ok(()) => return Some(GufoMediaJobResult::Ok),
            Err(Refusal::QueueFull) => {
                (GufoMediaJobResult::QueueFull, b"the media job queue is full".to_vec())
            }
            Err(Refusal::Exists) => {
                (GufoMediaJobResult::Exists, [b"job ", id, b" already exists"].concat())
            }
            Err(Refusal::Stage(reason)) => (GufoMediaJobResult::StageFailed, reason),
            Err(Refusal::Io(reason)) => (
                GufoMediaJobResult::IoError,
                format!("cannot create the job directory: {reason}").into_bytes(),
            ),
            Err(Refusal::NotFound | Refusal::NotReady) => return None,
        };
        writer.put(&reason);
        Some(result)
    })
}

/// Reports a job.
///
/// # Safety
/// `jobs` is null or live, `id` as `gufo_ffi::input` requires, and `emit`
/// accepts `emit_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_jobs_get(
    jobs: *mut GufoMediaJobs,
    id: GufoServeBytes,
    emit: Option<GufoMediaJobFn>,
    emit_ctx: *mut c_void,
) -> GufoMediaJobResult {
    guard_or(GufoMediaJobResult::Internal, || {
        // SAFETY: as the caller guarantees.
        let (GufoMediaJobs(store), id) = unsafe { (jobs.as_ref()?, id.get()?) };
        Some(found(emit, emit_ctx, store.get(id)))
    })
}

/// Reports a file of a completed job.
///
/// # Safety
/// As `gufo_media_jobs_get`, for `name` as well.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_jobs_file(
    jobs: *mut GufoMediaJobs,
    id: GufoServeBytes,
    name: GufoServeBytes,
    emit: Option<GufoMediaJobFileFn>,
    emit_ctx: *mut c_void,
) -> GufoMediaJobResult {
    guard_or(GufoMediaJobResult::Internal, || {
        // SAFETY: as the caller guarantees.
        let (GufoMediaJobs(store), id, name) = unsafe { (jobs.as_ref()?, id.get()?, name.get()?) };
        Some(match store.file(id, name) {
            Ok((path, media_type, bytes)) => {
                // SAFETY: as above, with ranges that outlive the call.
                unsafe { emit?(emit_ctx, lend(os::bytes(&path)), lend(&media_type), bytes) };
                GufoMediaJobResult::Ok
            }
            Err(Refusal::NotFound) => GufoMediaJobResult::NotFound,
            Err(Refusal::NotReady) => GufoMediaJobResult::NotReady,
            Err(_) => GufoMediaJobResult::IoError,
        })
    })
}

/// Forgets a job and cancels it.
///
/// # Safety
/// As `gufo_media_jobs_get`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_jobs_delete(
    jobs: *mut GufoMediaJobs,
    id: GufoServeBytes,
    emit: Option<GufoMediaJobFn>,
    emit_ctx: *mut c_void,
) -> GufoMediaJobResult {
    guard_or(GufoMediaJobResult::Internal, || {
        // SAFETY: as the caller guarantees.
        let (GufoMediaJobs(store), id) = unsafe { (jobs.as_ref()?, id.get()?) };
        Some(found(emit, emit_ctx, store.delete(id)))
    })
}

/// Waits for a job to end.
///
/// # Safety
/// As `gufo_media_jobs_get`; `stop` is null or accepts `stop_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_jobs_wait(
    jobs: *mut GufoMediaJobs,
    id: GufoServeBytes,
    timeout_ms: u64,
    stop_ctx: *mut c_void,
    stop: Option<unsafe extern "C" fn(stop_ctx: *mut c_void) -> bool>,
    emit: Option<GufoMediaJobFn>,
    emit_ctx: *mut c_void,
) -> GufoMediaJobResult {
    guard_or(GufoMediaJobResult::Internal, || {
        // SAFETY: as the caller guarantees.
        let (GufoMediaJobs(store), id) = unsafe { (jobs.as_ref()?, id.get()?) };
        // SAFETY: as above.
        let stop = || stop.is_some_and(|stop| unsafe { stop(stop_ctx) });
        Some(found(emit, emit_ctx, store.wait(id, Duration::from_millis(timeout_ms), stop)))
    })
}

/// The queued and the running jobs.
///
/// # Safety
/// `jobs` is null or live; the counts are null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_jobs_counts(
    jobs: *const GufoMediaJobs,
    queued: *mut u64,
    running: *mut u64,
) -> bool {
    guard_or(false, || {
        // SAFETY: as the caller guarantees.
        let (GufoMediaJobs(store), queued, running) =
            unsafe { (jobs.as_ref()?, queued.as_mut()?, running.as_mut()?) };
        (*queued, *running) = store.counts();
        Some(true)
    })
}
