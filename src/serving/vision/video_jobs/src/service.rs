//! The job service: admission, lookups, deletion, expiry after the artifact
//! TTL and recovery of completed jobs at startup. One worker runs the queued
//! jobs (`worker`). A single lock guards the jobs, the queue and the active
//! job; expired jobs are swept whenever a call takes it.

use crate::host::{Host, HostFailed, LogLevel};
use crate::model::{self, Output};
use crate::snapshot::{self, FIRST_FRAME_FILE, LAST_FRAME_FILE, Snapshot, Status};
use crate::storage;
use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

pub struct Options {
    pub storage_root: PathBuf,
    pub queue_capacity: usize,
    /// Seconds a finished job's artifacts are kept.
    pub artifact_ttl: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    Invalid,
    QueueFull,
    NotFound,
    NotReady,
    /// The model cannot follow the references.
    References,
    IoError,
    /// The host failed (its clock); nothing changed.
    Internal,
}

/// Why a call did not do what it was asked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused {
    pub kind: Refusal,
    pub message: String,
}

fn refused<T>(kind: Refusal, message: &str) -> Result<T, Refused> {
    Err(Refused { kind, message: message.to_owned() })
}

/// A call the host's failure ended before it changed anything.
fn host_failed(_: HostFailed) -> Refused {
    Refused { kind: Refusal::Internal, message: "the video job host failed".to_owned() }
}

/// A job to admit.
pub struct Request<'a, P> {
    pub output: Output,
    /// The bytes of the uploaded first and last frames; empty when there is
    /// none.
    pub frames: (&'a [u8], &'a [u8]),
    /// The bytes of the uploaded references, in order.
    pub references: &'a [Cow<'a, [u8]>],
    /// The host's own checks passed: a prompt without NUL bytes, parameters
    /// the provider accepts.
    pub accepted: bool,
    pub payload: P,
}

/// A completed job's output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Content {
    pub path: PathBuf,
    pub media_type: &'static str,
    pub bytes: u64,
}

/// What a deletion or cancellation tells the worker and the generation.
#[derive(Default)]
pub(crate) struct Flags {
    pub cancelled: AtomicBool,
    pub deleted: AtomicBool,
}

pub(crate) struct Job<P> {
    pub snapshot: Snapshot,
    pub output: Output,
    pub directory: PathBuf,
    /// Staged keyframes inside `directory`, removed with it.
    pub first_frame_path: Option<PathBuf>,
    pub last_frame_path: Option<PathBuf>,
    /// Staged references, in order, beside the keyframes.
    pub reference_paths: Vec<PathBuf>,
    pub content_path: PathBuf,
    pub media_type: &'static str,
    /// The prompt and parameters until the worker takes them.
    pub payload: Option<P>,
    pub flags: Arc<Flags>,
    pub logged_phase: String,
    pub logged_bucket: i32,
}

pub(crate) struct State<P> {
    pub jobs: BTreeMap<String, Job<P>>,
    /// Queued job IDs, oldest first.
    pub queue: VecDeque<String>,
    pub active: Option<String>,
    pub stop: bool,
}

pub(crate) struct Shared<H: Host> {
    pub host: H,
    /// Canonical.
    pub storage_root: PathBuf,
    pub queue_capacity: usize,
    pub artifact_ttl: i64,
    pub state: Mutex<State<H::Payload>>,
    pub wake: Condvar,
    /// The queue length and the running job count (0 or 1) as of the last
    /// change, so `/health` and `/ready` read them without the lock (#2291).
    pub queued: AtomicUsize,
    pub running: AtomicUsize,
    /// What a reader can see: both counts after each store.
    #[cfg(test)]
    pub seen_counts: Mutex<Vec<(usize, usize)>>,
    /// What a reader can see while a job is saved, with the status saved.
    #[cfg(test)]
    pub saving_counts: Mutex<Vec<(crate::snapshot::Status, (usize, usize))>>,
}

/// The end of the running job. The job counts as running until this is
/// dropped, so a reader without the lock sees it end only once it is saved,
/// and also when saving it fails or panics.
pub(crate) struct Ending<'a, H: Host> {
    shared: &'a Shared<H>,
    pub state: &'a mut State<H::Payload>,
}

impl<H: Host> Drop for Ending<'_, H> {
    fn drop(&mut self) {
        self.state.active = None;
        self.shared.publish_counts(self.state);
    }
}

/// References in the directory of a job that is not admitted yet, which goes
/// with this value unless `keep` ends it.
struct Staged {
    directory: PathBuf,
    paths: Vec<PathBuf>,
    sha256: Vec<String>,
}

impl Staged {
    fn new(directory: &Path, references: &[Cow<'_, [u8]>]) -> Result<Self, Refused> {
        let mut staged =
            Self { directory: directory.to_owned(), paths: Vec::new(), sha256: Vec::new() };
        for (index, bytes) in references.iter().enumerate() {
            let name = snapshot::reference_file(index);
            let Some((path, sha256)) = storage::stage_upload(directory, &name, bytes) else {
                return refused(Refusal::IoError, "cannot stage the references");
            };
            staged.paths.push(path);
            staged.sha256.push(sha256);
        }
        Ok(staged)
    }

    /// Leaves the files to the job.
    fn keep(mut self) -> Vec<PathBuf> {
        self.directory = PathBuf::new();
        std::mem::take(&mut self.paths)
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        if !self.directory.as_os_str().is_empty() {
            crate::os::remove_all(&self.directory);
        }
    }
}

impl<H: Host> Shared<H> {
    /// Whether the queue has room for the new job `id`.
    fn admits(&self, state: &State<H::Payload>, id: &str) -> Result<(), Refused> {
        if state.queue.len() >= self.queue_capacity {
            return refused(Refusal::QueueFull, "MiniMax H3 video queue is full");
        }
        if state.jobs.contains_key(id) {
            return refused(Refusal::Invalid, "duplicate video job ID");
        }
        Ok(())
    }

    /// The same after a sweep, with nothing at the job's `directory` yet.
    fn admissible(
        &self,
        state: &mut MutexGuard<'_, State<H::Payload>>,
        id: &str,
        directory: &Path,
    ) -> Result<(), Refused> {
        self.sweep(state)?;
        self.admits(state, id)?;
        match crate::os::exists(directory) {
            Err(_) => refused(Refusal::IoError, "cannot inspect video job destination"),
            Ok(true) => refused(Refusal::Invalid, "video job destination already exists"),
            Ok(false) => Ok(()),
        }
    }

    pub fn lock(&self) -> MutexGuard<'_, State<H::Payload>> {
        // A panic while holding it leaves the state as consistent as the
        // C++ service left it after an exception.
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Publishes the queue length and whether a job runs. Callers hold the
    /// lock and call it after changing either. A starting job is running
    /// before it leaves the queue, so a reader never sees it in neither count.
    pub fn publish_counts(&self, state: &State<H::Payload>) {
        self.running.store(usize::from(state.active.is_some()), Ordering::Release);
        #[cfg(test)]
        self.record_counts();
        self.queued.store(state.queue.len(), Ordering::Release);
        #[cfg(test)]
        self.record_counts();
    }

    /// Ends the running job: the caller saves it while it holds the result.
    pub fn ending<'a>(&'a self, state: &'a mut State<H::Payload>) -> Ending<'a, H> {
        Ending { shared: self, state }
    }

    #[cfg(test)]
    fn record_counts(&self) {
        let counts = (self.queued.load(Ordering::Acquire), self.running.load(Ordering::Acquire));
        self.seen_counts.lock().unwrap().push(counts);
    }

    pub fn persist(&self, snapshot: &Snapshot) -> Result<(), String> {
        #[cfg(test)]
        self.saving_counts.lock().unwrap().push((
            snapshot.status,
            (self.queued.load(Ordering::Acquire), self.running.load(Ordering::Acquire)),
        ));
        let text = snapshot.to_json().map_err(|_| "cannot write video job metadata".to_owned())?;
        storage::write_atomic(
            &self.storage_root.join(&snapshot.id).join("job.json"),
            text.as_bytes(),
        )
    }

    pub fn log(&self, level: LogLevel, text: &str, memory: bool) {
        self.host.log(level, text, memory);
    }

    /// The host's time, or the system's when the host's clock failed where
    /// nothing waits for an answer: the worker finishing a job.
    pub fn now_or_system(&self) -> i64 {
        self.host.now().unwrap_or_else(|HostFailed| crate::os::unix_now())
    }

    /// Removes the finished jobs whose artifacts expired at `now`, with
    /// their directories; queued and running ones stay.
    pub fn sweep_expired(&self, state: &mut State<H::Payload>, now: i64) {
        state.jobs.retain(|_, job| {
            let expired = job.snapshot.expires_at > 0
                && job.snapshot.expires_at <= now
                && !matches!(job.snapshot.status, Status::InProgress | Status::Queued);
            if expired {
                crate::os::remove_all(&job.directory);
            }
            !expired
        });
    }

    /// Sweeps at the host's time. A failed clock fails the call before it
    /// changes anything, as the C++ sweep threw.
    pub fn sweep(&self, state: &mut State<H::Payload>) -> Result<(), Refused> {
        let now = self.host.now().map_err(host_failed)?;
        self.sweep_expired(state, now);
        Ok(())
    }

    /// Finishes the job `id` as failed with `code` and `message`, at
    /// `snapshot` (the job's state when the worker took it). `false` when
    /// the job was deleted meanwhile: nothing is persisted, and its
    /// directory is the caller's to remove.
    pub fn fail(
        &self,
        state: &mut State<H::Payload>,
        id: &str,
        mut snapshot: Snapshot,
        code: &str,
        message: &str,
    ) -> bool {
        let ending = self.ending(state);
        let Some(job) = ending.state.jobs.get_mut(id) else { return false };
        snapshot.status = Status::Failed;
        snapshot.completed_at = self.now_or_system();
        snapshot.expires_at = snapshot.completed_at.saturating_add(self.artifact_ttl);
        snapshot.error_code = code.to_owned();
        snapshot.error_message = message.to_owned();
        let _ = self.persist(&snapshot);
        job.payload = None;
        job.snapshot = snapshot;
        true
    }

    fn recover(&self, state: &mut State<H::Payload>) -> Result<(), String> {
        let storage_error = |error: std::io::Error| {
            format!("cannot inspect video job storage: {}", storage::message(&error))
        };
        let now = self.host.now().map_err(|HostFailed| "cannot read the video job clock")?;
        // Removed once every job is judged, so that a failure keeps them all.
        let mut broken = Vec::new();
        for entry in fs::read_dir(&self.storage_root).map_err(storage_error)? {
            let entry = entry.map_err(storage_error)?;
            let file_type = entry.file_type().map_err(|error| {
                format!("cannot inspect video job entry: {}", storage::message(&error))
            })?;
            let name = entry.file_name();
            let Some(directory_id) = name.to_str() else { continue };
            if file_type.is_symlink()
                || !file_type.is_dir()
                || !model::is_video_id(directory_id.as_bytes())
            {
                continue;
            }
            let directory = entry.path();
            match self.recover_job(&directory, directory_id, now) {
                Ok(Some(job)) => {
                    state.jobs.insert(job.snapshot.id.clone(), job);
                }
                Ok(None) => broken.push(directory),
                // Stops before any job directory goes: a provider that failed
                // here could judge every job wrongly.
                Err(HostFailed) => {
                    return Err(
                        "cannot check the stored video jobs: the video provider failed".to_owned()
                    );
                }
            }
        }
        for directory in &broken {
            crate::os::remove_all(directory);
        }
        Ok(())
    }

    /// The completed job in `directory`, after removing its partial files,
    /// or `None` when the directory is to go.
    fn recover_job(
        &self,
        directory: &Path,
        directory_id: &str,
        now: i64,
    ) -> Result<Option<Job<H::Payload>>, HostFailed> {
        if let Ok(children) = fs::read_dir(directory) {
            for child in children {
                let Ok(child) = child else { break };
                if child.file_name().to_string_lossy().contains(storage::PARTIAL_MARKER) {
                    crate::os::remove_all(&child.path());
                }
            }
        }
        let text = fs::read(directory.join("job.json")).unwrap_or_default();
        let known =
            |seconds: &str| self.host.duration_frames(seconds).map(|frames| frames.is_some());
        let Some(snapshot) = snapshot::recover(&text, directory_id, now, known)? else {
            return Ok(None);
        };
        let (content_path, media_type) = content_of(directory, &snapshot.output_format);
        if storage::safe_regular_content(&self.storage_root, &content_path).is_none() {
            return Ok(None);
        }
        Ok(Some(Job {
            output: Output::default(),
            directory: directory.to_path_buf(),
            first_frame_path: None,
            last_frame_path: None,
            reference_paths: Vec::new(),
            content_path,
            media_type,
            payload: None,
            flags: Arc::default(),
            logged_phase: String::new(),
            logged_bucket: -1,
            snapshot,
        }))
    }
}

/// Where a completed job's output lies, and its media type.
pub(crate) fn content_of(directory: &Path, output_format: &str) -> (PathBuf, &'static str) {
    if output_format == "mp4" {
        (directory.join("output.mp4"), "video/mp4")
    } else {
        (directory.join("output.ppm"), "image/x-portable-pixmap")
    }
}

pub struct Service<H: Host> {
    pub(crate) shared: Arc<Shared<H>>,
    worker: Option<JoinHandle<()>>,
}

/// Options no service can have.
pub(crate) const INVALID: &str = "invalid MiniMax H3 video job configuration";

impl<H: Host> Service<H> {
    /// Creates the storage directory, recovers the completed jobs in it and
    /// starts the worker.
    pub fn new(options: Options, host: H) -> Result<Self, String> {
        if options.storage_root.as_os_str().is_empty()
            || options.queue_capacity == 0
            || options.artifact_ttl <= 0
        {
            return Err(INVALID.to_owned());
        }
        crate::os::create_directories(&options.storage_root).map_err(|error| {
            format!("cannot create video job storage: {}", storage::message(&error))
        })?;
        let storage_root = fs::canonicalize(&options.storage_root).map_err(|error| {
            format!("cannot resolve video job storage: {}", storage::message(&error))
        })?;
        let shared = Arc::new(Shared {
            host,
            storage_root,
            queue_capacity: options.queue_capacity,
            artifact_ttl: options.artifact_ttl,
            state: Mutex::new(State {
                jobs: BTreeMap::new(),
                queue: VecDeque::new(),
                active: None,
                stop: false,
            }),
            wake: Condvar::new(),
            queued: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
            #[cfg(test)]
            seen_counts: Mutex::default(),
            #[cfg(test)]
            saving_counts: Mutex::default(),
        });
        shared.recover(&mut shared.lock())?;
        let runner = Arc::clone(&shared);
        let worker = std::thread::Builder::new()
            .name("video-jobs".to_owned())
            // The runner generates the whole video on this thread; give it the
            // 8 MiB a std::thread got from glibc, not Rust's 2 MiB default.
            .stack_size(8 << 20)
            .spawn(move || crate::worker::run(&runner))
            .map_err(|error| {
                format!("cannot start the video job worker: {}", storage::message(&error))
            })?;
        Ok(Self { shared, worker: Some(worker) })
    }

    pub(crate) fn host(&self) -> &H {
        &self.shared.host
    }

    /// Queued jobs and running jobs (0 or 1), read without the lock so a
    /// health poll never waits on a sweep or a persist (#2291). A deleted
    /// job still counts as running until the worker is done with it.
    pub fn counts(&self) -> (usize, usize) {
        // The queue first, the reverse of `publish_counts`: a queue the job has
        // left was published after the job was running. Read the other way
        // round, a job that starts in between is in neither count.
        let queued = self.shared.queued.load(Ordering::Acquire);
        (queued, self.shared.running.load(Ordering::Acquire))
    }

    /// Admits a job: checks it, stages its keyframes in a new job
    /// directory, persists it and queues it. A refused job's payload is
    /// dropped at once.
    pub fn create(&self, request: Request<'_, H::Payload>) -> Result<Snapshot, Refused> {
        let shared = &self.shared;
        let Request { mut output, frames, references, accepted, mut payload } = request;
        let (first_frame, last_frame) = frames;
        let invalid = || refused(Refusal::Invalid, "invalid MiniMax H3 video job request");
        if !accepted
            || !model::is_h3_model(&output.model)
            || !matches!(output.output_format.as_str(), "mp4" | "ppm")
        {
            return invalid();
        }
        // The references may give the length, once they are staged.
        let follows_sound = output.seconds.is_empty() && !references.is_empty();
        let frames = if follows_sound {
            Some(output.parameters.frames)
        } else {
            shared.host.duration_frames(&output.seconds).map_err(host_failed)?
        };
        if !model::matches_output_contract(&output, frames) {
            return invalid();
        }
        let id = shared.host.new_id().map_err(host_failed)?;
        let created_at = shared.host.now().map_err(host_failed)?;
        if !model::is_video_id(&id) {
            return refused(Refusal::Invalid, "video job ID factory returned an invalid ID");
        }
        let id = String::from_utf8_lossy(&id).into_owned();
        let directory = shared.storage_root.join(&id);
        let preset = output.parameters.preset.clone();
        let mut references = if references.is_empty() {
            None
        } else {
            // Before the lock: the model reads the files to check them.
            shared.admissible(&mut shared.lock(), &id, &directory)?;
            let staged = Staged::new(&directory, references)?;
            let reason =
                shared.host.check_references(&mut payload, &staged.paths, &mut output.seconds);
            if let Some(message) = reason.map_err(host_failed)? {
                return Err(Refused { kind: Refusal::References, message });
            }
            if follows_sound {
                let frames = shared.host.duration_frames(&output.seconds).map_err(host_failed)?;
                let Some(frames) = frames else { return invalid() };
                output.parameters.frames = frames;
            }
            Some(staged)
        };
        let admitted = {
            let mut state = shared.lock();
            if references.is_some() {
                shared.sweep(&mut state)?;
                shared.admits(&state, &id)?;
            } else {
                shared.admissible(&mut state, &id, &directory)?;
            }
            let mut snapshot = Snapshot {
                id: id.clone(),
                status: Status::Queued,
                created_at,
                model: output.model.clone(),
                size: output.size.clone(),
                seconds: output.seconds.clone(),
                output_format: output.output_format.clone(),
                ..Snapshot::default()
            };
            let stage = |bytes: &[u8], name: &str, sha256: &mut String| {
                if bytes.is_empty() {
                    return Some(None);
                }
                let (file, hash) = storage::stage_upload(&directory, name, bytes)?;
                *sha256 = hash;
                Some(Some(file))
            };
            let first = stage(first_frame, FIRST_FRAME_FILE, &mut snapshot.first_frame_sha256);
            let last = first
                .as_ref()
                .and_then(|_| stage(last_frame, LAST_FRAME_FILE, &mut snapshot.last_frame_sha256));
            let (Some(first_frame_path), Some(last_frame_path)) = (first, last) else {
                crate::os::remove_all(&directory);
                return refused(Refusal::IoError, "cannot stage keyframe anchors");
            };
            if let Some(staged) = &mut references {
                snapshot.reference_sha256 = std::mem::take(&mut staged.sha256);
            }
            if let Err(message) = shared.persist(&snapshot) {
                crate::os::remove_all(&directory);
                return Err(Refused { kind: Refusal::IoError, message });
            }
            let reference_paths = references.take().map(Staged::keep).unwrap_or_default();
            let (content_path, media_type) = content_of(&directory, &output.output_format);
            state.jobs.insert(
                id.clone(),
                Job {
                    snapshot: snapshot.clone(),
                    output,
                    directory,
                    first_frame_path,
                    last_frame_path,
                    reference_paths,
                    content_path,
                    media_type,
                    payload: Some(payload),
                    flags: Arc::default(),
                    logged_phase: String::new(),
                    logged_bucket: -1,
                },
            );
            state.queue.push_back(id.clone());
            shared.publish_counts(&state);
            snapshot
        };
        shared.log(
            LogLevel::Info,
            &format!("job={} event=queued preset={preset}", admitted.id),
            false,
        );
        shared.wake.notify_one();
        Ok(admitted)
    }

    pub fn get(&self, id: &[u8]) -> Result<Snapshot, Refused> {
        if !model::is_video_id(id) {
            return refused(Refusal::NotFound, "video job not found");
        }
        let mut state = self.shared.lock();
        self.shared.sweep(&mut state)?;
        match state.jobs.get(&*String::from_utf8_lossy(id)) {
            Some(job) => Ok(job.snapshot.clone()),
            None => refused(Refusal::NotFound, "video job not found"),
        }
    }

    pub fn content(&self, id: &[u8]) -> Result<Content, Refused> {
        let (path, media_type) = {
            let mut state = self.shared.lock();
            self.shared.sweep(&mut state)?;
            let Some(job) = std::str::from_utf8(id).ok().and_then(|id| state.jobs.get(id)) else {
                return refused(Refusal::NotFound, "video job not found");
            };
            if job.snapshot.status != Status::Completed {
                return refused(Refusal::NotReady, "video content is not ready");
            }
            (job.content_path.clone(), job.media_type)
        };
        match storage::safe_regular_content(&self.shared.storage_root, &path) {
            Some(bytes) => Ok(Content { path, media_type, bytes }),
            None => refused(Refusal::IoError, "video content is unavailable"),
        }
    }

    /// Deletes a job: a queued one leaves the queue, a running one is
    /// cancelled and its directory goes when the worker is done with it.
    pub fn delete(&self, id: &[u8]) -> Result<Snapshot, Refused> {
        let shared = &self.shared;
        let (snapshot, directory, was_active, payload) = {
            let mut state = shared.lock();
            shared.sweep(&mut state)?;
            let Some(id) = std::str::from_utf8(id).ok().filter(|id| state.jobs.contains_key(*id))
            else {
                return refused(Refusal::NotFound, "video job not found");
            };
            let was_active = state.active.as_deref() == Some(id);
            state.queue.retain(|queued| queued != id);
            shared.publish_counts(&state);
            let Some(mut job) = state.jobs.remove(id) else {
                return refused(Refusal::NotFound, "video job not found");
            };
            job.flags.deleted.store(true, Ordering::Relaxed);
            job.flags.cancelled.store(true, Ordering::Relaxed);
            (job.snapshot, job.directory, was_active, job.payload.take())
        };
        // The prompt of a queued job is wiped here.
        drop(payload);
        if !was_active {
            crate::os::remove_all(&directory);
        }
        shared.wake.notify_all();
        Ok(snapshot)
    }
}

impl<H: Host> Drop for Service<H> {
    /// Cancels the running job, wipes the queued prompts and waits for the
    /// worker.
    fn drop(&mut self) {
        let Some(worker) = self.worker.take() else { return };
        let mut dropped = Vec::new();
        {
            let mut state = self.shared.lock();
            state.stop = true;
            let State { jobs, queue, active, .. } = &mut *state;
            if let Some(job) = active.as_deref().and_then(|id| jobs.get(id)) {
                job.flags.cancelled.store(true, Ordering::Relaxed);
            }
            for id in queue.iter() {
                if let Some(job) = jobs.get_mut(id) {
                    job.flags.cancelled.store(true, Ordering::Relaxed);
                    dropped.push(job.payload.take());
                }
            }
        }
        drop(dropped);
        self.shared.wake.notify_all();
        let _ = worker.join();
    }
}
