//! The job store: jobs in memory, a directory for each, and one worker that
//! runs them in order.
//!
//! No directory is removed under the store's lock: a job can leave gigabytes
//! of raw frames, and requests and health checks must not wait for them.

use crate::os;
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Marks a directory a store created, so startup removes only those.
const MARKER: &str = ".gufo-media-job";
/// How often an idle worker looks for expired jobs.
const SWEEP: Duration = Duration::from_secs(5);
/// How often `Store::wait` asks whether to stop.
const POLL: Duration = Duration::from_millis(100);

/// What the store asks of its owner.
pub trait Host: Send + Sync + 'static {
    /// A job's work and whatever belongs to it.
    type Payload: Send + Sync;

    /// Unix seconds.
    fn now(&self) -> i64;
    /// Runs a job on the worker, or says why it failed.
    fn run(&self, payload: &Self::Payload, run: &Running<'_>) -> Result<(), Vec<u8>>;
    fn log(&self, warning: bool, text: &[u8]);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Queued,
    InProgress,
    Completed,
    Failed,
    Cancelled,
}

impl Status {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }

    pub fn name(self) -> &'static [u8] {
        match self {
            Self::Queued => b"queued",
            Self::InProgress => b"in_progress",
            Self::Completed => b"completed",
            Self::Failed => b"failed",
            Self::Cancelled => b"cancelled",
        }
    }
}

/// Why a call on the store failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    QueueFull,
    NotFound,
    NotReady,
    /// The store still holds the ID.
    Exists,
    Stage(Vec<u8>),
    Io(String),
}

/// The files a job publishes: name to media type.
pub type Files = BTreeMap<Vec<u8>, Vec<u8>>;

/// The part of a job that changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub status: Status,
    pub completed_at: i64,
    pub expires_at: i64,
    pub phase: Vec<u8>,
    pub completed: u64,
    /// 0 means unknown.
    pub total: u64,
    pub error_code: Vec<u8>,
    pub error_message: Vec<u8>,
    pub files: Files,
}

impl Record {
    /// Of a new job.
    pub fn queued() -> Self {
        Self {
            status: Status::Queued,
            completed_at: 0,
            expires_at: 0,
            phase: b"queued".to_vec(),
            completed: 0,
            total: 0,
            error_code: Vec::new(),
            error_message: Vec::new(),
            files: Files::new(),
        }
    }
}

pub struct Job<P> {
    pub id: Vec<u8>,
    pub kind: Vec<u8>,
    pub model: Vec<u8>,
    pub created_at: i64,
    pub payload: P,
    directory: PathBuf,
    cancel: AtomicBool,
    /// Locked after the store's state, never before it.
    record: Mutex<Record>,
}

impl<P> Job<P> {
    pub fn record(&self) -> MutexGuard<'_, Record> {
        lock(&self.record)
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }
}

/// A request for a job.
pub struct NewJob<P> {
    /// Also the name of the job's directory.
    pub id: Vec<u8>,
    pub kind: Vec<u8>,
    pub model: Vec<u8>,
    pub payload: P,
}

/// The running job, as its work sees it.
pub struct Running<'a> {
    pub directory: &'a Path,
    cancel: &'a AtomicBool,
    record: &'a Mutex<Record>,
    outcome: Mutex<Outcome>,
}

/// What the work says about its result.
struct Outcome {
    files: Files,
    error_code: Vec<u8>,
}

impl Running<'_> {
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }

    /// Returns false once the job is cancelled.
    pub fn progress(&self, phase: &[u8], completed: u64, total: u64) -> bool {
        let mut record = lock(self.record);
        if record.phase != phase {
            record.phase = phase.to_vec();
        }
        record.completed = completed;
        record.total = total;
        drop(record);
        !self.cancelled()
    }

    /// Publishes a file of the directory when the job completes.
    pub fn publish(&self, name: &[u8], media_type: &[u8]) {
        lock(&self.outcome).files.insert(name.to_vec(), media_type.to_vec());
    }

    /// The error code should the job fail; `generation_failed` without it.
    pub fn set_error_code(&self, code: &[u8]) {
        lock(&self.outcome).error_code = code.to_vec();
    }
}

type Shared<H> = Arc<Job<<H as Host>::Payload>>;

struct State<H: Host> {
    jobs: BTreeMap<Vec<u8>, Shared<H>>,
    queue: VecDeque<Shared<H>>,
    stopping: bool,
}

struct Inner<H: Host> {
    host: H,
    root: PathBuf,
    queue_capacity: usize,
    ttl_seconds: i64,
    state: Mutex<State<H>>,
    changed: Condvar,
    /// The queue's length and the running jobs as of the last change, for
    /// readers that must not wait for the lock.
    queued: AtomicU64,
    running: AtomicU64,
}

/// Its owner holds the root's lock file for as long as the store lives.
pub struct Store<H: Host> {
    inner: Arc<Inner<H>>,
    worker: Option<JoinHandle<()>>,
}

/// A panic elsewhere leaves nothing half-written that a later reader trusts.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<H: Host> Inner<H> {
    fn lock(&self) -> MutexGuard<'_, State<H>> {
        lock(&self.state)
    }

    fn publish_queue(&self, state: &State<H>) {
        self.queued.store(state.queue.len() as u64, Ordering::Release);
    }

    fn remove(&self, path: &Path) {
        if let Err(error) = os::remove_all(path) {
            let reason = os::message(&error);
            let text = [b"event=remove_failed path=", os::bytes(path), b" error="].concat();
            self.host.log(true, &[&text, reason.as_bytes()].concat());
        }
    }

    /// Forgets the finished jobs past their expiry; the caller removes their
    /// directories once it released the lock.
    fn expire(&self, state: &mut State<H>) -> Vec<Shared<H>> {
        let now = self.host.now();
        let mut expired = Vec::new();
        state.jobs.retain(|_, job| {
            let record = job.record();
            let keep = !record.status.is_terminal() || record.expires_at > now;
            if !keep {
                expired.push(Arc::clone(job));
            }
            keep
        });
        expired
    }

    fn remove_all(&self, jobs: Vec<Shared<H>>) {
        for job in jobs {
            self.remove(&job.directory);
        }
    }

    /// Ends a job in one step: a reader sees it running or ended with its
    /// files.
    fn finish(
        &self,
        job: &Job<H::Payload>,
        status: Status,
        files: Files,
        code: &[u8],
        message: &[u8],
    ) {
        let now = self.host.now();
        let mut record = job.record();
        if status == Status::Completed {
            record.phase = b"completed".to_vec();
        }
        record.status = status;
        record.files = files;
        record.error_code = code.to_vec();
        record.error_message = message.to_vec();
        record.completed_at = now;
        record.expires_at = now.saturating_add(self.ttl_seconds);
    }

    /// Removes all of a finished job's directory but the marker and the
    /// files in `keep`: raw frames, inputs and partial outputs can each be
    /// gigabytes, and would otherwise stay until the job expires.
    fn remove_scratch(&self, directory: &Path, keep: Option<&Files>) {
        let Ok(entries) = fs::read_dir(directory) else { return };
        let scratch: Vec<PathBuf> = entries
            .map_while(Result::ok)
            .filter(|entry| {
                let name = entry.file_name();
                name != MARKER
                    && !keep.is_some_and(|files| files.contains_key(name.as_encoded_bytes()))
            })
            .map(|entry| entry.path())
            .collect();
        for path in scratch {
            self.remove(&path);
        }
    }

    /// Removes the job directories an earlier store left. An unreadable
    /// entry does not fail the start.
    fn sweep(&self) {
        let mut stale = Vec::new();
        let read = fs::read_dir(&self.root).and_then(|entries| {
            for entry in entries {
                let path = entry?.path();
                if path.is_dir() && path.join(MARKER).exists() {
                    stale.push(path);
                }
            }
            Ok(())
        });
        if let Err(error) = read {
            let reason = os::message(&error);
            let text = [
                b"event=startup_sweep_incomplete root=",
                os::bytes(&self.root),
                b" error=",
                reason.as_bytes(),
            ];
            self.host.log(true, &text.concat());
        }
        for path in stale {
            self.remove(&path);
        }
    }

    fn work(&self) {
        let mut state = self.lock();
        loop {
            state = self
                .changed
                .wait_timeout_while(state, SWEEP, |state| !state.stopping && state.queue.is_empty())
                .unwrap_or_else(PoisonError::into_inner)
                .0;
            let expired = self.expire(&mut state);
            if !expired.is_empty() {
                drop(state);
                self.remove_all(expired);
                state = self.lock();
            }
            if state.stopping {
                // Queued jobs never run. No call can be waiting for one: the
                // store is being dropped.
                return;
            }
            let Some(job) = state.queue.pop_front() else { continue };
            // Running before it leaves the queue: a reader without the lock
            // never sees the job in neither count.
            self.running.store(1, Ordering::Release);
            self.publish_queue(&state);
            job.record().status = Status::InProgress;
            drop(state);
            state = self.run(&job);
            self.running.store(0, Ordering::Release);
            let status = job.record().status;
            let text = [b"job=", &job.id[..], b" event=finished state=", status.name()].concat();
            self.host.log(false, &text);
            self.changed.notify_all();
        }
    }

    /// Runs one job and records how it ended.
    fn run(&self, job: &Shared<H>) -> MutexGuard<'_, State<H>> {
        let running = Running {
            directory: &job.directory,
            cancel: &job.cancel,
            record: &job.record,
            outcome: Mutex::new(Outcome {
                files: Files::new(),
                error_code: b"generation_failed".to_vec(),
            }),
        };
        let result = self.host.run(&job.payload, &running);
        let Outcome { files, error_code } =
            running.outcome.into_inner().unwrap_or_else(PoisonError::into_inner);
        let keep = (result.is_ok() && !job.cancelled()).then_some(&files);
        self.remove_scratch(&job.directory, keep);
        let state = self.lock();
        // A deleted job is no longer in the store.
        if !state.jobs.get(&job.id).is_some_and(|held| Arc::ptr_eq(held, job)) {
            drop(state);
            self.remove(&job.directory);
            return self.lock();
        }
        if job.cancelled() {
            let reason = b"the job was cancelled";
            self.finish(job, Status::Cancelled, Files::new(), b"cancelled", reason);
            return state;
        }
        match result {
            Ok(()) => self.finish(job, Status::Completed, files, b"", b""),
            Err(reason) => {
                let reason = if reason.is_empty() { &b"the job failed"[..] } else { &reason };
                self.finish(job, Status::Failed, Files::new(), &error_code, reason);
            }
        }
        state
    }
}

impl<H: Host> Store<H> {
    /// Removes what an earlier store left under `root`, an existing directory,
    /// and starts the worker.
    pub fn new(
        host: H,
        root: PathBuf,
        queue_capacity: usize,
        ttl_seconds: i64,
    ) -> std::io::Result<Self> {
        let inner = Arc::new(Inner {
            host,
            root,
            queue_capacity,
            ttl_seconds,
            state: Mutex::new(State {
                jobs: BTreeMap::new(),
                queue: VecDeque::new(),
                stopping: false,
            }),
            changed: Condvar::new(),
            queued: AtomicU64::new(0),
            running: AtomicU64::new(0),
        });
        inner.sweep();
        let worker = Arc::clone(&inner);
        let worker = std::thread::Builder::new()
            .name("media-jobs".to_owned())
            // The runner's model code runs on this thread; give it the 8 MiB a
            // std::thread got from glibc, not Rust's 2 MiB default.
            .stack_size(8 << 20)
            .spawn(move || worker.work())?;
        Ok(Self { inner, worker: Some(worker) })
    }

    pub fn host(&self) -> &H {
        &self.inner.host
    }

    /// The queued and the running jobs, without waiting for other calls. A
    /// deleted job counts as running until its directory is gone.
    pub fn counts(&self) -> (u64, u64) {
        // In the order the worker moves a job: it may show in both.
        let queued = self.inner.queued.load(Ordering::Acquire);
        (queued, self.inner.running.load(Ordering::Acquire))
    }

    /// The state without the expired jobs, whose directories are gone.
    fn swept(&self) -> MutexGuard<'_, State<H>> {
        let mut state = self.inner.lock();
        let expired = self.inner.expire(&mut state);
        if expired.is_empty() {
            return state;
        }
        drop(state);
        self.inner.remove_all(expired);
        self.inner.lock()
    }

    /// Queues a job. `stage` puts its inputs into its new directory, and
    /// `emit` sees it before it can start.
    pub fn create<T>(
        &self,
        job: NewJob<H::Payload>,
        stage: impl FnOnce(&Path) -> Result<(), Vec<u8>>,
        emit: impl FnOnce(&Job<H::Payload>) -> T,
    ) -> Result<T, Refusal> {
        let inner = &*self.inner;
        if self.swept().queue.len() >= inner.queue_capacity {
            return Err(Refusal::QueueFull);
        }
        let created_at = inner.host.now();
        let directory = inner.root.join(os::path(&job.id));
        // The directory claims the ID: it lives from here until the job is
        // gone.
        match fs::create_dir(&directory) {
            Ok(()) => {}
            Err(_) if directory.is_dir() => return Err(Refusal::Exists),
            Err(error) => return Err(Refusal::Io(os::message(&error))),
        }
        if let Err(error) = fs::File::create(directory.join(MARKER)) {
            inner.remove(&directory);
            return Err(Refusal::Io(os::message(&error)));
        }
        // Without the lock: it may copy a large input.
        if let Err(reason) = stage(&directory) {
            inner.remove(&directory);
            return Err(Refusal::Stage(reason));
        }
        let job = Arc::new(Job {
            created_at,
            id: job.id,
            kind: job.kind,
            model: job.model,
            payload: job.payload,
            directory,
            cancel: AtomicBool::new(false),
            record: Mutex::new(Record::queued()),
        });
        let mut state = inner.lock();
        if state.queue.len() >= inner.queue_capacity {
            drop(state);
            inner.remove(&job.directory);
            return Err(Refusal::QueueFull);
        }
        state.jobs.insert(job.id.clone(), Arc::clone(&job));
        state.queue.push_back(Arc::clone(&job));
        inner.publish_queue(&state);
        let text =
            [b"job=", &job.id[..], b" event=queued kind=", &job.kind, b" model=", &job.model];
        inner.host.log(false, &text.concat());
        let emitted = emit(&job);
        drop(state);
        inner.changed.notify_all();
        Ok(emitted)
    }

    pub fn get(&self, id: &[u8]) -> Option<Arc<Job<H::Payload>>> {
        self.swept().jobs.get(id).cloned()
    }

    /// The path, media type and size of a file a completed job published.
    pub fn file(&self, id: &[u8], name: &[u8]) -> Result<(PathBuf, Vec<u8>, u64), Refusal> {
        let job = self.get(id).ok_or(Refusal::NotFound)?;
        let media_type = {
            let record = job.record();
            if record.status != Status::Completed {
                return Err(Refusal::NotReady);
            }
            record.files.get(name).ok_or(Refusal::NotFound)?.clone()
        };
        let path = job.directory.join(os::path(name));
        match fs::metadata(&path) {
            Ok(metadata) if metadata.is_file() => Ok((path, media_type, metadata.len())),
            Ok(_) => Err(Refusal::Io("not a file".to_owned())),
            Err(error) => Err(Refusal::Io(os::message(&error))),
        }
    }

    /// Forgets the job and cancels it. A queued job's directory is gone on
    /// return, a running job's once its work returned.
    pub fn delete(&self, id: &[u8]) -> Option<Arc<Job<H::Payload>>> {
        let mut state = self.inner.lock();
        let job = state.jobs.remove(id)?;
        job.cancel.store(true, Ordering::Release);
        state.queue.retain(|queued| !Arc::ptr_eq(queued, &job));
        self.inner.publish_queue(&state);
        let running = job.record().status == Status::InProgress;
        self.inner.changed.notify_all();
        drop(state);
        if !running {
            self.inner.remove(&job.directory);
        }
        Some(job)
    }

    /// Waits until the job ended, `timeout` passed or `stop` returned true;
    /// `None` once the job is gone.
    pub fn wait(
        &self,
        id: &[u8],
        timeout: Duration,
        stop: impl Fn() -> bool,
    ) -> Option<Arc<Job<H::Payload>>> {
        let start = Instant::now();
        let mut state = self.inner.lock();
        loop {
            let job = state.jobs.get(id)?;
            let left = timeout.saturating_sub(start.elapsed());
            if job.record().status.is_terminal() || left.is_zero() || stop() {
                return Some(Arc::clone(job));
            }
            state = self
                .inner
                .changed
                .wait_timeout(state, left.min(POLL))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

impl<H: Host> Drop for Store<H> {
    fn drop(&mut self) {
        {
            let mut state = self.inner.lock();
            state.stopping = true;
            for job in state.jobs.values() {
                job.cancel.store(true, Ordering::Release);
            }
        }
        self.inner.changed.notify_all();
        if let Some(worker) = self.worker.take() {
            // A worker that panicked has nothing left to stop.
            let _ = worker.join();
        }
    }
}
