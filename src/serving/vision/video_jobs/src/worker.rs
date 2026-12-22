//! The worker: runs the queued jobs one at a time, through the host's
//! generation, and finishes each as completed, cancelled or failed.

use crate::host::{Generation, Host, LogLevel, Signals, Telemetry};
use crate::model::{self, Output};
use crate::service::{Flags, Shared};
use crate::snapshot::{Snapshot, Status};
use crate::storage;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

/// What the worker takes from a job when it starts it.
struct Started<P> {
    id: String,
    /// The job's state as it started.
    snapshot: Snapshot,
    output: Output,
    directory: PathBuf,
    first_frame_path: Option<PathBuf>,
    last_frame_path: Option<PathBuf>,
    payload: Option<P>,
    flags: Arc<Flags>,
}

/// Runs jobs until the service stops. A panic fails the job it struck and
/// not the worker, which the queued jobs need.
pub(crate) fn run<H: Host>(shared: &Shared<H>) {
    loop {
        let ran = catch_unwind(AssertUnwindSafe(|| {
            next(shared).map(|started| process(shared, started)).is_some()
        }));
        match ran {
            Ok(true) => {}
            Ok(false) => return,
            Err(_) => {
                let _ = catch_unwind(AssertUnwindSafe(|| abandon(shared)));
            }
        }
        shared.wake.notify_all();
    }
}

/// Fails the job a panic interrupted. The worker runs one at a time, so it is
/// the one in progress, also when it no longer counts as active. The panic
/// may be the host's, so the job fails without asking it for the time, and
/// the log comes last.
fn abandon<H: Host>(shared: &Shared<H>) {
    let mut state = shared.lock();
    let interrupted = state
        .jobs
        .iter()
        .find(|(_, job)| job.snapshot.status == Status::InProgress)
        .map(|(id, job)| (id.clone(), job.snapshot.clone()));
    let Some((id, snapshot)) = interrupted else {
        // Finished already, or deleted while it ran: then its directory goes.
        let deleted = state.active.take().filter(|id| !state.jobs.contains_key(id));
        shared.publish_counts(&state);
        drop(state);
        if let Some(id) = deleted {
            crate::os::remove_all(&shared.storage_root.join(id));
        }
        return;
    };
    let message = "video generation failed";
    shared.fail(&mut state, &id, snapshot, crate::os::unix_now(), "generation_failed", message);
    drop(state);
    remove_outputs(&shared.storage_root.join(&id));
    shared.log(LogLevel::Error, &format!("job={id} event=worker_panicked"), true);
}

/// Removes what a generation that did not complete left in `directory`.
fn remove_outputs(directory: &Path) {
    crate::os::remove(&directory.join("output.mp4"));
    crate::os::remove(&directory.join("output.ppm"));
    crate::os::remove_all(&directory.join("frames"));
    crate::os::remove(&directory.join("telemetry.json"));
}

/// Waits for the next job and marks it running; `None` once the service
/// stops. A job whose transition cannot be persisted fails here.
fn next<H: Host>(shared: &Shared<H>) -> Option<Started<H::Payload>> {
    let mut state = shared.lock();
    loop {
        while !state.stop && state.queue.is_empty() {
            state = shared.wake.wait(state).unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if state.stop {
            return None;
        }
        let Some(id) = state.queue.pop_front() else { continue };
        // The shorter queue is published together with the running job, not
        // before: a reader without the lock would see the job in neither count.
        let job = state.jobs.get_mut(&id).filter(|job| !job.flags.deleted.load(Ordering::Relaxed));
        let Some(job) = job else {
            shared.publish_counts(&state);
            continue;
        };
        job.snapshot.status = Status::InProgress;
        job.snapshot.progress = 1;
        let snapshot = job.snapshot.clone();
        state.active = Some(id.clone());
        shared.publish_counts(&state);
        if shared.persist(&snapshot).is_err() {
            let message = "cannot persist video job transition";
            let now = shared.now_or_system();
            shared.fail(&mut state, &id, snapshot, now, "storage_error", message);
            shared.wake.notify_all();
            continue;
        }
        let Some(job) = state.jobs.get_mut(&id) else { continue };
        return Some(Started {
            id,
            snapshot,
            output: job.output.clone(),
            directory: job.directory.clone(),
            first_frame_path: job.first_frame_path.clone(),
            last_frame_path: job.last_frame_path.clone(),
            payload: job.payload.take(),
            flags: Arc::clone(&job.flags),
        });
    }
}

/// Progress and cancellation of the running job.
struct JobSignals<'a, H: Host> {
    shared: &'a Shared<H>,
    id: &'a str,
    flags: &'a Flags,
}

impl<H: Host> Signals for JobSignals<'_, H> {
    fn progress(&self, phase: &str, completed: i32, total: i32) {
        let mut state = self.shared.lock();
        let Some(job) = state.jobs.get_mut(self.id) else { return };
        if self.flags.deleted.load(Ordering::Relaxed) || job.snapshot.status != Status::InProgress {
            return;
        }
        let percent = model::progress_percent(phase, completed, total).clamp(1, 99);
        job.snapshot.progress = job.snapshot.progress.max(percent);
        let bucket =
            if total > 0 { (10 * i64::from(completed) / i64::from(total)) as i32 } else { 0 };
        if job.logged_phase != phase || bucket > job.logged_bucket {
            job.logged_phase = phase.to_owned();
            job.logged_bucket = bucket;
            self.shared.log(
                LogLevel::Info,
                &format!(
                    "job={} event=progress phase={phase} completed={completed} total={total}",
                    self.id
                ),
                true,
            );
        }
    }

    fn cancelled(&self) -> bool {
        self.flags.cancelled.load(Ordering::Relaxed)
    }
}

/// Generates a started job's output and finishes it.
fn process<H: Host>(shared: &Shared<H>, started: Started<H::Payload>) {
    let Started {
        id,
        snapshot,
        output,
        directory,
        first_frame_path,
        last_frame_path,
        payload,
        flags,
    } = started;
    let start_time = Instant::now();
    let parameters = &output.parameters;
    shared.log(
        LogLevel::Info,
        &format!(
            "job={id} event=started preset={} size={} frames={} steps={} seed={}",
            parameters.preset, output.size, parameters.frames, parameters.evaluations, output.seed
        ),
        true,
    );
    let generated = match payload {
        Some(mut payload) => {
            // A report the host could not make is not written, and the job
            // does not run: its provenance would be missing. The report
            // carries the job's keyframe provenance too.
            let report = shared.host.parameters_json(&payload).ok();
            let written = report
                .and_then(|report| snapshot.parameters_report(report).ok())
                .is_some_and(|report| {
                    storage::write_atomic(&directory.join("parameters.json"), &report).is_ok()
                });
            if !written {
                drop(payload);
                let message = "cannot persist video job parameters";
                let now = shared.now_or_system();
                let kept =
                    shared.fail(&mut shared.lock(), &id, snapshot, now, "storage_error", message);
                // Deleted while it ran: its directory goes as at the end.
                if !kept {
                    crate::os::remove_all(&directory);
                }
                return;
            }
            let output_path = directory.join("output.mp4");
            let frames_directory = directory.join("frames");
            let generation = Generation {
                output_path: &output_path,
                frames_directory: (output.output_format == "ppm").then_some(&*frames_directory),
                first_frame_path: first_frame_path.as_deref(),
                last_frame_path: last_frame_path.as_deref(),
            };
            let signals = JobSignals { shared, id: &id, flags: &flags };
            shared.host.generate(&mut payload, &generation, &signals)
            // The payload goes here, and with it the prompt.
        }
        None => Err(String::new()),
    };
    let cancelled = || flags.cancelled.load(Ordering::Relaxed);
    if let Err(error) = &generated
        && !cancelled()
    {
        shared.log(
            LogLevel::Error,
            &format!("job={id} event=backend_failed detail={error}"),
            false,
        );
    }

    let (mut content_path, media_type) =
        crate::service::content_of(&directory, &output.output_format);
    let mut output_ready = generated.is_ok() && !cancelled();
    if output_ready && output.output_format != "mp4" {
        let frame = model::frame_file_name(parameters.first_selected_frame);
        let frames = directory.join("frames");
        if std::fs::rename(frames.join(frame), &content_path).is_ok() {
            crate::os::remove_all(&frames);
        } else {
            output_ready = false;
        }
    }
    if output_ready {
        output_ready = storage::safe_regular_content(&shared.storage_root, &content_path).is_some();
    }
    let mut storage_failure = false;
    if output_ready {
        // Telemetry the host could not hand over fails as an unwritable file.
        let written = match &generated {
            Ok(Telemetry::Report(telemetry)) => {
                storage::write_atomic(&directory.join("telemetry.json"), telemetry).is_ok()
            }
            _ => false,
        };
        if !written {
            output_ready = false;
            storage_failure = true;
        }
    }

    let (finished, deleted) = {
        let mut state = shared.lock();
        let ending = shared.ending(&mut state);
        let job = ending.state.jobs.get_mut(&id).filter(|_| !flags.deleted.load(Ordering::Relaxed));
        match job {
            None => (Snapshot::default(), true),
            Some(job) => {
                let mut finished = job.snapshot.clone();
                finished.completed_at = shared.now_or_system();
                finished.expires_at = finished.completed_at.saturating_add(shared.artifact_ttl);
                let (status, code, message) = if output_ready {
                    (Status::Completed, "", "")
                } else if cancelled() {
                    (Status::Cancelled, "cancelled", "video generation was cancelled")
                } else if storage_failure {
                    (Status::Failed, "storage_error", "cannot persist video job telemetry")
                } else {
                    (Status::Failed, "generation_failed", "video generation failed")
                };
                finished.status = status;
                if status == Status::Completed {
                    finished.progress = 100;
                }
                finished.error_code = code.to_owned();
                finished.error_message = message.to_owned();
                if shared.persist(&finished).is_err() {
                    finished.status = Status::Failed;
                    finished.progress = finished.progress.min(99);
                    finished.error_code = "storage_error".to_owned();
                    finished.error_message = "cannot persist video job completion".to_owned();
                    let _ = shared.persist(&finished);
                }
                job.snapshot = finished.clone();
                if finished.status == Status::Completed {
                    job.content_path = std::mem::take(&mut content_path);
                    job.media_type = media_type;
                }
                (finished, false)
            }
        }
    };
    // Before the log, so that nothing the host does there keeps the files.
    if deleted {
        crate::os::remove_all(&directory);
    } else if finished.status != Status::Completed {
        remove_outputs(&directory);
    }
    let state = if deleted { "deleted" } else { finished.status.name() };
    let level = if finished.status == Status::Failed { LogLevel::Error } else { LogLevel::Info };
    shared.log(
        level,
        &format!(
            "job={id} event=finished state={state} elapsed_ms={} error_code={}",
            start_time.elapsed().as_millis(),
            finished.error_code
        ),
        true,
    );
}
