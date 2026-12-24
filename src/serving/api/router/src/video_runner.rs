//! The video model behind the C++ callbacks.

use crate::ffi::GufoApiVideoRunner;
use crate::host::{Raised, view};
use crate::memory;
use gufo_ffi::guard;
use gufo_video_jobs::{GufoVideoJobs, Job, Refused, Snapshot};
use gufo_video_parameters::{GufoVideoParameters, Parameters};
use std::ffi::{c_int, c_void};

/// More than any provider's preset has: its parameters are copied.
const MAX_PRESET_NAME: usize = 256;
const MAX_SELECTED_FRAMES: usize = 4096;

/// What a call passes back: its result, and a message.
struct Reply<T> {
    value: Option<T>,
    message: Result<Vec<u8>, Raised>,
}

/// A result, or the provider's reason to refuse the request.
pub type Provided<T> = Result<T, Vec<u8>>;

/// Hands what a callback passed to its `Reply`.
///
/// # Safety
/// `out` must be the `Reply<T>` of the running call.
#[allow(unsafe_code)]
unsafe fn pass<T>(out: *mut c_void, keep: impl FnOnce(&mut Reply<T>)) {
    guard((), || {
        // SAFETY: as the caller guarantees.
        keep(unsafe { &mut *out.cast::<Reply<T>>() });
    });
}

#[allow(unsafe_code)]
extern "C" fn message<T>(out: *mut c_void, data: *const u8, len: usize) {
    // SAFETY: `ask` pairs this function with a `Reply<T>`; api.h passes
    // readable bytes.
    unsafe {
        let text = gufo_ffi::input(data, len).unwrap_or_default();
        pass::<T>(out, |reply| reply.message = memory::copy(text));
    }
}

#[allow(unsafe_code)]
extern "C" fn image_bytes(out: *mut c_void, data: *const u8, len: usize) {
    // SAFETY: as for `message`.
    unsafe {
        let bytes = gufo_ffi::input(data, len).unwrap_or_default();
        pass::<Vec<u8>>(out, |reply| reply.value = memory::copy(bytes).ok());
    }
}

#[allow(unsafe_code)]
extern "C" fn parameters_passed(out: *mut c_void, parameters: *const GufoVideoParameters) {
    // SAFETY: as for `message`; api.h passes valid parameters.
    unsafe {
        let Some(parameters) = parameters.as_ref() else { return };
        pass::<Parameters>(out, |reply| {
            let name = parameters.preset.get().map_or(usize::MAX, <[u8]>::len);
            if name > MAX_PRESET_NAME || parameters.selected_frame_count > MAX_SELECTED_FRAMES {
                reply.message = Err(Raised(b"the video preset is too large".to_vec()));
                return;
            }
            reply.value = Parameters::read(parameters);
            if reply.value.is_none() {
                reply.message = Err(memory::no_memory());
            }
        });
    }
}

/// Runs a call that returns 1, 0 or -1 as api.h says.
fn ask<T>(call: impl FnOnce(*mut c_void) -> c_int) -> Result<Provided<Option<T>>, Raised> {
    let mut reply = Reply::<T> { value: None, message: Ok(Vec::new()) };
    let code = call((&raw mut reply).cast());
    match code {
        1 => reply.message.map(|_| Ok(reply.value)),
        0 => reply.message.map(Err),
        _ => Err(reply.message.map_or_else(|raised| raised, Raised)),
    }
}

/// A callback that is absent, or passed no result.
fn missing() -> Raised {
    Raised(b"the video model gave no answer".to_vec())
}

/// The video model of a server.
#[derive(Clone, Copy)]
pub struct Video<'a> {
    table: &'a GufoApiVideoRunner,
    pub jobs: &'a GufoVideoJobs,
}

#[allow(unsafe_code)]
impl<'a> Video<'a> {
    /// # Safety
    /// The callbacks and the store must be valid for the table's life and
    /// usable from any thread.
    pub unsafe fn new(table: &'a GufoApiVideoRunner) -> Option<Self> {
        if table.context.is_null() {
            return None;
        }
        // SAFETY: as the caller guarantees.
        Some(Self { table, jobs: unsafe { table.jobs.as_ref() }? })
    }

    pub fn serves(&self, model: &[u8]) -> bool {
        // SAFETY: `new` requires valid callbacks; so for every call below.
        self.table.serves.is_some_and(|serves| unsafe { serves(self.table.context, view(model)) })
    }

    pub fn preset(&self, name: &[u8]) -> Result<Provided<Parameters>, Raised> {
        let preset = self.table.preset.ok_or_else(missing)?;
        // SAFETY: as above.
        let answer = ask(|out| unsafe {
            preset(view(name), parameters_passed, Some(message::<Parameters>), out)
        })?;
        match answer {
            Ok(parameters) => parameters.map(Ok).ok_or_else(missing),
            Err(reason) => Ok(Err(reason)),
        }
    }

    pub fn duration_frames(&self, seconds: &[u8]) -> Result<Provided<i32>, Raised> {
        let duration = self.table.duration_frames.ok_or_else(missing)?;
        let mut frames = 0;
        // SAFETY: as above; `frames` is valid for the call.
        let answer = ask::<()>(|out| unsafe {
            duration(view(seconds), &raw mut frames, Some(message::<()>), out)
        })?;
        Ok(answer.map(|_| frames))
    }

    pub fn validate(&self, parameters: &Parameters) -> Result<Provided<()>, Raised> {
        let validate = self.table.validate.ok_or_else(missing)?;
        let lent = parameters.lend();
        // SAFETY: as above; `lent` borrows `parameters` for the call.
        let answer =
            ask::<()>(|out| unsafe { validate(&raw const lent, Some(message::<()>), out) })?;
        Ok(answer.map(|_| ()))
    }

    /// The bytes of an image data URL, or `None` when it cannot be read, also
    /// for want of memory.
    pub fn read_image_url(&self, url: &[u8]) -> Result<Option<Vec<u8>>, Raised> {
        let read = self.table.read_image_url.ok_or_else(missing)?;
        // SAFETY: as above.
        let answer = ask(|out| unsafe {
            read(view(url), Some(image_bytes), Some(message::<Vec<u8>>), out)
        })?;
        Ok(answer.ok().flatten())
    }

    pub fn is_image(&self, bytes: &[u8]) -> bool {
        // SAFETY: as above.
        self.table.is_image.is_some_and(|is_image| unsafe { is_image(view(bytes)) })
    }

    /// Queues a job, or says why the store refuses it.
    pub fn create(
        &self,
        job: &Job<'_>,
        prompt: &[u8],
        parameters: &Parameters,
    ) -> Result<Result<Snapshot, Refused>, Raised> {
        let payload = self.table.payload.ok_or_else(missing)?;
        let lent = parameters.lend();
        let mut reply = Reply::<()> { value: None, message: Ok(Vec::new()) };
        // SAFETY: as above; `lent` borrows `parameters` for the call.
        let payload = unsafe {
            let out = (&raw mut reply).cast();
            payload(view(prompt), &raw const lent, job.seed, Some(message::<()>), out)
        };
        if payload.is_null() {
            return Err(reply.message.map_or_else(|raised| raised, Raised));
        }
        // SAFETY: the payload was made for this store, which owns it now.
        Ok(unsafe { self.jobs.create(job, parameters, payload) })
    }
}
