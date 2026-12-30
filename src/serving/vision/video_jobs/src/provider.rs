//! The provider of the video model behind the C++ callbacks: what a request
//! may ask for, and the payload of a job.

use crate::ffi::{GufoVideoJobsBytes, GufoVideoProvider, ReadUrlFn};
use gufo_ffi::guard;
use gufo_serve_host::{NO_MEMORY, copy};
use gufo_video_parameters::{GufoVideoParameters, Parameters};
use std::ffi::{c_int, c_void};

/// More than any provider's preset has: its parameters are copied.
const MAX_PRESET_NAME: usize = 256;
const MAX_SELECTED_FRAMES: usize = 4096;

/// A callback raised an exception, or gave no answer; with the message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Raised(pub Vec<u8>);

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
unsafe extern "C" fn message<T>(out: *mut c_void, data: *const u8, len: usize) {
    // SAFETY: `ask` pairs this function with a `Reply<T>`; video_jobs.h passes
    // readable bytes.
    unsafe {
        let text = gufo_ffi::input(data, len).unwrap_or_default();
        pass::<T>(out, |reply| reply.message = copy(text).map_err(Raised));
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn url_bytes(out: *mut c_void, data: *const u8, len: usize) {
    // SAFETY: as for `message`.
    unsafe {
        let bytes = gufo_ffi::input(data, len).unwrap_or_default();
        pass::<Vec<u8>>(out, |reply| reply.value = copy(bytes).ok());
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn parameters_passed(out: *mut c_void, parameters: *const GufoVideoParameters) {
    // SAFETY: as for `message`; video_jobs.h passes valid parameters.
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
                reply.message = Err(Raised(NO_MEMORY.to_vec()));
            }
        });
    }
}

/// Runs a call that returns 1, 0 or -1 as video_jobs.h says.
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

/// The callbacks of a service.
pub struct Provider {
    table: GufoVideoProvider,
}

#[allow(unsafe_code)]
impl Provider {
    /// # Safety
    /// The callbacks must stay valid, from any thread.
    pub(crate) unsafe fn new(table: GufoVideoProvider) -> Self {
        Self { table }
    }

    pub fn preset(&self, name: &[u8]) -> Result<Provided<Parameters>, Raised> {
        let preset = self.table.preset.ok_or_else(missing)?;
        // SAFETY: `new` requires valid callbacks; so for every call below.
        let answer = ask(|out| unsafe {
            preset(GufoVideoJobsBytes::new(name), parameters_passed, message::<Parameters>, out)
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
            duration(GufoVideoJobsBytes::new(seconds), &raw mut frames, message::<()>, out)
        })?;
        Ok(answer.map(|_| frames))
    }

    pub fn validate(&self, parameters: &Parameters) -> Result<Provided<()>, Raised> {
        let validate = self.table.validate.ok_or_else(missing)?;
        let lent = parameters.lend();
        // SAFETY: as above; `lent` borrows `parameters` for the call.
        let answer = ask::<()>(|out| unsafe { validate(&raw const lent, message::<()>, out) })?;
        Ok(answer.map(|_| ()))
    }

    /// The bytes of an image data URL, or `None` when it cannot be read, also
    /// for want of memory.
    pub fn read_image_url(&self, url: &[u8]) -> Result<Option<Vec<u8>>, Raised> {
        Self::read_url(self.table.read_image_url, url)
    }

    /// The same for a data URL of an image, a video or an audio file.
    pub fn read_reference_url(&self, url: &[u8]) -> Result<Option<Vec<u8>>, Raised> {
        Self::read_url(self.table.read_reference_url, url)
    }

    fn read_url(read: Option<ReadUrlFn>, url: &[u8]) -> Result<Option<Vec<u8>>, Raised> {
        let read = read.ok_or_else(missing)?;
        // SAFETY: as above.
        let answer = ask(|out| unsafe {
            read(GufoVideoJobsBytes::new(url), url_bytes, message::<Vec<u8>>, out)
        })?;
        Ok(answer.ok().flatten())
    }

    pub fn is_image(&self, bytes: &[u8]) -> bool {
        // SAFETY: as above.
        self.table
            .is_image
            .is_some_and(|is_image| unsafe { is_image(GufoVideoJobsBytes::new(bytes)) })
    }

    /// What the model needs to run a job, for the service that has this
    /// provider.
    pub(crate) fn payload(
        &self,
        prompt: &[u8],
        parameters: &Parameters,
        seed: u64,
    ) -> Result<*mut c_void, Raised> {
        let payload = self.table.payload.ok_or_else(missing)?;
        let lent = parameters.lend();
        let mut reply = Reply::<()> { value: None, message: Ok(Vec::new()) };
        // SAFETY: as above; `lent` borrows `parameters` for the call.
        let payload = unsafe {
            let out = (&raw mut reply).cast();
            payload(GufoVideoJobsBytes::new(prompt), &raw const lent, seed, message::<()>, out)
        };
        if payload.is_null() {
            return Err(reply.message.map_or_else(|raised| raised, Raised));
        }
        Ok(payload)
    }
}
