//! What `gufo video` asks the video provider for, over the host's callbacks.

use std::ffi::c_void;

use gufo_video_parameters::{GufoVideoParameters, Parameters};

use crate::abi::GufoCliBytes;

/// The command line after the preset and its overrides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Generation {
    pub model: Vec<u8>,
    pub output: Vec<u8>,
    pub first_frame: Vec<u8>,
    pub last_frame: Vec<u8>,
    pub frames_dir: Vec<u8>,
    pub latents_dir: Vec<u8>,
    /// `None` is the pinned source manifest.
    pub manifest: Option<Vec<u8>>,
    pub prompt: Vec<u8>,
    pub seed: u64,
    pub profile: bool,
    pub parameters: Parameters,
}

#[repr(C)]
pub struct GufoCliVideoRequest {
    pub model: GufoCliBytes,
    pub output: GufoCliBytes,
    pub first_frame: GufoCliBytes,
    pub last_frame: GufoCliBytes,
    pub frames_dir: GufoCliBytes,
    pub latents_dir: GufoCliBytes,
    pub has_manifest: bool,
    pub manifest: GufoCliBytes,
    pub prompt: GufoCliBytes,
    pub seed: u64,
    pub profile: bool,
    pub parameters: GufoVideoParameters,
}

pub type GufoCliVideoPresetResultFn =
    Option<unsafe extern "C" fn(*mut c_void, *const GufoVideoParameters, GufoCliBytes)>;
pub type GufoCliVideoPresetFn =
    Option<unsafe extern "C" fn(GufoCliBytes, *mut c_void, GufoCliVideoPresetResultFn)>;
pub type GufoCliVideoResultFn = Option<unsafe extern "C" fn(*mut c_void, i32, GufoCliBytes)>;
pub type GufoCliVideoDescribeFn = Option<
    unsafe extern "C" fn(
        *const GufoVideoParameters,
        u64,
        GufoCliBytes,
        *mut c_void,
        GufoCliVideoResultFn,
    ),
>;
pub type GufoCliVideoGenerateFn =
    Option<unsafe extern "C" fn(*const GufoCliVideoRequest, *mut c_void, GufoCliVideoResultFn)>;

impl Generation {
    /// The C form, valid while `self` is.
    fn ffi(&self) -> GufoCliVideoRequest {
        let text = |bytes: &Vec<u8>| GufoCliBytes::new(bytes);
        GufoCliVideoRequest {
            model: text(&self.model),
            output: text(&self.output),
            first_frame: text(&self.first_frame),
            last_frame: text(&self.last_frame),
            frames_dir: text(&self.frames_dir),
            latents_dir: text(&self.latents_dir),
            has_manifest: self.manifest.is_some(),
            manifest: self.manifest.as_ref().map_or(GufoCliBytes::EMPTY, text),
            prompt: text(&self.prompt),
            seed: self.seed,
            profile: self.profile,
            parameters: self.parameters.lend(),
        }
    }
}

/// A report, or the status and an error, which may be empty.
pub(crate) type Reply = Result<Vec<u8>, (i32, Vec<u8>)>;

const NO_RESULT: &[u8] = b"internal error in gufo video";
const NO_MEMORY: &[u8] = b"not enough memory for the video preset";

/// # Safety
/// `context` is the result slot the call lends; `parameters` is null or
/// valid, and the ranges are readable, for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_preset(
    context: *mut c_void,
    parameters: *const GufoVideoParameters,
    error: GufoCliBytes,
) {
    // SAFETY: as the caller guarantees.
    let (slot, parameters) = unsafe {
        (&mut *context.cast::<Option<Result<Parameters, Vec<u8>>>>(), parameters.as_ref())
    };
    *slot = Some(match parameters {
        Some(parameters) => {
            // SAFETY: as the caller guarantees.
            unsafe { Parameters::read(parameters) }.ok_or_else(|| NO_MEMORY.to_vec())
        }
        // SAFETY: as the caller guarantees.
        None => Err(unsafe { error.get() }.unwrap_or_default().to_vec()),
    });
}

/// # Safety
/// `context` is the result slot the call lends; the range is readable for
/// the call.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_text(context: *mut c_void, status: i32, text: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    unsafe { *context.cast::<Option<Reply>>() = Some(reply(status, text)) };
}

/// # Safety
/// The range is readable.
#[allow(unsafe_code)]
unsafe fn reply(status: i32, text: GufoCliBytes) -> Reply {
    // SAFETY: as the caller guarantees.
    let text = unsafe { text.get() }.unwrap_or_default().to_vec();
    if status == 0 { Ok(text) } else { Err((status, text)) }
}

/// What handles a generation's reply, and the exit code it gave.
struct Finish<'a> {
    handle: &'a mut dyn FnMut(Reply) -> i32,
    code: Option<i32>,
}

/// # Safety
/// `context` is the `Finish` the call lends; the range is readable for the
/// call.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_generated(context: *mut c_void, status: i32, text: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (finish, reply) = unsafe { (&mut *context.cast::<Finish<'_>>(), reply(status, text)) };
    finish.code = Some((finish.handle)(reply));
}

/// The parameters of the preset `name`, or an error, which may be empty.
///
/// # Safety
/// `call` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn preset(
    call: unsafe extern "C" fn(GufoCliBytes, *mut c_void, GufoCliVideoPresetResultFn),
    name: &[u8],
) -> Result<Parameters, Vec<u8>> {
    let mut slot: Option<Result<Parameters, Vec<u8>>> = None;
    // SAFETY: as the caller guarantees; `name` and `slot` outlive the call.
    unsafe { call(GufoCliBytes::new(name), (&raw mut slot).cast(), Some(receive_preset)) };
    slot.unwrap_or_else(|| Err(NO_RESULT.to_vec()))
}

/// The report of valid parameters, or an error, which may be empty.
///
/// # Safety
/// `call` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn describe(
    call: unsafe extern "C" fn(
        *const GufoVideoParameters,
        u64,
        GufoCliBytes,
        *mut c_void,
        GufoCliVideoResultFn,
    ),
    parameters: &Parameters,
    seed: u64,
    prompt_sha256: &str,
) -> Result<Vec<u8>, Vec<u8>> {
    let mut slot: Option<Reply> = None;
    let sha256 = GufoCliBytes::new(prompt_sha256.as_bytes());
    // SAFETY: as the caller guarantees; the arguments and `slot` outlive the
    // call.
    unsafe {
        call(&parameters.lend(), seed, sha256, (&raw mut slot).cast(), Some(receive_text));
    }
    slot.unwrap_or_else(|| Err((2, NO_RESULT.to_vec()))).map_err(|(_, error)| error)
}

/// Generates the video and returns the exit code `handle` gives for the
/// telemetry report, or for the exit code and an error. The model is loaded
/// until `handle` returns.
///
/// # Safety
/// `call` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn generate(
    call: unsafe extern "C" fn(*const GufoCliVideoRequest, *mut c_void, GufoCliVideoResultFn),
    generation: &Generation,
    handle: &mut dyn FnMut(Reply) -> i32,
) -> i32 {
    let mut finish = Finish { handle, code: None };
    // SAFETY: as the caller guarantees; `generation` and `finish` outlive the
    // call.
    unsafe { call(&generation.ffi(), (&raw mut finish).cast(), Some(receive_generated)) };
    finish.code.unwrap_or_else(|| (finish.handle)(Err((1, NO_RESULT.to_vec()))))
}
