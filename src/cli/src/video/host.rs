//! What `gufo video` asks the video provider for, over the host's callbacks.

use gufo_program_model::{
    DescribeFn, GenerateFn, GufoCliBytes, GufoCliLoraFile, GufoCliOut, GufoCliVideoRequest,
    PresetFn, ReferenceFramesFn,
};
use std::ffi::c_void;

use gufo_video_parameters::{GufoVideoParameters, Parameters};

use crate::dispatch::error;
use crate::host::out::Given;
use crate::options::lora::VideoLoras;

/// The command line after the preset and its overrides.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Generation {
    pub model: Vec<u8>,
    pub output: Vec<u8>,
    pub first_frame: Vec<u8>,
    pub last_frame: Vec<u8>,
    pub references: Vec<Vec<u8>>,
    pub frames_dir: Vec<u8>,
    pub latents_dir: Vec<u8>,
    /// `None` is the pinned source manifest.
    pub manifest: Option<Vec<u8>>,
    pub prompt: Vec<u8>,
    pub seed: u64,
    pub profile: bool,
    pub parameters: Parameters,
    pub loras: VideoLoras,
}

impl Generation {
    /// The C form, valid while `self` and the lists beside it are.
    fn ffi(&self) -> (GufoCliVideoRequest, Vec<GufoCliLoraFile>, Vec<GufoCliBytes>) {
        let text = |bytes: &Vec<u8>| GufoCliBytes::new(bytes);
        let loras = self.loras.ffi();
        let references: Vec<_> = self.references.iter().map(text).collect();
        let request = GufoCliVideoRequest {
            model: text(&self.model),
            output: text(&self.output),
            first_frame: text(&self.first_frame),
            last_frame: text(&self.last_frame),
            references: references.as_ptr(),
            reference_count: references.len(),
            frames_dir: text(&self.frames_dir),
            latents_dir: text(&self.latents_dir),
            has_manifest: self.manifest.is_some(),
            manifest: self.manifest.as_ref().map_or(GufoCliBytes::EMPTY, text),
            prompt: text(&self.prompt),
            seed: self.seed,
            progress: if self.profile { Some(receive_progress) } else { None },
            parameters: self.parameters.lend(),
            loras: loras.as_ptr(),
            lora_count: loras.len(),
        };
        (request, loras, references)
    }
}

/// A report, or the status and an error, which may be empty.
pub(crate) type Reply = Result<Vec<u8>, (i32, Vec<u8>)>;

const NOT_AVAILABLE: &[u8] = b"video provider 'minimax-h3' not available";
const NOT_REGISTERED: &[u8] = b"MiniMax H3 video provider not registered";
const NO_MEMORY: &[u8] = b"not enough memory for the video preset";

/// `gufo video --profile` reports the progress on standard error.
///
/// # Safety
/// The range is readable for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_progress(phase: GufoCliBytes, completed: i32, total: i32) {
    // SAFETY: as the caller guarantees.
    let phase = unsafe { phase.get() }.unwrap_or_default();
    error(&[&progress_line(phase, completed, total)]);
}

fn progress_line(phase: &[u8], completed: i32, total: i32) -> Vec<u8> {
    [b"h3: ", phase, format!(" {completed}/{total}\n").as_bytes()].concat()
}

/// # Safety
/// `context` is the result slot the call lends, and `parameters` is valid for
/// the call.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_parameters(
    context: *mut c_void,
    parameters: *const GufoVideoParameters,
) {
    // SAFETY: as the caller guarantees.
    unsafe {
        *context.cast::<Option<Option<Parameters>>>() = Some(Parameters::read(&*parameters));
    }
}

/// What handles a generation's reply, and the exit code it gave.
struct Finish<'a> {
    handle: &'a mut dyn FnMut(Reply) -> i32,
    code: Option<i32>,
}

/// # Safety
/// `out` is the `Finish` the call lends; the range is readable for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_failure(out: *mut c_void, status: i32, message: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (finish, message) = unsafe { (&mut *out.cast::<Finish<'_>>(), message.get()) };
    finish.code = Some((finish.handle)(Err((status, message.unwrap_or_default().to_vec()))));
}

/// # Safety
/// `out` is the `Finish` the call lends; the range is readable for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_telemetry(out: *mut c_void, text: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (finish, text) = unsafe { (&mut *out.cast::<Finish<'_>>(), text.get()) };
    finish.code = Some((finish.handle)(Ok(text.unwrap_or_default().to_vec())));
}

/// The parameters of the preset `name`, or an error, which may be empty.
///
/// # Safety
/// `call` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn preset(call: PresetFn, name: &[u8]) -> Result<Parameters, Vec<u8>> {
    let mut slot: Option<Option<Parameters>> = None;
    let mut given = Given::default();
    let context = (&raw mut slot).cast();
    // SAFETY: as the caller guarantees; `name`, `slot` and `given` outlive the
    // call.
    unsafe { call(GufoCliBytes::new(name), context, Some(receive_parameters), given.out()) };
    match (slot, given.failure) {
        (Some(parameters), _) => parameters.ok_or_else(|| NO_MEMORY.to_vec()),
        (None, Some((_, error))) => Err(error),
        (None, None) => Err(NOT_AVAILABLE.to_vec()),
    }
}

/// The frames of a video that follows `references`, when their sound gives its
/// length, or an error.
///
/// # Safety
/// `call` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn reference_frames(
    call: ReferenceFramesFn,
    references: &[Vec<u8>],
) -> Result<Option<i32>, Vec<u8>> {
    let mut given = Given::default();
    let mut frames = 0;
    let references: Vec<_> = references.iter().map(|path| GufoCliBytes::new(path)).collect();
    // SAFETY: as the caller guarantees; the list, `frames` and `given` outlive
    // the call.
    unsafe { call(references.as_ptr(), references.len(), &raw mut frames, given.out()) };
    match given.failure {
        Some((_, error)) => Err(error),
        None => Ok((frames > 0).then_some(frames)),
    }
}

/// The report of valid parameters, or an error, which may be empty.
///
/// # Safety
/// `call` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn describe(
    call: DescribeFn,
    parameters: &Parameters,
    seed: u64,
    prompt_sha256: &str,
) -> Result<Vec<u8>, Vec<u8>> {
    let mut given = Given::default();
    let sha256 = GufoCliBytes::new(prompt_sha256.as_bytes());
    // SAFETY: as the caller guarantees; the arguments and `given` outlive the
    // call.
    unsafe { call(&parameters.lend(), seed, sha256, given.out()) };
    match (given.failure, given.text) {
        (Some((_, error)), _) => Err(error),
        (None, Some(report)) => Ok(report),
        (None, None) => Err(NOT_AVAILABLE.to_vec()),
    }
}

/// Generates the video and returns the exit code `handle` gives for the
/// telemetry report, or for the exit code and an error. The model is loaded
/// until `handle` returns.
///
/// # Safety
/// `call` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn generate(
    call: GenerateFn,
    generation: &Generation,
    handle: &mut dyn FnMut(Reply) -> i32,
) -> i32 {
    let mut finish = Finish { handle, code: None };
    let out = GufoCliOut {
        out: (&raw mut finish).cast(),
        failed: Some(receive_failure),
        text: Some(receive_telemetry),
    };
    let (request, _loras, _references) = generation.ffi();
    // SAFETY: as the caller guarantees; `generation`, the lists and `finish`
    // outlive the call.
    unsafe { call(&request, out) };
    finish.code.unwrap_or_else(|| (finish.handle)(Err((1, NOT_REGISTERED.to_vec()))))
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use gufo_program_model::GufoCliVideoParametersFn;

    #[test]
    fn writes_a_progress_line() {
        assert_eq!(progress_line(b"denoise", 3, 19), b"h3: denoise 3/19\n");
    }

    #[test]
    fn a_call_that_gives_nothing_has_no_provider() {
        unsafe extern "C" fn no_preset(
            _: GufoCliBytes,
            _: *mut c_void,
            _: GufoCliVideoParametersFn,
            _: GufoCliOut,
        ) {
        }
        unsafe extern "C" fn no_report(
            _: *const GufoVideoParameters,
            _: u64,
            _: GufoCliBytes,
            _: GufoCliOut,
        ) {
        }
        unsafe extern "C" fn no_video(request: *const GufoCliVideoRequest, _: GufoCliOut) {
            // SAFETY: the request is lent for the call.
            assert!(unsafe { (*request).progress }.is_some());
        }
        let parameters = Parameters::default();
        // SAFETY: the functions above.
        let (preset, report) =
            unsafe { (preset(no_preset, b"fast"), describe(no_report, &parameters, 1, "")) };
        let text = b"video provider 'minimax-h3' not available";
        assert_eq!((preset.unwrap_err(), report.unwrap_err()), (text.to_vec(), text.to_vec()));
        let generation = Generation {
            model: Vec::new(),
            output: Vec::new(),
            first_frame: Vec::new(),
            last_frame: Vec::new(),
            references: Vec::new(),
            frames_dir: Vec::new(),
            latents_dir: Vec::new(),
            manifest: None,
            prompt: Vec::new(),
            seed: 1,
            profile: true,
            parameters,
            loras: VideoLoras::default(),
        };
        let mut replies = Vec::new();
        let mut handle = |reply| {
            replies.push(reply);
            7
        };
        // SAFETY: as above.
        assert_eq!(unsafe { generate(no_video, &generation, &mut handle) }, 7);
        let text = b"MiniMax H3 video provider not registered".to_vec();
        assert_eq!(replies, [Err((1, text))]);
    }
}
