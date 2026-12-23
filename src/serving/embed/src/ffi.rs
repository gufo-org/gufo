//! The C interface, `include/gufo/embed.h`: a service behind an opaque
//! handle, and the caller's callbacks behind [`Request`] and [`RunnerHost`].

use crate::capability::Capability;
use crate::launch::{LaunchConfig, OpenFailure, RunnerHost, launch, rerank_name};
use crate::prompts::Prompts;
use crate::request::{Outcome, Parts, Raised, Report, Request, RunnerOutcome};
use crate::service::Service;
use gufo_ffi::{guard_or, input, try_box};
use gufo_serve_host::{GufoServeBytes, GufoServeHost, GufoServeWriteFn, HostRef, ServedNames};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::path::Path;

/// The service handle.
pub struct GufoEmbedService {
    service: Service,
}

/// A C enum the caller passes, as a raw integer: a value outside the enum
/// must not become a Rust enum.
pub type GufoEmbedCapability = u32;
pub type GufoEmbedText = u32;
pub type GufoEmbedOpen = u32;

const TEXT_MODEL_ID: u32 = 0;
const TEXT_ERROR: u32 = 1;
const TEXT_DEFAULT_PROMPT_NAME: u32 = 2;
const TEXT_METRICS: u32 = 3;

const OPENED: u32 = 0;
const THREW: u32 = 2;

fn capability(value: GufoEmbedCapability) -> Option<Capability> {
    match value {
        0 => Some(Capability::Embedding),
        1 => Some(Capability::Rerank),
        _ => None,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoEmbedOutcome {
    Ok = 0,
    Cancelled = 1,
    Invalid = 2,
    Failed = 3,
    DeviceLost = 4,
    Raised = 5,
    Internal = 6,
}

impl From<Outcome> for GufoEmbedOutcome {
    fn from(outcome: Outcome) -> Self {
        match outcome {
            Outcome::Ok => Self::Ok,
            Outcome::Cancelled => Self::Cancelled,
            Outcome::Invalid => Self::Invalid,
            Outcome::Failed => Self::Failed,
            Outcome::DeviceLost => Self::DeviceLost,
            Outcome::Raised => Self::Raised,
        }
    }
}

/// A runner's outcome; one it must not give reads as a failure.
fn runner_outcome(value: u32) -> RunnerOutcome {
    match value {
        0 => RunnerOutcome::Ok,
        1 => RunnerOutcome::Cancelled,
        2 => RunnerOutcome::Invalid,
        4 => RunnerOutcome::DeviceLost,
        _ => RunnerOutcome::Failed,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoEmbedFloats {
    pub data: *const f32,
    pub len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoEmbedReport {
    /// A `GufoEmbedOutcome` as a raw integer: the caller writes it.
    pub outcome: u32,
    pub device_lost: bool,
    pub queue_ms: f64,
    pub token_counts: *const usize,
    pub token_count_count: usize,
    pub vectors: *const GufoEmbedFloats,
    pub vector_count: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoEmbedRequest {
    pub context: *mut c_void,
    pub inputs: usize,
    pub text_parts: usize,
    pub image_parts: usize,
    pub audio_parts: usize,
    pub video_parts: usize,
    pub truncate_to: usize,
    pub cancelled: Option<unsafe extern "C" fn(context: *mut c_void) -> c_int>,
    pub run:
        Option<unsafe extern "C" fn(context: *mut c_void, report: *mut GufoEmbedReport) -> bool>,
    pub set_error: Option<unsafe extern "C" fn(context: *mut c_void, message: GufoServeBytes)>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoEmbedPrompt {
    pub name: GufoServeBytes,
    pub prefix: GufoServeBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoEmbedServiceOptions {
    pub capability: GufoEmbedCapability,
    pub names: *const GufoServeBytes,
    pub name_count: usize,
    pub runner_name: GufoServeBytes,
    pub model: GufoServeBytes,
    pub prompts: *const GufoEmbedPrompt,
    pub prompt_count: usize,
    pub default_prompt_name: GufoServeBytes,
    pub error: GufoServeBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoEmbedLaunch {
    pub capability: GufoEmbedCapability,
    pub model: GufoServeBytes,
    pub served_model_names: *const GufoServeBytes,
    pub served_model_name_count: usize,
    pub default_prompt_name: GufoServeBytes,
    pub open: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            model: GufoServeBytes,
            write: GufoServeWriteFn,
            write_ctx: *mut c_void,
        ) -> GufoEmbedOpen,
    >,
    pub open_context: *mut c_void,
}

/// A caller's request with every callback present, for one call.
struct RequestRef<'a> {
    request: &'a GufoEmbedRequest,
    cancelled: unsafe extern "C" fn(*mut c_void) -> c_int,
    run: unsafe extern "C" fn(*mut c_void, *mut GufoEmbedReport) -> bool,
    set_error: unsafe extern "C" fn(*mut c_void, GufoServeBytes),
}

impl<'a> RequestRef<'a> {
    fn new(request: &'a GufoEmbedRequest) -> Option<Self> {
        let GufoEmbedRequest { cancelled, run, set_error, .. } = *request;
        Some(Self { request, cancelled: cancelled?, run: run?, set_error: set_error? })
    }
}

#[allow(unsafe_code)]
impl Request for RequestRef<'_> {
    fn inputs(&self) -> usize {
        self.request.inputs
    }

    fn parts(&self) -> Parts {
        Parts {
            text: self.request.text_parts,
            image: self.request.image_parts,
            audio: self.request.audio_parts,
            video: self.request.video_parts,
        }
    }

    fn truncate_to(&self) -> usize {
        self.request.truncate_to
    }

    fn cancelled(&self) -> Result<bool, Raised> {
        // SAFETY: the caller's callback and context, valid during the call.
        match unsafe { (self.cancelled)(self.request.context) } {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Raised),
        }
    }

    fn run(&self) -> Result<Report<'_>, Raised> {
        let mut report = GufoEmbedReport {
            outcome: GufoEmbedOutcome::Failed as u32,
            device_lost: false,
            queue_ms: -1.0,
            token_counts: std::ptr::null(),
            token_count_count: 0,
            vectors: std::ptr::null(),
            vector_count: 0,
        };
        // SAFETY: as for `cancelled`, with `report` valid for the call.
        if !unsafe { (self.run)(self.request.context, &raw mut report) } {
            return Err(Raised);
        }
        // SAFETY: the caller keeps the ranges it reports until the request
        // returns, which `self` does not outlive.
        let (counts, vectors) = unsafe {
            (
                input(report.token_counts, report.token_count_count),
                input(report.vectors, report.vector_count),
            )
        };
        let vectors = vectors.unwrap_or_default().iter().map(|vector| {
            // SAFETY: as above, for each vector.
            unsafe { input(vector.data, vector.len) }.unwrap_or_default()
        });
        Ok(Report {
            outcome: runner_outcome(report.outcome),
            device_lost: report.device_lost,
            queue_ms: report.queue_ms,
            token_counts: counts.unwrap_or_default(),
            vectors: vectors.collect(),
        })
    }

    fn set_error(&self, message: &[u8]) {
        // SAFETY: as for `cancelled`, with a range that outlives the call.
        unsafe { (self.set_error)(self.request.context, GufoServeBytes::new(message)) }
    }
}

/// Copies C byte ranges; `None` for an invalid range.
///
/// # Safety
/// `items` holds `count` ranges, each as `gufo_ffi::input` requires.
#[allow(unsafe_code)]
unsafe fn copied(items: *const GufoServeBytes, count: usize) -> Option<Vec<Vec<u8>>> {
    // SAFETY: as the caller guarantees.
    let items = unsafe { input(items, count) }?;
    // SAFETY: as the caller guarantees, for each range.
    items.iter().map(|item| unsafe { item.get() }.map(<[u8]>::to_vec)).collect()
}

/// Creates a service; null after an internal failure.
///
/// # Safety
/// `options` and its ranges are valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_new(
    options: *const GufoEmbedServiceOptions,
) -> *mut GufoEmbedService {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: as the caller guarantees.
        let options = unsafe { options.as_ref() }?;
        let capability = capability(options.capability)?;
        // SAFETY: as the caller guarantees, for every range below.
        let (mut names, prompts, default_name, error) = unsafe {
            let mut prompts = BTreeMap::new();
            for prompt in input(options.prompts, options.prompt_count)? {
                prompts.insert(prompt.name.get()?.to_vec(), prompt.prefix.get()?.to_vec());
            }
            (
                ServedNames::new(copied(options.names, options.name_count)?),
                prompts,
                options.default_prompt_name.get()?.to_vec(),
                options.error.get()?.to_vec(),
            )
        };
        let runner = if error.is_empty() { Ok(()) } else { Err(error) };
        if capability == Capability::Rerank && runner.is_ok() {
            // SAFETY: as above.
            let (runner_name, model) =
                unsafe { (options.runner_name.get()?.to_vec(), options.model.get()?) };
            names.primary = rerank_name(names.primary, runner_name, model);
        }
        let prompts = Prompts { by_name: prompts, default_name };
        let service = Service::new(capability, names, prompts, runner);
        Some(try_box(GufoEmbedService { service }))
    })
}

gufo_ffi::export_free! {
    /// Frees a service from `gufo_embed_service_new` or `gufo_embed_launch`.
    /// No request is running.
    gufo_embed_service_free(GufoEmbedService)
}

/// `call` with the service behind `service`, or `fallback`.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
unsafe fn with<T: Copy>(
    service: *const GufoEmbedService,
    fallback: T,
    call: impl FnOnce(&Service) -> Option<T>,
) -> T {
    // SAFETY: as the caller guarantees.
    guard_or(fallback, || call(&unsafe { service.as_ref() }?.service))
}

/// Whether requests can run.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_ready(service: *const GufoEmbedService) -> bool {
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, |service| Some(service.ready().is_ok())) }
}

/// Whether a request reported its device lost.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_device_lost(service: *const GufoEmbedService) -> bool {
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, |service| Some(service.device_lost())) }
}

/// Whether a request may ask for the model `name`.
///
/// # Safety
/// `service` is null or live, and `name` valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_serves(
    service: *const GufoEmbedService,
    name: GufoServeBytes,
) -> bool {
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, |service| Some(service.names().serves(name.get()?))) }
}

/// Writes one of the service's texts in one call.
///
/// # Safety
/// `service` is null or live; `write` is null or valid with `write_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_text(
    service: *const GufoEmbedService,
    text: GufoEmbedText,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> bool {
    let call = |service: &Service| {
        let text: Cow<'_, [u8]> = match text {
            TEXT_MODEL_ID => Cow::Borrowed(&service.names().primary),
            TEXT_ERROR => Cow::Borrowed(service.ready().err().unwrap_or_default()),
            TEXT_DEFAULT_PROMPT_NAME => Cow::Borrowed(&service.prompts().default_name),
            TEXT_METRICS => Cow::Owned(service.render_metrics().into_bytes()),
            _ => return None,
        };
        // SAFETY: the caller's callback and context, with a live range.
        unsafe { write?(write_ctx, gufo_ffi::pointer(&text), text.len()) };
        Some(true)
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, call) }
}

/// Writes each alias in one call.
///
/// # Safety
/// As `gufo_embed_service_text`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_aliases(
    service: *const GufoEmbedService,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> bool {
    let call = |service: &Service| {
        let write = write?;
        for alias in &service.names().aliases {
            // SAFETY: the caller's callback and context, with a live range.
            unsafe { write(write_ctx, gufo_ffi::pointer(alias), alias.len()) };
        }
        Some(true)
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, call) }
}

/// Writes the prefix registered under `name`; false when there is none.
///
/// # Safety
/// As `gufo_embed_service_text`, with `name` valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_prompt(
    service: *const GufoEmbedService,
    name: GufoServeBytes,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> bool {
    let call = |service: &Service| {
        // SAFETY: as the caller guarantees.
        let prefix = service.prompts().by_name.get(unsafe { name.get() }?)?;
        // SAFETY: the caller's callback and context, with a live range.
        unsafe { write?(write_ctx, gufo_ffi::pointer(prefix), prefix.len()) };
        Some(true)
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, call) }
}

/// Runs one request on the calling thread and counts it.
///
/// # Safety
/// `service` is null or live. `request` is null or valid for the call, with
/// its callbacks as embed.h requires.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_run(
    service: *const GufoEmbedService,
    request: *const GufoEmbedRequest,
) -> GufoEmbedOutcome {
    let call = |service: &Service| {
        // SAFETY: as the caller guarantees.
        let request = RequestRef::new(unsafe { request.as_ref() }?)?;
        Some(service.run(&request).into())
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, GufoEmbedOutcome::Internal, call) }
}

/// The launch's `open` callback.
struct Runners<'a> {
    open: unsafe extern "C" fn(
        *mut c_void,
        GufoServeBytes,
        GufoServeWriteFn,
        *mut c_void,
    ) -> GufoEmbedOpen,
    launch: &'a GufoEmbedLaunch,
}

/// Appends to the `Vec<u8>` behind `context`.
#[allow(unsafe_code)]
unsafe extern "C" fn append(context: *mut c_void, data: *const u8, len: usize) {
    gufo_ffi::guard((), || {
        // SAFETY: `Runners::open` passes this context, and its callee
        // `len` readable bytes.
        let (out, bytes) = unsafe { (context.cast::<Vec<u8>>().as_mut(), input(data, len)) };
        if let (Some(out), Some(bytes)) = (out, bytes) {
            out.extend_from_slice(bytes);
        }
    });
}

impl RunnerHost for Runners<'_> {
    #[allow(unsafe_code)]
    fn open(&self, model: &[u8]) -> Result<Vec<u8>, OpenFailure> {
        let mut text = Vec::new();
        let context = (&raw mut text).cast();
        // SAFETY: the caller's callback and context, with `model` and `text`
        // valid for the call.
        let opened = unsafe {
            (self.open)(self.launch.open_context, GufoServeBytes::new(model), append, context)
        };
        match opened {
            OPENED => Ok(text),
            THREW => Err(OpenFailure::Threw(text)),
            // REFUSED, or a value outside the enum.
            _ => Err(OpenFailure::Refused(text)),
        }
    }
}

/// The path C++ names with `bytes`.
#[cfg(unix)]
fn path(bytes: &[u8]) -> Cow<'_, Path> {
    use std::os::unix::ffi::OsStrExt;
    Cow::Borrowed(Path::new(std::ffi::OsStr::from_bytes(bytes)))
}

/// The path C++ names with `bytes`.
#[cfg(not(unix))]
fn path(bytes: &[u8]) -> Cow<'_, Path> {
    Cow::Owned(String::from_utf8_lossy(bytes).into_owned().into())
}

/// Runs a launch; sets `service` when the server should start.
///
/// # Safety
/// `host` and `launch` are null or valid for the call with their ranges and
/// callbacks; `service` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_launch(
    host: *const GufoServeHost,
    launch: *const GufoEmbedLaunch,
    service: *mut *mut GufoEmbedService,
) -> i32 {
    const INTERNAL: i32 = -1;
    guard_or(INTERNAL, || {
        // SAFETY: as the caller guarantees, here and for the ranges below.
        let (host, options, service) =
            unsafe { (HostRef::from_ptr(host)?, launch.as_ref()?, service.as_mut()?) };
        *service = std::ptr::null_mut();
        // SAFETY: as above.
        let (model, names, default_prompt_name) = unsafe {
            (
                options.model.get()?,
                copied(options.served_model_names, options.served_model_name_count)?,
                options.default_prompt_name.get()?,
            )
        };
        let config = LaunchConfig {
            model,
            model_path: &path(model),
            served_model_names: ServedNames::new(names),
            default_prompt_name,
        };
        let runners = Runners { open: options.open?, launch: options };
        match self::launch(capability(options.capability)?, &host, &runners, config) {
            Ok(loaded) => {
                *service = try_box(GufoEmbedService { service: loaded });
                (!service.is_null()).then_some(0)
            }
            Err(exit) => Some(exit.0),
        }
    })
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    unsafe extern "C" fn never(_: *mut c_void) -> c_int {
        0
    }
    unsafe extern "C" fn garbled(_: *mut c_void) -> c_int {
        7
    }
    unsafe extern "C" fn answers(context: *mut c_void, report: *mut GufoEmbedReport) -> bool {
        // SAFETY: the tests pass a report as the context.
        unsafe { *report = *context.cast::<GufoEmbedReport>() };
        true
    }
    unsafe extern "C" fn raises(_: *mut c_void, _: *mut GufoEmbedReport) -> bool {
        false
    }
    unsafe extern "C" fn ignore(_: *mut c_void, _: GufoServeBytes) {}

    fn new(options: &GufoEmbedServiceOptions) -> *mut GufoEmbedService {
        // SAFETY: the options live through the call.
        unsafe { gufo_embed_service_new(options) }
    }

    fn options(names: &[GufoServeBytes]) -> GufoEmbedServiceOptions {
        GufoEmbedServiceOptions {
            capability: 0,
            names: names.as_ptr(),
            name_count: names.len(),
            runner_name: GufoServeBytes::EMPTY,
            model: GufoServeBytes::EMPTY,
            prompts: null(),
            prompt_count: 0,
            default_prompt_name: GufoServeBytes::EMPTY,
            error: GufoServeBytes::EMPTY,
        }
    }

    fn read(service: *const GufoEmbedService, which: u32) -> Option<Vec<u8>> {
        let mut out = Vec::<u8>::new();
        // SAFETY: `append` takes a `Vec<u8>` that outlives the call.
        let ok =
            unsafe { gufo_embed_service_text(service, which, Some(append), (&raw mut out).cast()) };
        ok.then_some(out)
    }

    #[test]
    fn a_handle_answers_with_its_texts() {
        let names = [GufoServeBytes::new(b"m\xff"), GufoServeBytes::new(b"alias")];
        let service = new(&options(&names));
        assert_eq!(read(service, TEXT_MODEL_ID).as_deref(), Some(&b"m\xff"[..]));
        assert_eq!(read(service, TEXT_ERROR).as_deref(), Some(&b""[..]));
        assert!(read(service, TEXT_METRICS).is_some_and(|text| text.starts_with(b"# HELP ")));
        assert_eq!(read(service, 9), None, "an unknown text");
        assert_eq!(read(null(), TEXT_MODEL_ID), None);
        // SAFETY: the handle is live until it is freed here, once.
        unsafe {
            assert!(gufo_embed_service_ready(service));
            assert!(gufo_embed_service_serves(service, GufoServeBytes::new(b"alias")));
            assert!(!gufo_embed_service_serves(service, GufoServeBytes { data: null(), len: 3 }));
            assert!(!gufo_embed_service_aliases(service, None, null_mut()));
            gufo_embed_service_free(service);
            gufo_embed_service_free(null_mut());
        }
    }

    #[test]
    fn broken_options_give_no_service() {
        assert!(new(&GufoEmbedServiceOptions { capability: 2, ..options(&[]) }).is_null());
        assert!(
            new(&GufoEmbedServiceOptions { name_count: 1, names: null(), ..options(&[]) })
                .is_null()
        );
        // SAFETY: null is accepted.
        assert!(unsafe { gufo_embed_service_new(null()) }.is_null());
    }

    #[test]
    fn a_run_reads_the_report_in_place() {
        let service = new(&options(&[]));
        let (values, counts) = ([0.5f32, 1.0], [4usize]);
        let vectors = [GufoEmbedFloats { data: values.as_ptr(), len: 2 }];
        let good = GufoEmbedReport {
            outcome: 0,
            device_lost: false,
            queue_ms: -1.0,
            token_counts: counts.as_ptr(),
            token_count_count: 1,
            vectors: vectors.as_ptr(),
            vector_count: 1,
        };
        let run = |mut report: GufoEmbedReport, edit: fn(&mut GufoEmbedRequest)| {
            let mut request = GufoEmbedRequest {
                context: (&raw mut report).cast(),
                inputs: 1,
                text_parts: 1,
                image_parts: 0,
                audio_parts: 0,
                video_parts: 0,
                truncate_to: 0,
                cancelled: Some(never),
                run: Some(answers),
                set_error: Some(ignore),
            };
            edit(&mut request);
            // SAFETY: the request, its report and the service are live.
            unsafe { gufo_embed_service_run(service, &request) }
        };
        assert_eq!(run(good, |_| {}), GufoEmbedOutcome::Ok);
        // Null ranges with a length read as nothing.
        assert_eq!(
            run(GufoEmbedReport { vectors: null(), ..good }, |_| {}),
            GufoEmbedOutcome::Failed
        );
        for (outcome, expected) in [
            (1, GufoEmbedOutcome::Cancelled),
            (2, GufoEmbedOutcome::Invalid),
            (3, GufoEmbedOutcome::Failed),
            (5, GufoEmbedOutcome::Failed),
            (99, GufoEmbedOutcome::Failed),
            (4, GufoEmbedOutcome::DeviceLost),
        ] {
            assert_eq!(run(GufoEmbedReport { outcome, ..good }, |_| {}), expected);
        }
        // SAFETY: freed once, after its last use.
        unsafe { gufo_embed_service_free(service) };
    }

    #[test]
    fn a_failed_callback_raises_and_a_missing_one_is_internal() {
        let service = new(&options(&[]));
        let request = GufoEmbedRequest {
            context: null_mut(),
            inputs: 1,
            text_parts: 1,
            image_parts: 0,
            audio_parts: 0,
            video_parts: 0,
            truncate_to: 0,
            cancelled: Some(never),
            run: Some(raises),
            set_error: Some(ignore),
        };
        // SAFETY: the callbacks here ignore their context.
        let run = |request: &GufoEmbedRequest| unsafe { gufo_embed_service_run(service, request) };
        assert_eq!(run(&request), GufoEmbedOutcome::Raised);
        assert_eq!(
            run(&GufoEmbedRequest { cancelled: Some(garbled), ..request }),
            GufoEmbedOutcome::Raised
        );
        assert_eq!(run(&GufoEmbedRequest { run: None, ..request }), GufoEmbedOutcome::Internal);
        // SAFETY: null is accepted; the service is freed once.
        unsafe {
            assert_eq!(gufo_embed_service_run(null(), &request), GufoEmbedOutcome::Internal);
            assert_eq!(gufo_embed_service_run(service, null()), GufoEmbedOutcome::Internal);
            let mut started = null_mut();
            assert_eq!(gufo_embed_launch(null(), null(), &mut started), -1);
            assert!(started.is_null());
            gufo_embed_service_free(service);
        }
    }
}
