//! The C ABI: the host table and `gufo_cli_main`; see include/gufo/cli.h.

use std::ffi::c_void;
use std::io::{self, Write};

use gufo_extension_manager::{
    GufoExtensionBytes, GufoExtensionConfig, GufoExtensionHost, GufoExtensionStatus, extension_run,
    model_resolve_arguments, model_run,
};

use crate::bench::GufoCliBenchRequest;
use crate::diagnose::GufoCliDiagnoseRequest;
use crate::dispatch::{Host, Registry, dispatch};
use crate::prompt::{GufoCliTextRequest, TextCommand};
use crate::provider::Declared;
use crate::serve::GufoCliServeRequest;
use crate::values::{GufoCliUnsigned, unsigned};
use crate::{bench, decide, prompt, serve, speak, transcribe, video};

/// `GufoCliBytes`: a byte range borrowed for the call.
pub use gufo_ffi::Text as GufoCliBytes;

pub type GufoCliBannerFn = Option<unsafe extern "C" fn(options: *const GufoCliBytes, count: usize)>;
pub type GufoCliPrintFn = Option<unsafe extern "C" fn()>;
pub type GufoCliOpenRegistryFn = Option<unsafe extern "C" fn() -> *mut c_void>;
pub type GufoCliCloseRegistryFn = Option<unsafe extern "C" fn(registry: *mut c_void)>;

/// An option a provider declares for a command.
#[repr(C)]
pub struct GufoCliProviderOption {
    pub name: GufoCliBytes,
    pub boolean: bool,
    pub value_hint: GufoCliBytes,
    pub description: GufoCliBytes,
}

pub type GufoCliProviderOptionFn =
    Option<unsafe extern "C" fn(context: *mut c_void, option: *const GufoCliProviderOption)>;
pub type GufoCliProviderOptionsFn = Option<
    unsafe extern "C" fn(
        registry: *mut c_void,
        command: GufoCliBytes,
        context: *mut c_void,
        add: GufoCliProviderOptionFn,
    ),
>;
pub type GufoCliParseFloatFn =
    Option<unsafe extern "C" fn(text: GufoCliBytes, value: *mut f32) -> bool>;

#[repr(C)]
pub struct GufoCliDecideRequest {
    pub model: GufoCliBytes,
    pub mmproj: GufoCliBytes,
    pub request: GufoCliBytes,
    pub context: u64,
    pub jsonl: bool,
    pub provider_options: *const GufoCliBytes,
    pub provider_option_count: usize,
}

#[repr(C)]
pub struct GufoCliTranscribeRequest {
    pub model: GufoCliBytes,
    pub mmproj: GufoCliBytes,
    pub audio: GufoCliBytes,
    pub language: GufoCliBytes,
    pub prompt: GufoCliBytes,
    pub format: GufoCliBytes,
    pub max_tokens: GufoCliUnsigned,
    pub context: u64,
    pub repeat: u64,
    pub warmup: u64,
    pub live: bool,
    pub positionals: *const GufoCliBytes,
    pub positional_count: usize,
    pub provider_options: *const GufoCliBytes,
    pub provider_option_count: usize,
}

#[repr(C)]
pub struct GufoCliSpeakRequest {
    pub model: GufoCliBytes,
    pub mmproj: GufoCliBytes,
    pub text: GufoCliBytes,
    pub audio: GufoCliBytes,
    pub mode: GufoCliBytes,
    pub system: GufoCliBytes,
    pub tools: GufoCliBytes,
    pub reasoning: bool,
    pub language: GufoCliBytes,
    pub voice: GufoCliBytes,
    pub output: GufoCliBytes,
    pub format: GufoCliBytes,
    pub max_frames: u64,
    pub context: u64,
    pub temperature: f32,
    pub top_k: i32,
    pub seed: u64,
    pub positionals: *const GufoCliBytes,
    pub positional_count: usize,
}

/// An `int` override; `set` false keeps the preset's value.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliVideoOverride {
    pub set: bool,
    pub value: i32,
}

#[repr(C)]
pub struct GufoCliVideoRequest {
    pub model: GufoCliBytes,
    pub output: GufoCliBytes,
    pub preset: GufoCliBytes,
    pub first_frame: GufoCliBytes,
    pub last_frame: GufoCliBytes,
    pub seed: u64,
    pub width: GufoCliVideoOverride,
    pub height: GufoCliVideoOverride,
    pub output_width: GufoCliVideoOverride,
    pub output_height: GufoCliVideoOverride,
    pub frames: GufoCliVideoOverride,
    pub steps: GufoCliVideoOverride,
    pub blocks: GufoCliVideoOverride,
    pub reuse: GufoCliVideoOverride,
    pub kernel: GufoCliBytes,
    pub has_selected_frames: bool,
    pub selected_frames: GufoCliBytes,
    pub frames_dir: GufoCliBytes,
    pub latents_dir: GufoCliBytes,
    pub no_audio: bool,
    pub no_mux: bool,
    pub has_manifest: bool,
    pub manifest: GufoCliBytes,
    pub parameters: GufoCliBytes,
    pub report: GufoCliBytes,
    pub profile: bool,
    pub prompt: GufoCliBytes,
    pub loras: *const GufoCliBytes,
    pub lora_count: usize,
}

pub type GufoCliDecideFn = Option<
    unsafe extern "C" fn(registry: *mut c_void, request: *const GufoCliDecideRequest) -> i32,
>;
pub type GufoCliTranscribeFn = Option<
    unsafe extern "C" fn(registry: *mut c_void, request: *const GufoCliTranscribeRequest) -> i32,
>;
pub type GufoCliSpeakFn = Option<unsafe extern "C" fn(request: *const GufoCliSpeakRequest) -> i32>;
pub type GufoCliVideoFn = Option<
    unsafe extern "C" fn(request: *const GufoCliVideoRequest, print_usage: *mut bool) -> i32,
>;
pub type GufoCliServeFn = Option<
    unsafe extern "C" fn(
        registry: *mut c_void,
        request: *const GufoCliServeRequest,
        print_usage: *mut bool,
    ) -> i32,
>;
pub type GufoCliTextFn = Option<
    unsafe extern "C" fn(
        registry: *mut c_void,
        request: *const GufoCliTextRequest,
        print_usage: *mut bool,
    ) -> i32,
>;
pub type GufoCliBenchFn = Option<
    unsafe extern "C" fn(
        registry: *mut c_void,
        request: *const GufoCliBenchRequest,
        print_usage: *mut bool,
    ) -> i32,
>;
pub type GufoCliProbeFn = Option<unsafe extern "C" fn() -> i32>;
pub type GufoCliDiagnoseFn =
    Option<unsafe extern "C" fn(request: *const GufoCliDiagnoseRequest) -> i32>;

#[repr(C)]
pub struct GufoCliHost {
    pub release_version: GufoCliBytes,
    pub revision: GufoCliBytes,
    pub eval_source_data: GufoCliBytes,
    pub eval_installed_data: GufoCliBytes,
    pub print_banner: GufoCliBannerFn,
    pub print_extension_diagnostics: GufoCliPrintFn,
    pub prompt: GufoCliTextFn,
    pub chat: GufoCliTextFn,
    pub bench: GufoCliBenchFn,
    pub diagnose: GufoCliDiagnoseFn,
    pub probe: GufoCliProbeFn,
    pub extension_config: *const GufoExtensionConfig,
    pub extension_host: *const GufoExtensionHost,
    pub disable_extension_modules: GufoCliPrintFn,
    pub open_registry: GufoCliOpenRegistryFn,
    pub close_registry: GufoCliCloseRegistryFn,
    pub provider_options: GufoCliProviderOptionsFn,
    pub parse_float: GufoCliParseFloatFn,
    pub decide: GufoCliDecideFn,
    pub transcribe: GufoCliTranscribeFn,
    pub speak: GufoCliSpeakFn,
    pub video: GufoCliVideoFn,
    pub parse_float_chars: GufoCliParseFloatFn,
    pub prepare_serve_process: GufoCliPrintFn,
    pub serve: GufoCliServeFn,
}

/// The host after its byte ranges and callbacks were checked.
struct CheckedHost<'a> {
    host: &'a GufoCliHost,
    release_version: &'a [u8],
    revision: &'a [u8],
    eval_source_data: &'a [u8],
    eval_installed_data: &'a [u8],
}

#[allow(unsafe_code)]
impl CheckedHost<'_> {
    /// Writes `text` to standard error through the extension host, as
    /// `std::cerr`, which flushes the commands' `std::cout` output first.
    fn error(&self, text: &[u8]) {
        flush();
        // SAFETY: gufo_cli_main checked the host; its callbacks may be called.
        let host = unsafe { &*self.host.extension_host };
        if let Some(write) = host.write {
            // SAFETY: the host's callback with its context; `text` outlives
            // the call.
            unsafe { write(host.context, 2, GufoExtensionBytes::new(text)) };
        }
    }

    /// The exit code of a `gufo extension` or `gufo model` run, after the
    /// error of a failed one, as RunExtension and RunModel printed it.
    fn finish(&self, (status, code): (GufoExtensionStatus, i32), command: &[u8]) -> i32 {
        match status {
            GufoExtensionStatus::Ok => return code,
            GufoExtensionStatus::NoMemory => self.error(b"Error: std::bad_alloc\n"),
            _ => self.error(&[&b"Error: internal error in gufo "[..], command, b"\n"].concat()),
        }
        1
    }
}

fn texts(args: &[&[u8]]) -> Vec<GufoCliBytes> {
    args.iter().map(|arg| GufoCliBytes::new(arg)).collect()
}

fn owned_texts(args: &[Vec<u8>]) -> Vec<GufoCliBytes> {
    args.iter().map(|arg| GufoCliBytes::new(arg)).collect()
}

fn video_override(value: Option<i32>) -> GufoCliVideoOverride {
    GufoCliVideoOverride { set: value.is_some(), value: value.unwrap_or(0) }
}

/// Collects the options `provider_options` reports.
///
/// # Safety
/// `context` is the `Vec<Declared>` the call lends; `option` points to a
/// valid value whose byte ranges are readable for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn add_provider_option(
    context: *mut c_void,
    option: *const GufoCliProviderOption,
) {
    // SAFETY: as the caller guarantees; nothing here unwinds but allocation
    // failure, which aborts.
    let (declared, option) = unsafe { (&mut *context.cast::<Vec<Declared>>(), &*option) };
    // SAFETY: as the caller guarantees.
    let bytes = |text: GufoCliBytes| unsafe { text.get() }.unwrap_or_default().to_vec();
    declared.push(Declared {
        name: bytes(option.name),
        boolean: option.boolean,
        hint: bytes(option.value_hint),
        description: bytes(option.description),
    });
}

/// The options `list` (a `GufoCliProviderOptionsFn`) reports for `command`.
///
/// # Safety
/// `list` may be called with `registry`.
#[allow(unsafe_code)]
pub(crate) unsafe fn list_provider_options(
    list: unsafe extern "C" fn(*mut c_void, GufoCliBytes, *mut c_void, GufoCliProviderOptionFn),
    registry: *mut c_void,
    command: &[u8],
) -> Vec<Declared> {
    let mut declared: Vec<Declared> = Vec::new();
    // SAFETY: as the caller guarantees; `declared` and `command` outlive the
    // call.
    unsafe {
        list(
            registry,
            GufoCliBytes::new(command),
            (&raw mut declared).cast(),
            Some(add_provider_option),
        )
    };
    declared
}

/// `text` read by `parse` (a `GufoCliParseFloatFn`).
///
/// # Safety
/// `parse` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn read_float(
    parse: unsafe extern "C" fn(GufoCliBytes, *mut f32) -> bool,
    text: &[u8],
) -> Option<f32> {
    let mut value = 0.0f32;
    // SAFETY: as the caller guarantees; `text` and `value` outlive the call.
    unsafe { parse(GufoCliBytes::new(text), &mut value) }.then_some(value)
}

/// Rust's buffered output goes out before C++ writes to the same streams.
pub(crate) fn flush() {
    let _ = io::stdout().flush();
    let _ = io::stderr().flush();
}

#[allow(unsafe_code)]
impl Host for CheckedHost<'_> {
    fn release_version(&self) -> &[u8] {
        self.release_version
    }
    fn revision(&self) -> &[u8] {
        self.revision
    }
    fn eval_source_data(&self) -> &[u8] {
        self.eval_source_data
    }
    fn eval_installed_data(&self) -> &[u8] {
        self.eval_installed_data
    }
    fn print_banner(&self, options: &[&[u8]]) {
        let options = texts(options);
        flush();
        if let Some(print) = self.host.print_banner {
            // SAFETY: the host provides a valid callback; the ranges are
            // borrowed for the call.
            unsafe { print(options.as_ptr(), options.len()) }
        }
    }
    fn print_extension_diagnostics(&self) {
        flush();
        if let Some(print) = self.host.print_extension_diagnostics {
            // SAFETY: the host provides a valid callback.
            unsafe { print() }
        }
    }
    fn diagnose(&self, request: &crate::diagnose::Request) -> i32 {
        let Some(run) = self.host.diagnose else {
            // gufo_cli_main checked every callback.
            unreachable!("missing diagnose callback");
        };
        let request = request.ffi();
        flush();
        // SAFETY: the host provides a valid callback; the request's ranges
        // borrow `request`, which outlives the call.
        unsafe { run(&request) }
    }
    fn extension(&self, args: &[&[u8]]) -> i32 {
        flush();
        if let Some(disable) = self.host.disable_extension_modules {
            // SAFETY: the host provides a valid callback.
            unsafe { disable() }
        }
        let host = self.host;
        // SAFETY: gufo_cli_main checked the pointers, which stay valid for
        // the call.
        let result = unsafe { extension_run(args, host.extension_config, host.extension_host) };
        self.finish(result, b"extension")
    }
    fn model(&self, args: &[&[u8]]) -> i32 {
        flush();
        let host = self.host;
        // SAFETY: as in `extension`.
        let result = unsafe { model_run(args, host.extension_config, host.extension_host) };
        self.finish(result, b"model")
    }
    fn open_registry(&self) -> Registry {
        flush();
        let open = self.host.open_registry.expect("checked by gufo_cli_main");
        // SAFETY: the host's callback.
        Registry(unsafe { open() })
    }
    fn close_registry(&self, registry: Registry) {
        flush();
        let close = self.host.close_registry.expect("checked by gufo_cli_main");
        // SAFETY: the host's callback with the registry it opened.
        unsafe { close(registry.0) }
    }
    fn provider_options(&self, registry: &Registry, command: &[u8]) -> Vec<Declared> {
        let list = self.host.provider_options.expect("checked by gufo_cli_main");
        // SAFETY: the host's callback with the registry it opened.
        unsafe { list_provider_options(list, registry.0, command) }
    }
    fn parse_float(&self, text: &[u8]) -> Option<f32> {
        let parse = self.host.parse_float.expect("checked by gufo_cli_main");
        // SAFETY: the host's callback.
        unsafe { read_float(parse, text) }
    }
    fn parse_float_chars(&self, text: &[u8]) -> Option<f32> {
        let parse = self.host.parse_float_chars.expect("checked by gufo_cli_main");
        // SAFETY: the host's callback.
        unsafe { read_float(parse, text) }
    }
    fn prompt(
        &self,
        registry: &Registry,
        command: TextCommand,
        request: &prompt::Request,
    ) -> (i32, bool) {
        let run = match command {
            TextCommand::Prompt => self.host.prompt,
            TextCommand::Chat => self.host.chat,
        }
        .expect("checked by gufo_cli_main");
        request.with_ffi(|request| {
            flush();
            let mut print_usage = false;
            // SAFETY: the host's callback with its registry; the request, the
            // ranges and arrays it points into and `print_usage` outlive the
            // call.
            let code = unsafe { run(registry.0, request, &mut print_usage) };
            (code, print_usage)
        })
    }
    fn bench(&self, registry: &Registry, request: &bench::Request) -> (i32, bool) {
        let run = self.host.bench.expect("checked by gufo_cli_main");
        request.with_ffi(|request| {
            flush();
            let mut print_usage = false;
            // SAFETY: as in `prompt`.
            let code = unsafe { run(registry.0, request, &mut print_usage) };
            (code, print_usage)
        })
    }
    fn probe(&self) -> i32 {
        let run = self.host.probe.expect("checked by gufo_cli_main");
        flush();
        // SAFETY: the host's callback.
        unsafe { run() }
    }
    fn prepare_serve_process(&self) {
        flush();
        let prepare = self.host.prepare_serve_process.expect("checked by gufo_cli_main");
        // SAFETY: the host's callback.
        unsafe { prepare() }
    }
    fn run_server(&self, registry: &Registry, request: &serve::Request) -> (i32, bool) {
        let run = self.host.serve.expect("checked by gufo_cli_main");
        request.with_ffi(|request| {
            flush();
            let mut print_usage = false;
            // SAFETY: the host's callback with its registry; the request, the
            // ranges and arrays it points into and `print_usage` outlive the
            // call.
            let code = unsafe { run(registry.0, request, &mut print_usage) };
            (code, print_usage)
        })
    }
    fn decide(&self, registry: &Registry, request: &decide::Request) -> i32 {
        let options = owned_texts(&request.provider_options);
        let request = GufoCliDecideRequest {
            model: GufoCliBytes::new(&request.model),
            mmproj: GufoCliBytes::new(&request.mmproj),
            request: GufoCliBytes::new(&request.request),
            context: request.context,
            jsonl: request.jsonl,
            provider_options: options.as_ptr(),
            provider_option_count: options.len(),
        };
        flush();
        let run = self.host.decide.expect("checked by gufo_cli_main");
        // SAFETY: the host's callback; the request and its ranges outlive
        // the call.
        unsafe { run(registry.0, &request) }
    }
    fn transcribe(&self, registry: &Registry, request: &transcribe::Request) -> i32 {
        let positionals = owned_texts(&request.positionals);
        let options = owned_texts(&request.provider_options);
        let request = GufoCliTranscribeRequest {
            model: GufoCliBytes::new(&request.model),
            mmproj: GufoCliBytes::new(&request.mmproj),
            audio: GufoCliBytes::new(&request.audio),
            language: GufoCliBytes::new(&request.language),
            prompt: GufoCliBytes::new(&request.prompt),
            format: GufoCliBytes::new(&request.format),
            max_tokens: unsigned(request.max_tokens),
            context: request.context,
            repeat: request.repeat,
            warmup: request.warmup,
            live: request.live,
            positionals: positionals.as_ptr(),
            positional_count: positionals.len(),
            provider_options: options.as_ptr(),
            provider_option_count: options.len(),
        };
        flush();
        let run = self.host.transcribe.expect("checked by gufo_cli_main");
        // SAFETY: as in `decide`.
        unsafe { run(registry.0, &request) }
    }
    fn speak(&self, request: &speak::Request) -> i32 {
        let positionals = owned_texts(&request.positionals);
        let text = |bytes: &Vec<u8>| GufoCliBytes::new(bytes);
        let request = GufoCliSpeakRequest {
            model: text(&request.model),
            mmproj: text(&request.mmproj),
            text: text(&request.text),
            audio: text(&request.audio),
            mode: text(&request.mode),
            system: text(&request.system),
            tools: text(&request.tools),
            reasoning: request.reasoning,
            language: text(&request.language),
            voice: text(&request.voice),
            output: text(&request.output),
            format: text(&request.format),
            max_frames: request.max_frames,
            context: request.context,
            temperature: request.temperature,
            top_k: request.top_k,
            seed: request.seed,
            positionals: positionals.as_ptr(),
            positional_count: positionals.len(),
        };
        flush();
        let run = self.host.speak.expect("checked by gufo_cli_main");
        // SAFETY: as in `decide`.
        unsafe { run(&request) }
    }
    fn video(&self, request: &video::Request) -> (i32, bool) {
        let text = |bytes: &Vec<u8>| GufoCliBytes::new(bytes);
        let optional = |bytes: &Option<Vec<u8>>| match bytes {
            Some(bytes) => (true, GufoCliBytes::new(bytes)),
            None => (false, GufoCliBytes::EMPTY),
        };
        let (has_selected_frames, selected_frames) = optional(&request.selected_frames);
        let (has_manifest, manifest) = optional(&request.manifest);
        let loras: Vec<GufoCliBytes> = request.loras.iter().map(|l| text(l)).collect();
        let request = GufoCliVideoRequest {
            model: text(&request.model),
            output: text(&request.output),
            preset: text(&request.preset),
            first_frame: text(&request.first_frame),
            last_frame: text(&request.last_frame),
            seed: request.seed,
            width: video_override(request.width),
            height: video_override(request.height),
            output_width: video_override(request.output_width),
            output_height: video_override(request.output_height),
            frames: video_override(request.frames),
            steps: video_override(request.steps),
            blocks: video_override(request.blocks),
            reuse: video_override(request.reuse),
            kernel: text(&request.kernel),
            has_selected_frames,
            selected_frames,
            frames_dir: text(&request.frames_dir),
            latents_dir: text(&request.latents_dir),
            no_audio: request.no_audio,
            no_mux: request.no_mux,
            has_manifest,
            manifest,
            parameters: text(&request.parameters),
            report: text(&request.report),
            profile: request.profile,
            prompt: text(&request.prompt),
            loras: loras.as_ptr(),
            lora_count: loras.len(),
        };
        flush();
        let run = self.host.video.expect("checked by gufo_cli_main");
        let mut print_usage = false;
        // SAFETY: as in `decide`; `print_usage` outlives the call.
        let code = unsafe { run(&request, &mut print_usage) };
        (code, print_usage)
    }
    fn resolve_models(&self, args: &[&[u8]]) -> Result<Vec<Vec<u8>>, i32> {
        let mut resolved: Vec<Vec<u8>> = args.iter().map(|arg| arg.to_vec()).collect();
        let host = self.host;
        let mut replace = |index: usize, value: &[u8]| {
            if let Some(arg) = resolved.get_mut(index) {
                *arg = value.to_vec();
            }
        };
        // SAFETY: as in `extension`.
        let (status, message) = unsafe {
            model_resolve_arguments(args, host.extension_config, host.extension_host, &mut replace)
        };
        match status {
            GufoExtensionStatus::Ok => return Ok(resolved),
            GufoExtensionStatus::Rejected => {
                self.error(&[&b"Error: "[..], &message, b"\n"].concat());
            }
            GufoExtensionStatus::NoMemory => self.error(b"Error: std::bad_alloc\n"),
            _ => self.error(b"Error: internal error in gufo model\n"),
        }
        Err(1)
    }
}

fn complete(host: &GufoCliHost) -> bool {
    host.print_banner.is_some()
        && host.print_extension_diagnostics.is_some()
        && host.disable_extension_modules.is_some()
        && !host.extension_config.is_null()
        && !host.extension_host.is_null()
        && host.open_registry.is_some()
        && host.close_registry.is_some()
        && host.provider_options.is_some()
        && host.parse_float.is_some()
        && host.decide.is_some()
        && host.transcribe.is_some()
        && host.speak.is_some()
        && host.video.is_some()
        && host.parse_float_chars.is_some()
        && host.prepare_serve_process.is_some()
        && host.serve.is_some()
        && host.prompt.is_some()
        && host.chat.is_some()
        && host.bench.is_some()
        && host.diagnose.is_some()
        && host.probe.is_some()
}

/// # Safety
/// `args` points to `count` values whose byte ranges are readable for the
/// call, or `count` is 0; `host` points to a valid value whose byte ranges are
/// readable and whose callbacks may be called until this returns.
#[allow(unsafe_code)]
unsafe fn main(args: *const GufoCliBytes, count: usize, host: *const GufoCliHost) -> Option<i32> {
    // SAFETY: as the caller guarantees.
    let host = unsafe { host.as_ref() }?;
    if !complete(host) {
        return None;
    }
    // SAFETY: as the caller guarantees.
    let bytes = |text: GufoCliBytes| unsafe { text.get() };
    let checked = CheckedHost {
        host,
        release_version: bytes(host.release_version)?,
        revision: bytes(host.revision)?,
        eval_source_data: bytes(host.eval_source_data)?,
        eval_installed_data: bytes(host.eval_installed_data)?,
    };
    // SAFETY: as the caller guarantees.
    let args = unsafe { gufo_ffi::input(args, count) }?;
    let args = args.iter().map(|&arg| bytes(arg)).collect::<Option<Vec<_>>>()?;
    let code = dispatch(&args, &checked);
    flush();
    Some(code)
}

/// Runs the command line and returns the process exit code; 1 after an
/// error message on a null input, a missing callback or a panic.
///
/// # Safety
/// As `main`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cli_main(
    args: *const GufoCliBytes,
    count: usize,
    host: *const GufoCliHost,
) -> i32 {
    // SAFETY: as the caller guarantees.
    match gufo_ffi::guard(None, || unsafe { main(args, count, host) }) {
        Some(code) => code,
        None => {
            let _ = io::stderr().write_all(b"Error: internal error in gufo\n");
            1
        }
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn diagnose(request: *const GufoCliDiagnoseRequest) -> i32 {
        // SAFETY: gufo_cli_main lends a valid request for the call.
        let request = unsafe { &*request };
        CALLS.fetch_add(1, Ordering::SeqCst);
        // SAFETY: as above; the ranges are readable for the call.
        let section = unsafe { request.section.get() }.unwrap();
        i32::try_from(section.len() + request.warmup as usize).unwrap()
    }
    unsafe extern "C" fn text(
        _: *mut c_void,
        request: *const GufoCliTextRequest,
        _: *mut bool,
    ) -> i32 {
        // SAFETY: gufo_cli_main lends a valid request for the call.
        let request = unsafe { &*request };
        // SAFETY: as above.
        i32::try_from(unsafe { request.prompt.get() }.unwrap().len()).unwrap()
    }
    unsafe extern "C" fn bench(
        _: *mut c_void,
        request: *const GufoCliBenchRequest,
        _: *mut bool,
    ) -> i32 {
        // SAFETY: gufo_cli_main lends a valid request for the call.
        let request = unsafe { &*request };
        // SAFETY: as above.
        let sizes =
            unsafe { std::slice::from_raw_parts(request.n_gen.values, request.n_gen.count) };
        i32::try_from(sizes.iter().sum::<u64>()).unwrap()
    }
    unsafe extern "C" fn probe() -> i32 {
        6
    }
    unsafe extern "C" fn banner(_: *const GufoCliBytes, _: usize) {}
    unsafe extern "C" fn print() {}
    unsafe extern "C" fn open() -> *mut c_void {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn close(_: *mut c_void) {}
    unsafe extern "C" fn options(
        _: *mut c_void,
        command: GufoCliBytes,
        context: *mut c_void,
        add: GufoCliProviderOptionFn,
    ) {
        // SAFETY: the command bytes are lent for the call.
        if unsafe { command.get() } != Some(&b"decide"[..]) {
            return;
        }
        let option = GufoCliProviderOption {
            name: GufoCliBytes::new(b"--level"),
            boolean: false,
            value_hint: GufoCliBytes::new(b"N"),
            description: GufoCliBytes::new(b"(p)"),
        };
        // SAFETY: the sink and context the call lends.
        unsafe { add.unwrap()(context, &option) };
    }
    unsafe extern "C" fn float(text: GufoCliBytes, value: *mut f32) -> bool {
        // SAFETY: lent for the call.
        let text = unsafe { text.get() }.unwrap();
        match std::str::from_utf8(text).ok().and_then(|text| text.parse().ok()) {
            Some(parsed) => {
                // SAFETY: the out parameter of the call.
                unsafe { *value = parsed };
                true
            }
            None => false,
        }
    }
    unsafe extern "C" fn decide(_: *mut c_void, request: *const GufoCliDecideRequest) -> i32 {
        // SAFETY: lent for the call.
        let request = unsafe { &*request };
        // SAFETY: as above.
        let options =
            unsafe { gufo_ffi::input(request.provider_options, request.provider_option_count) };
        // SAFETY: as above.
        let first = unsafe { options.unwrap()[0].get() }.unwrap();
        assert_eq!(first, b"--level=4");
        i32::try_from(request.context).unwrap()
    }
    unsafe extern "C" fn transcribe(_: *mut c_void, _: *const GufoCliTranscribeRequest) -> i32 {
        21
    }
    unsafe extern "C" fn speak(request: *const GufoCliSpeakRequest) -> i32 {
        // SAFETY: lent for the call.
        let request = unsafe { &*request };
        assert_eq!(request.temperature, 0.25);
        request.top_k
    }
    unsafe extern "C" fn video(_: *const GufoCliVideoRequest, print_usage: *mut bool) -> i32 {
        // SAFETY: the out parameter of the call.
        unsafe { *print_usage = true };
        2
    }
    unsafe extern "C" fn serve(
        _: *mut c_void,
        request: *const GufoCliServeRequest,
        _: *mut bool,
    ) -> i32 {
        // SAFETY: gufo_cli_main lends a valid request for the call.
        let request = unsafe { &*request };
        assert!(request.llm.is_null() && !request.rerank.is_null());
        // SAFETY: as above.
        let rerank = unsafe { &*request.rerank };
        let names = i32::try_from(rerank.served_model_name_count).unwrap();
        i32::try_from(request.server.port.value).unwrap() + names
    }

    fn config() -> &'static GufoExtensionConfig {
        let empty = GufoExtensionBytes::EMPTY;
        Box::leak(Box::new(GufoExtensionConfig {
            build_id: empty,
            api_version: empty,
            os_name: empty,
            module_suffix: empty,
            user_data_directory: empty,
            builtin_models: empty,
            user_cache_directory: empty,
        }))
    }

    fn extension_host() -> &'static GufoExtensionHost {
        Box::leak(Box::new(GufoExtensionHost {
            context: std::ptr::null_mut(),
            message: None,
            write: None,
            ask: None,
            set_env: None,
            canonical: None,
            copy_source: None,
            lock_store: None,
            find_executable: None,
            run: None,
            module_build_id: None,
            builtin_extensions: None,
            check_conflicts_builtin: None,
            check_conflicts_installed: None,
            check_dependencies: None,
            verify_module: None,
            clone_file: None,
            model_sources: None,
            resolve_model_source: None,
            available_space: None,
        }))
    }

    fn host() -> GufoCliHost {
        GufoCliHost {
            release_version: GufoCliBytes::new(b"v"),
            revision: GufoCliBytes::new(b"r"),
            eval_source_data: GufoCliBytes::EMPTY,
            eval_installed_data: GufoCliBytes::EMPTY,
            print_banner: Some(banner),
            print_extension_diagnostics: Some(print),
            prompt: Some(text),
            chat: Some(text),
            bench: Some(bench),
            diagnose: Some(diagnose),
            probe: Some(probe),
            extension_config: config(),
            extension_host: extension_host(),
            disable_extension_modules: Some(print),
            open_registry: Some(open),
            close_registry: Some(close),
            provider_options: Some(options),
            parse_float: Some(float),
            decide: Some(decide),
            transcribe: Some(transcribe),
            speak: Some(speak),
            video: Some(video),
            parse_float_chars: Some(float),
            prepare_serve_process: Some(print),
            serve: Some(serve),
        }
    }

    fn call(args: &[&[u8]], host: &GufoCliHost) -> i32 {
        let args = texts(args);
        // SAFETY: valid ranges and host for the call.
        unsafe { gufo_cli_main(args.as_ptr(), args.len(), host) }
    }

    #[test]
    fn diagnose_gets_its_typed_request() {
        let before = CALLS.load(Ordering::SeqCst);
        assert_eq!(call(&[b"gufo", b"diagnose", b"--section", b"gpu", b"--warmup=2"], &host()), 5);
        assert_eq!(CALLS.load(Ordering::SeqCst), before + 1);
    }

    #[test]
    fn rust_commands_reach_their_typed_callbacks() {
        assert_eq!(call(&[b"gufo", b"decide", b"-c", b"9", b"--level=4"], &host()), 9);
        assert_eq!(call(&[b"gufo", b"transcribe", b"x.wav"], &host()), 21);
        assert_eq!(
            call(&[b"gufo", b"speak", b"--temperature=0.25", b"--top-k", b"-3"], &host()),
            -3
        );
        assert_eq!(call(&[b"gufo", b"video", b"p"], &host()), 2);
        assert_eq!(
            call(&[b"gufo", b"serve", b"-p", b"7", b"rerank", b"--served-model-name=a"], &host()),
            8
        );
        assert_eq!(call(&[b"gufo", b"serve", b"embedding", b"-j", b"1"], &host()), 2);
        assert_eq!(call(&[b"gufo", b"prompt", b"abc", b"de"], &host()), 6);
        assert_eq!(call(&[b"gufo", b"chat", b"abc"], &host()), 2);
        assert_eq!(call(&[b"gufo", b"bench", b"-n", b"3,4"], &host()), 7);
        assert_eq!(call(&[b"gufo", b"probe"], &host()), 6);
    }

    #[test]
    fn extension_failures_print_through_the_extension_host() {
        // `list` needs the model sources, which this host leaves out.
        assert_eq!(call(&[b"gufo", b"model", b"list"], &host()), 1);
        assert_eq!(call(&[b"gufo", b"extension"], &host()), 1);
    }

    #[test]
    fn rejects_invalid_input() {
        let mut missing = host();
        missing.disable_extension_modules = None;
        assert_eq!(call(&[b"gufo", b"serve"], &missing), 1);
        let mut missing = host();
        missing.video = None;
        assert_eq!(call(&[b"gufo", b"serve"], &missing), 1);
        let mut unset = host();
        unset.extension_host = std::ptr::null();
        assert_eq!(call(&[b"gufo", b"serve"], &unset), 1);
        // SAFETY: null pointers are checked before use.
        assert_eq!(unsafe { gufo_cli_main(std::ptr::null(), 0, std::ptr::null()) }, 1);
        let broken = [GufoCliBytes { data: std::ptr::null(), len: 3 }];
        // SAFETY: as above; the null range is rejected.
        assert_eq!(unsafe { gufo_cli_main(broken.as_ptr(), 1, &host()) }, 1);
    }
}
